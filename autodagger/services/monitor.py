from __future__ import annotations

import dataclasses
import io
import json
import logging
import queue
import threading
import time
import urllib.request
import uuid
from typing import Any

import numpy as np
from PIL import Image

from autodagger.collection.core import Gate, sample_prefix

LOGGER = logging.getLogger("openpi.robometer")


@dataclasses.dataclass(frozen=True)
class Settings:
    prompt: str
    robometer_url: str
    camera: str
    max_frames: int
    monitor_interval: float
    timeout: float
    success_threshold: float
    failure_timeout: float | None
    use_frame_steps: bool
    progress_epsilon: float = 0.05


def _to_hwc_uint8(frame: Any) -> np.ndarray:
    array = np.asarray(frame)
    if array.ndim != 3:
        raise ValueError(f"camera frame must have 3 dimensions, got {array.shape}")
    if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.shape[-1] == 4:
        array = array[..., :3]
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating) and array.size and float(np.nanmax(array)) <= 1.0:
            array = array * 255.0
        array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _jpeg(frame: np.ndarray, quality: int = 82) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _multipart(frames: np.ndarray, task: str, use_frame_steps: bool) -> tuple[bytes, str]:
    boundary = "----openpi-robometer-" + uuid.uuid4().hex
    sample = {
        "sample_type": "progress",
        "trajectory": {
            "frames": {"__numpy_file__": "sample_0_trajectory_frames"},
            "frames_shape": list(frames.shape),
            "task": task,
            "id": "live",
            "metadata": {"subsequence_length": len(frames)},
            "video_embeddings": None,
        },
    }
    npy = io.BytesIO()
    np.save(npy, frames, allow_pickle=False)
    parts: list[bytes] = []

    def field(name: str, value: str) -> None:
        parts.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                value.encode(),
                b"\r\n",
            ]
        )

    field("sample_0", json.dumps(sample))
    field("use_frame_steps", "true" if use_frame_steps else "false")
    parts.extend(
        [
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="sample_0_trajectory_frames"; filename="frames.npy"\r\n',
            b"Content-Type: application/octet-stream\r\n\r\n",
            npy.getvalue(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _parse_result(payload: dict[str, Any]) -> tuple[float, float, list[float], list[float]]:
    progress_rows = (payload.get("outputs_progress") or {}).get("progress_pred") or []
    success_rows = (payload.get("outputs_success") or {}).get("success_probs") or []
    progress_trace = [float(x) for x in (progress_rows[0] if progress_rows else [])]
    success_trace = [float(x) for x in (success_rows[0] if success_rows else [])]
    if not progress_trace:
        raise ValueError("Robometer response contains no progress prediction")
    if not success_trace or not np.isfinite(progress_trace + success_trace).all():
        raise ValueError("Robometer must return finite progress and success scores")
    return progress_trace[-1], success_trace[-1], progress_trace, success_trace


class LiveState:
    def __init__(self, settings: Settings, *, standby: bool = False):
        self.settings = settings
        self.lock = threading.Lock()
        self.job_queue: queue.Queue[tuple[np.ndarray, float, int] | None] = queue.Queue(maxsize=1)
        self.episode = 0
        self.reset(standby=standby)

    def _discard_pending(self) -> bool:
        """Remove the one queued request, leaving any in-flight request to finish."""
        try:
            self.job_queue.get_nowait()
        except queue.Empty:
            return False
        self.job_queue.task_done()
        return True

    def reset(self, *, standby: bool = False) -> None:
        with self.lock:
            self.episode += 1
            self._discard_pending()
            self.frames: list[np.ndarray] = []
            self.samples: list[dict[str, Any]] = []
            self.preview: np.ndarray | None = None
            self.started_at = time.time()
            self.last_submit = 0.0
            self.policy_requests = 0
            self.dropped = 0
            self.gate = Gate(
                self.settings.success_threshold, self.settings.failure_timeout, self.settings.progress_epsilon
            )
            self.gate.last_improvement = self.started_at
            self.paused = standby
            self.status = "waiting for operator to start" if standby else "waiting for observations"
            self.error: str | None = None

    def observe(self, observation: dict[str, Any], *, preview: np.ndarray | None = None) -> None:
        with self.lock:
            if self.paused:
                return
            frame = _to_hwc_uint8(observation["images"][self.settings.camera])
            self.policy_requests += 1
            self.frames.append(frame)
            self.preview = frame if preview is None else np.asarray(preview).copy()
            now = time.time()
            if now - self.last_submit < self.settings.monitor_interval:
                return
            snapshot = sample_prefix(self.frames, self.settings.max_frames)
            self.last_submit = now
            if self._discard_pending():
                self.dropped += 1
            self.job_queue.put_nowait((snapshot, now, self.episode))

    def add_result(
        self,
        progress: float,
        success: float,
        latency: float,
        submitted: float,
        request_episode: int,
        progress_trace: list[float],
        success_trace: list[float],
    ) -> None:
        now = time.time()
        clipped_progress = float(np.clip(progress, 0, 1))
        clipped_success = float(np.clip(success, 0, 1))
        with self.lock:
            if request_episode != self.episode or self.paused or self.error:
                return
            item = {
                "time": now,
                "elapsed": now - self.started_at,
                "source_elapsed": submitted - self.started_at,
                "progress": clipped_progress,
                "success_probability": clipped_success,
                "success": int(success > self.settings.success_threshold),
                "latency_ms": round(latency * 1000, 1),
                "episode": request_episode,
                "task": self.settings.prompt,
                "progress_trace": progress_trace,
                "success_trace": success_trace,
            }
            self.gate.update(now, clipped_progress, clipped_success)
            self.samples.append(item)
            self.status = "live"

    def fail(self, exc: Exception, request_episode: int) -> None:
        with self.lock:
            if self.paused or request_episode != self.episode:
                return
            self.status = "Robometer unavailable"
            self.error = f"{type(exc).__name__}: {exc}"

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            now = time.time()
            stalled_seconds = max(0.0, now - self.gate.last_improvement)
            latest_success = self.samples[-1]["success_probability"] if self.samples else None
            return {
                "task": self.settings.prompt,
                "episode": self.episode,
                "status": self.status,
                "error": self.error,
                "threshold": self.settings.success_threshold,
                "policy_requests": self.policy_requests,
                "dropped_monitor_jobs": self.dropped,
                "failure": self.gate.stalled(now, latest_success),
                "paused": self.paused,
                "failure_timeout": self.settings.failure_timeout,
                "progress_stalled_seconds": stalled_seconds,
                "samples": list(self.samples),
            }


def monitor_worker(state: LiveState) -> None:
    endpoint = state.settings.robometer_url.rstrip("/") + "/evaluate_batch_npy"
    while True:
        job = state.job_queue.get()
        if job is None:
            state.job_queue.task_done()
            return
        frames, submitted, request_episode = job
        started = time.monotonic()
        try:
            body, content_type = _multipart(frames, state.settings.prompt, state.settings.use_frame_steps)
            request = urllib.request.Request(
                endpoint, data=body, method="POST", headers={"Content-Type": content_type}
            )
            with urllib.request.urlopen(request, timeout=state.settings.timeout) as response:
                result = json.loads(response.read())
            progress, success, progress_trace, success_trace = _parse_result(result)
            state.add_result(
                progress,
                success,
                time.monotonic() - started,
                submitted,
                request_episode,
                progress_trace,
                success_trace,
            )
        except Exception as exc:  # noqa: BLE001 - report worker failures to the collector
            state.fail(exc, request_episode)
            LOGGER.warning("Robometer monitoring request failed: %s", exc)
        finally:
            state.job_queue.task_done()
