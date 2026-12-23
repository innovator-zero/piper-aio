"""Discard in-flight ensemble results after switching policy or episode."""

import threading
import time

import rospy

from inference.infer_async_ensemble import StreamActionBuffer
from inference.utils import inference_fn_sync, reset_observation_window


class AsyncInference:
    def __init__(self, args, config, ros_operator, shutdown_event, *, policy_switcher):
        self.args = args
        self.config = config
        self.ros_operator = ros_operator
        self.shutdown_event = shutdown_event
        self.switcher = policy_switcher
        self.buffer = StreamActionBuffer(config["delay"], config["exec_horizon"], args.min_smooth_steps)
        self.chunk_length = config["chunk_size"]

        self._condition = threading.Condition()
        self._episode = 0
        self._requested = None
        self._busy = False
        self._fault = None
        self._worker = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._worker.start()

    def stop(self):
        self.shutdown_event.set()
        with self._condition:
            self._condition.notify_all()
        self._worker.join(timeout=1)

    def check_fault(self):
        if self._fault is not None:
            raise RuntimeError(f"Async inference failed: {self._fault}") from self._fault

    def reset(self):
        """Invalidate previous results before clearing the buffer for an episode or policy change."""
        with self._condition:
            self._episode += 1
            self._requested = None
            deadline = time.monotonic() + 5
            while self._busy and not self.shutdown_event.is_set() and not rospy.is_shutdown():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Previous policy inference is still in flight")
                # ROS and SIGINT can request shutdown without notifying this condition.
                self._condition.wait(timeout=min(remaining, 0.05))
            self.check_fault()
            self.buffer.reset()
            reset_observation_window()

    def _get_chunk(self, name, policy):
        actions = inference_fn_sync(self.args, self.config, policy, self.ros_operator)
        if actions is None:
            raise RuntimeError(f"No synchronized observation for {name}")
        if len(actions) < self.chunk_length:
            raise ValueError(f"{name} action chunk length {len(actions)} is smaller than {self.chunk_length}")
        return actions[: self.chunk_length]

    def prime(self, check_monitor=None):
        """Wait for the first chunk without blocking shutdown or scoring faults."""
        with self._condition:
            if self.shutdown_event.is_set() or rospy.is_shutdown():
                return False
            self.check_fault()
            self._requested = "first"
            self._condition.notify()
            while self._requested or self._busy:
                self._condition.wait(timeout=0.05)
                if self.shutdown_event.is_set() or rospy.is_shutdown():
                    return False
                if check_monitor is not None:
                    check_monitor()
            self.check_fault()
            return True

    def request_if_ready(self):
        with self._condition:
            if self._requested or self._busy or self.shutdown_event.is_set():
                return
            if not self.buffer.mark_launch_if_ready():
                return
            self._requested = "next"
            self._condition.notify()
        time.sleep(0.001)

    def next_action(self):
        self.check_fault()
        self.request_if_ready()
        return self.buffer.get_next_action()

    def _run(self):
        while not self.shutdown_event.is_set():
            with self._condition:
                self._condition.wait_for(lambda: self._requested or self.shutdown_event.is_set())
                if self.shutdown_event.is_set():
                    return
                request = self._requested
                self._requested = None
                self._busy = True
                episode = self._episode
            try:
                self._predict(episode, request)
            except Exception as exc:  # noqa: BLE001 - the publisher must stop on any worker failure
                self._fault = exc
                return
            finally:
                with self._condition:
                    self._busy = False
                    self._condition.notify_all()

    def _predict(self, episode, request):
        name, policy, version = self.switcher.snapshot_active_policy()
        actions = self._get_chunk(name, policy)
        with self._condition:
            if episode != self._episode or self.shutdown_event.is_set():
                return
            if not self.switcher.is_current_policy(name, version):
                return
            if request == "first":
                self.buffer.integrate_first_chunk(actions)
            else:
                epoch = self.buffer.epoch
                self.buffer.integrate_new_chunk(actions)
                # Piper leaves the epoch unchanged when an entire chunk arrived too late.
                if self.buffer.epoch == epoch:
                    raise TimeoutError("Async result arrived too late to use")
