import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

from autodagger.collection.core import SuccessWindow
from autodagger.services.monitor import LiveState, monitor_worker
from autodagger.visualization.dashboard import dashboard_handler


@contextmanager
def local_monitor(settings, dashboard_host, dashboard_port):
    """Keep scoring and the optional dashboard local to the lifetime of collection."""
    state = LiveState(settings, standby=True)
    worker = threading.Thread(target=monitor_worker, args=(state,), daemon=True, name="robometer-worker")
    worker.start()
    try:
        if not dashboard_port:
            yield state
            return
        with ThreadingHTTPServer((dashboard_host, dashboard_port), dashboard_handler(state)) as server:
            dashboard = threading.Thread(target=server.serve_forever, daemon=True, name="dashboard")
            dashboard.start()
            try:
                print(f"Collector dashboard: http://{dashboard_host}:{dashboard_port}")
                yield state
            finally:
                server.shutdown()
                dashboard.join()
    finally:
        state.reset(standby=True)
        state.job_queue.put_nowait(None)
        worker.join(timeout=1)


class AutomaticRobometerMonitor:
    """Stop the robot on failure and confirm sustained Teacher success."""

    def __init__(
        self,
        policy_switcher,
        ros_operator,
        command_lock,
        student_success_duration,
        teacher_success_duration,
        shutdown_event,
        poll_interval=0.05,
    ):
        self.shutdown_event = shutdown_event
        self.policy_switcher = policy_switcher
        self.ros_operator = ros_operator
        self.command_lock = command_lock
        self.success_durations = {
            "student": student_success_duration,
            "teacher": teacher_success_duration,
        }
        self.poll_interval = poll_interval
        self._fault = None
        self.stop_event = threading.Event()
        self.set_phase("idle")
        self.thread = threading.Thread(target=self._run, name="automatic-robometer-monitor", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1.0)

    def set_phase(self, phase):
        if phase not in {"idle", "student", "teacher"}:
            raise ValueError(f"Unknown automatic monitor phase: {phase}")
        with self.command_lock:
            self._phase = phase
            self._episode = None
            self.outcome = None
            self.window = SuccessWindow()

    def check_fault(self):
        if self._fault is not None:
            raise RuntimeError(f"Monitoring failed: {self._fault}") from self._fault

    def _run(self):
        while not self.stop_event.is_set() and not self.shutdown_event.is_set():
            # Snapshots are local. Serialize every decision and hold with the publisher.
            with self.command_lock:
                phase = self._phase
                if phase != "idle":
                    try:
                        state = self.policy_switcher.policies[phase].monitor.snapshot()
                        self._evaluate(phase, state)
                    except Exception as exc:  # noqa: BLE001 - expose worker faults to the publisher
                        self._fault = exc
                        self.ros_operator.stop_follower_arms()
                        return
            self.stop_event.wait(self.poll_interval)

    def _evaluate(self, phase, state):
        if state["error"] or state["paused"]:
            raise RuntimeError(state["error"] or "Scoring paused")

        # A dashboard reset also starts a new success window.
        if self._episode != state["episode"]:
            self._episode = state["episode"]
            self.window = SuccessWindow()
        # Stop at the first confirmed success, even if this poll includes later scores.
        duration = self.success_durations[phase]
        succeeded = any(self.window.update(sample, duration) for sample in state["samples"])
        if succeeded or state["failure"]:
            if not self.ros_operator.stop_follower_arms():
                raise RuntimeError("Could not hold both follower arms")
            self.outcome = "success" if succeeded else "failure"
            self._phase = "idle"
