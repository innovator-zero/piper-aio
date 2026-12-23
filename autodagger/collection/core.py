"""Policy selection and time-based gates for the Piper collector."""

import threading

import numpy as np


def sample_prefix(frames, max_frames):
    if max_frames == 1:
        return np.stack(frames[-1:])
    if len(frames) <= max_frames:
        return np.stack(frames)
    indices = np.rint(np.linspace(0, len(frames) - 1, max_frames)).astype(int)
    return np.stack([frames[i] for i in indices])


class Gate:
    """Use arrival time for stalls, and distinct score timestamps for success."""

    def __init__(self, threshold, timeout, epsilon=0.05):
        self.threshold = threshold
        self.timeout = timeout
        self.epsilon = epsilon
        self.best = None
        self.last_improvement = 0.0

    def update(self, now, progress, success):
        if self.best is None or progress > self.best + self.epsilon:
            self.best = progress
            self.last_improvement = now
        if success > self.threshold:
            self.last_improvement = now

    def stalled(self, now, latest_success):
        return (
            self.timeout is not None
            and self.best is not None
            and latest_success is not None
            and latest_success <= self.threshold
            and now - self.last_improvement >= self.timeout
        )


class SuccessWindow:
    def __init__(self):
        self.last_sample = None
        self.started = None

    def update(self, sample, duration):
        stamp = float(sample["time"])
        if self.last_sample is not None and stamp <= self.last_sample:
            return False
        self.last_sample = stamp
        if not sample["success"]:
            self.started = None
            return False
        if self.started is None:
            self.started = stamp
        return stamp - self.started >= duration


class PolicySwitcher:
    def __init__(self, student_policy, teacher_policy):
        self.policies = {
            "student": student_policy,
            "teacher": teacher_policy,
        }
        self._active_name = "student"
        self._policy_version = 0
        self._lock = threading.Lock()

    @property
    def active_name(self):
        with self._lock:
            return self._active_name

    @property
    def active_policy(self):
        with self._lock:
            return self.policies[self._active_name]

    def snapshot_active_policy(self):
        with self._lock:
            policy_name = self._active_name
            return policy_name, self.policies[policy_name], self._policy_version

    def is_current_policy(self, policy_name, policy_version):
        with self._lock:
            return self._active_name == policy_name and self._policy_version == policy_version

    def switch_to(self, policy_name):
        with self._lock:
            if policy_name not in self.policies:
                raise ValueError(f"Unknown policy_name: {policy_name}")
            if self._active_name == policy_name:
                print(f"Policy already set to {policy_name}")
                return False
            self._active_name = policy_name
            self._policy_version += 1
            version = self._policy_version
        print(f"Switched active policy to {policy_name} (version {version})")
        return True


def collect_label_for_policy(policy_name):
    return "teacher" if policy_name == "teacher" else "rollout"
