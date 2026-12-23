"""OpenPI client for an externally managed policy with collector-side scoring."""

import numpy as np

from autodagger.services.monitor import LiveState
from inference.clients import OpenpiClient as BaseOpenpiClient


class OpenpiClient(BaseOpenpiClient):
    def __init__(self, host, port, prompt, image_size, *, monitor: LiveState):
        super().__init__(host, port, prompt, image_size)
        self.monitor = monitor

    def _build_observation(self, payload):
        observation = super()._build_observation(payload)
        # Warmup calls the base client directly, so only real observations reach Robometer.
        self.monitor.observe(observation, preview=payload["top"])
        return observation

    def predict_action(self, payload) -> np.ndarray:
        actions = np.asarray(super().predict_action(payload))
        if actions.ndim != 2 or actions.shape[1] != 14 or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite Piper actions with shape (steps,14), got {actions.shape}")
        return actions
