"""VecNormalize subclass that leaves the last `raw_tail_dims` observation entries raw.

In Gen3LiteReachEnv, the observation vector has shape (32,) where the last 2 entries
are bounded indicator/counter features:
- obs[-2]: measured success hold fraction (count / 10, in [0, 1])
- obs[-1]: measured bonus-already-given flag (0.0 or 1.0)

Normalizing sparse binary/counter flags with a running mean/std causes huge spikes
when they first become non-zero during training (since their variance starts near 0).
PartialVecNormalize normalizes and clips only obs[..., :-raw_tail_dims] and passes
obs[..., -raw_tail_dims:] through completely unchanged.
"""

from __future__ import annotations

import numpy as np
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecNormalize


class PartialVecNormalize(VecNormalize):
    """SB3 VecNormalize that keeps the last `raw_tail_dims` observation entries unnormalized."""

    def __init__(self, venv, raw_tail_dims: int = 2, **kwargs) -> None:
        self.raw_tail_dims = int(raw_tail_dims)
        if self.raw_tail_dims < 0:
            raise ValueError(f"raw_tail_dims must be >= 0, got {self.raw_tail_dims}")
        super().__init__(venv, **kwargs)

    def _normalize_obs(self, obs: np.ndarray, obs_rms: RunningMeanStd) -> np.ndarray:
        if self.raw_tail_dims == 0:
            return super()._normalize_obs(obs, obs_rms)

        obs_arr = np.asarray(obs, dtype=np.float32)
        split = obs_arr.shape[-1] - self.raw_tail_dims
        if split < 0:
            raise ValueError(
                f"Observation dim {obs_arr.shape[-1]} is smaller than raw_tail_dims={self.raw_tail_dims}"
            )

        out = obs_arr.copy()
        head = obs_arr[..., :split]
        mean = obs_rms.mean[..., :split]
        var = obs_rms.var[..., :split]
        norm_head = np.clip((head - mean) / np.sqrt(var + self.epsilon), -self.clip_obs, self.clip_obs)
        out[..., :split] = norm_head.astype(np.float32)
        # out[..., split:] stays completely raw (unnormalized, unclipped).
        return out
