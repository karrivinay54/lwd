"""Tests for PartialVecNormalize (keeps last 2 observation entries raw)."""

from __future__ import annotations

import sys
from pathlib import Path
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path("src").resolve()))
from partial_vec_normalize import PartialVecNormalize


class DummyTailEnv(gym.Env):
    """Minimal 6-D env whose last 2 entries mimic (hold_frac, bonus_flag)."""

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self._step = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        return np.array([10.0, 20.0, -5.0, 3.0, 0.0, 0.0], dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        hold_frac = min(self._step / 10.0, 1.0)
        bonus_flag = 1.0 if self._step >= 10 else 0.0
        obs = np.array([10.0 + self._step, 20.0 - self._step, -5.0, 3.0, hold_frac, bonus_flag], dtype=np.float32)
        return obs, 0.0, False, self._step >= 15, {}


def test_partial_vec_normalize_keeps_tail_raw_and_survives_save_load(tmp_path: Path):
    base_vec = DummyVecEnv([DummyTailEnv])
    vn = PartialVecNormalize(base_vec, raw_tail_dims=2, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # Run enough steps with tail = (0, 0) so running variance on tail is tiny/near-zero.
    vn.reset()
    for _ in range(12):
        obs, _, _, _ = vn.step(np.zeros((1, 2), dtype=np.float32))

    # Last 2 entries MUST pass through completely raw even after normalization stats accumulated.
    probe = np.array([100.0, -50.0, 12.0, -7.0, 0.7, 1.0], dtype=np.float32)
    normed = vn.normalize_obs(probe)
    # First 4 dimensions ARE normalized (so they differ from raw probe values).
    assert not np.allclose(normed[:4], probe[:4])
    # Last 2 dimensions MUST match raw probe values exactly.
    assert np.allclose(normed[4:], np.array([0.7, 1.0], dtype=np.float32), atol=0.0)

    # Also check batched (n_envs, 6) form.
    batched = np.stack([probe, np.array([10.0, 20.0, 0.0, 0.0, 0.3, 0.0], dtype=np.float32)], axis=0)
    normed_b = vn.normalize_obs(batched)
    assert np.allclose(normed_b[:, 4:], batched[:, 4:], atol=0.0)
    assert not np.allclose(normed_b[:, :4], batched[:, :4])

    # Save and reload: class, raw_tail_dims, and raw-tail behavior MUST persist identically.
    ckpt_path = tmp_path / "partial_vn.pkl"
    vn.save(str(ckpt_path))
    reloaded = PartialVecNormalize.load(str(ckpt_path), DummyVecEnv([DummyTailEnv]))
    assert isinstance(reloaded, PartialVecNormalize)
    assert reloaded.raw_tail_dims == 2

    reloaded.training = False
    normed_reloaded = reloaded.normalize_obs(probe)
    assert np.allclose(normed_reloaded, normed, atol=1e-7)
    assert np.allclose(normed_reloaded[4:], np.array([0.7, 1.0], dtype=np.float32), atol=0.0)

    vn.close()
    reloaded.close()
