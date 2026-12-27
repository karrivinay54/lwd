"""Tests for Phase 2 Gen3LiteReachEnv and DLS IK controller."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from stable_baselines3.common.env_checker import check_env

sys.path.insert(0, str(Path("src").resolve()))
from gen3_lite_env import Gen3LiteReachEnv
from ik_controller import DampedLeastSquaresIK


def test_sb3_check_env():
    env = Gen3LiteReachEnv(config_path="configs/phase2_env.yaml", targets_path="data/targets_val.npz")
    check_env(env, warn=True)
    env.close()


def test_obs_noise_isolation_and_true_reward():
    env = Gen3LiteReachEnv(
        config_path="configs/phase2_env.yaml",
        targets_path="data/targets_val.npz",
        obs_noise_std=0.05,
    )
    obs, info = env.reset(seed=7, options={"target_idx": 0})
    assert obs.shape == (32,)
    q_meas = obs[:6]
    q_vel = obs[6:12]
    q_des = obs[12:18]
    ee_to_target_obs = obs[21:24]

    # q_vel and q_des must remain noise-free (exact match to true state)
    assert np.allclose(q_vel, env.data.qvel[:6])
    assert np.allclose(q_des, env.q_des)
    # q_meas should differ from true qpos when noise_std=0.05
    assert not np.allclose(q_meas, env.data.qpos[:6])
    # Observed ee_to_target must equal target - nominal FK(q_meas)
    expected_vec = env.target_pos - env.nominal.fk_tool_frame(q_meas)
    assert np.allclose(ee_to_target_obs, expected_vec, atol=1e-5)
    # Reward distance term must use TRUE tool_frame position
    _, _, _, _, step_info = env.step(np.zeros(6, dtype=np.float32))
    assert np.isclose(step_info["reward_terms"]["distance"], -step_info["true_distance_m"])
    env.close()


def test_smoothness_penalty_uses_zero_prev_action():
    env = Gen3LiteReachEnv(config_path="configs/phase2_env.yaml", targets_path="data/targets_val.npz")
    env.reset(seed=0, options={"target_idx": 0})
    a = np.array([1.0, -1.0, 0.5, 0.0, 0.0, 0.0], dtype=np.float32)
    _, _, _, _, info = env.step(a)
    expected = -0.01 * float(np.sum(a ** 2))
    assert np.isclose(info["reward_terms"]["action_smoothness"], expected, atol=1e-6)
    env.close()


def test_ik_direction_preserving_scaling():
    ik = DampedLeastSquaresIK(damping_lambda=0.05, gain_k=5.0)
    q = np.array([0.0, 0.35, -0.9, 0.0, 0.55, 0.0])
    far_target = np.array([0.6, 0.4, 0.5])
    a = ik.compute_action(q, far_target)
    assert a.shape == (6,)
    assert np.max(np.abs(a)) <= 1.0 + 1e-6
    # Compare direction with smaller gain that doesn't saturate
    ik_small = DampedLeastSquaresIK(damping_lambda=0.05, gain_k=0.01)
    a_small = ik_small.compute_action(q, far_target)
    cos_sim = float(np.dot(a, a_small) / (np.linalg.norm(a) * np.linalg.norm(a_small)))
    assert np.isclose(cos_sim, 1.0, atol=1e-5)


def test_target_files_valid():
    for path in ["data/targets_val.npz", "data/targets_test.npz"]:
        d = np.load(path)
        targets = d["targets"]
        assert targets.shape == (100, 3)
        assert np.all(targets[:, 2] >= 0.05 - 1e-9)
