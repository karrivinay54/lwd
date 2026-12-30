"""Tests for Phase 2 Gen3LiteReachEnv and DLS IK controller."""

from __future__ import annotations

import sys
from pathlib import Path
import mujoco
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

sys.path.insert(0, str(Path("src").resolve()))
from gen3_lite_env import Gen3LiteReachEnv
from ik_controller import DampedLeastSquaresIK


def test_sb3_check_env():
    env = Gen3LiteReachEnv(target_source="data/targets_val.npz", config_path="configs/phase2_env.yaml")
    check_env(env, warn=True)
    env.close()


def test_explicit_target_source_and_random_mode():
    # Missing/empty target_source must raise ValueError
    with pytest.raises(ValueError):
        Gen3LiteReachEnv(target_source="")
    # Missing file path must raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        Gen3LiteReachEnv(target_source="data/does_not_exist_12345.npz")
    # Random mode samples valid reachable targets without needing any file
    env = Gen3LiteReachEnv(target_source="random", config_path="configs/phase2_env.yaml")
    _, info1 = env.reset(seed=1)
    _, info2 = env.reset(seed=2)
    assert info1["target_pos"][2] >= 0.05 - 1e-9
    assert info2["target_pos"][2] >= 0.05 - 1e-9
    assert not np.allclose(info1["target_pos"], info2["target_pos"])
    env.close()


def test_obs_noise_isolation_and_true_reward():
    env = Gen3LiteReachEnv(
        target_source="data/targets_val.npz",
        config_path="configs/phase2_env.yaml",
        obs_noise_std=0.05,
    )
    obs, _ = env.reset(seed=7, options={"target_idx": 0})
    assert obs.shape == (32,)
    q_meas = obs[:6]
    q_vel = obs[6:12]
    q_des = obs[12:18]
    ee_to_target_obs = obs[21:24]

    assert np.allclose(q_vel, env.data.qvel[:6])
    assert np.allclose(q_des, env.q_des)
    assert not np.allclose(q_meas, env.data.qpos[:6])
    expected_vec = env.target_pos - env.nominal.fk_tool_frame(q_meas)
    assert np.allclose(ee_to_target_obs, expected_vec, atol=1e-5)
    _, _, _, _, step_info = env.step(np.zeros(6, dtype=np.float32))
    assert np.isclose(step_info["reward_terms"]["distance"], -step_info["true_distance_m"])
    env.close()


def test_collision_does_not_terminate_penalizes_once_and_blocks_success():
    env = Gen3LiteReachEnv(target_source="data/targets_val.npz", config_path="configs/phase2_env.yaml")
    # Put robot into a known self-collision pose (from Phase 1: rand_03 has 23 contacts)
    q_col = np.array([0.8548, -2.0954, -0.2973, 1.9019, 0.9642, -0.8539])
    target_at_col = env.nominal.fk_tool_frame(q_col)
    env.reset(seed=0, options={"start_q": q_col, "target_pos": target_at_col})

    # Step 15 times: collision may push links apart after step 1, so check:
    # - step 1 detects collision and penalizes -1.0 ONCE (not per substep)
    # - episode never terminates early
    # - success stays False throughout because collision occurred in the episode
    any_col_step = False
    for s in range(15):
        _, _, terminated, truncated, info = env.step(np.zeros(6, dtype=np.float32))
        assert terminated is False
        assert truncated is False
        if info["step_collision"]:
            any_col_step = True
            assert info["reward_terms"]["collision"] == -1.0
        else:
            assert info["reward_terms"]["collision"] == 0.0
        assert info["is_success"] is False

    # Note: verify reset with a pose that stays colliding on step 1
    env.reset(seed=0, options={"start_q": q_col, "target_pos": target_at_col})
    # Force checking ncon at start vs after driving deeper into self-collision
    for s in range(100):
        _, _, terminated, truncated, info = env.step(np.array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
        assert terminated is False
        if info["step_collision"]:
            any_col_step = True
            assert info["reward_terms"]["collision"] == -1.0
        else:
            assert info["reward_terms"]["collision"] == 0.0
        assert info["is_success"] is False
    assert any_col_step is True
    assert truncated is True
    assert info["collision"] is True
    assert info["ep_collision_steps"] >= 1
    env.close()


def test_set_dynamics_params_matches_fresh_model():
    scale = 1.35
    env = Gen3LiteReachEnv(target_source="random", config_path="configs/phase2_env.yaml")
    env.set_dynamics_params(mass_scale=scale)

    # Build a fresh model with mass and inertia scaled identically and mj_setConst called
    fresh_m = mujoco.MjModel.from_xml_path("models/gen3_lite.xml")
    fresh_d = mujoco.MjData(fresh_m)
    fresh_m.body_mass[:] *= scale
    fresh_m.body_inertia[:] *= scale
    mujoco.mj_setConst(fresh_m, fresh_d)
    mujoco.mj_resetData(fresh_m, fresh_d)
    mujoco.mj_forward(fresh_m, fresh_d)

    assert np.allclose(env.model.body_mass, fresh_m.body_mass, rtol=1e-12, atol=1e-12)
    assert np.allclose(env.model.body_inertia, fresh_m.body_inertia, rtol=1e-12, atol=1e-12)
    assert np.allclose(env.model.body_subtreemass, fresh_m.body_subtreemass, rtol=1e-12, atol=1e-12)
    assert np.allclose(env.model.body_invweight0, fresh_m.body_invweight0, rtol=1e-12, atol=1e-12)
    assert np.allclose(env.model.dof_invweight0, fresh_m.dof_invweight0, rtol=1e-12, atol=1e-12)

    # Step both forward under identical controls and compare resulting qpos/qvel
    q0 = np.array([0.1, 0.5, -0.7, 0.2, 0.4, -0.3])
    env.data.qpos[:6] = q0
    env.data.ctrl[:6] = q0 + 0.05
    env.data.ctrl[6:12] = env.nominal.compute(q0)
    fresh_d.qpos[:6] = q0
    fresh_d.ctrl[:6] = q0 + 0.05
    fresh_d.ctrl[6:12] = env.nominal.compute(q0)
    for _ in range(25):
        mujoco.mj_step(env.model, env.data)
        mujoco.mj_step(fresh_m, fresh_d)
    assert np.allclose(env.data.qpos, fresh_d.qpos, atol=1e-12)
    assert np.allclose(env.data.qvel, fresh_d.qvel, atol=1e-12)
    env.close()


def test_smoothness_penalty_uses_zero_prev_action():
    env = Gen3LiteReachEnv(target_source="data/targets_val.npz", config_path="configs/phase2_env.yaml")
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
