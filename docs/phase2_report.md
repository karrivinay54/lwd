# Phase 2 Report: Environment, Fixed Targets, DLS IK & Speed Benchmark

**Status:** **Updated with all 6 requested spec changes — awaiting approval (no PPO training, test targets unused, not committed)**

## 1. Spec Changes Recorded in [PLAN.md](../PLAN.md)
1. **Explicit target source:** `target_source` must be `"random"` (training) or an existing `.npz` path (evaluation). Missing/empty raises `ValueError`; missing file raises `FileNotFoundError`. Training never reads validation/test files.
2. **Non-terminating collisions:** collisions do **not** end the episode (`terminated=False`, episode runs full 100 steps). `-1.0` is applied **once per control step** with any contact. Success requires the 10-step true-distance hold **and no collision anywhere in the episode**.
3. **`set_dynamics_params`:** calls `mujoco.mj_setConst(model, data)` after changing mass/inertia, then resets state.
4. **Extended IK grid on validation targets:** `lambda ∈ {0.1, 0.2, 0.3}`, `k ∈ {0.2, 0.3, 0.4, 0.5}`.
5. **20,000-step benchmark:** `n_envs ∈ {1, 2, 4}` using `target_source="random"`.
6. **Phase 4 note:** mass sampled independently **per link**, damping and frictionloss independently **per joint** (not implemented yet).

## 2. Files Updated
- [PLAN.md](../PLAN.md)
- [configs/phase2_env.yaml](../configs/phase2_env.yaml) (frozen IK: `damping_lambda: 0.2`, `gain_k: 0.5`)
- [src/gen3_lite_env.py](../src/gen3_lite_env.py)
- [src/phase2_eval.py](../src/phase2_eval.py)
- [tests/test_phase2_env.py](../tests/test_phase2_env.py)
- Raw output: [results/processed/phase2_validation.json](../results/processed/phase2_validation.json)

## 3. All Tests (`pytest tests/ -v`)
**10 / 10 PASSED** (9 in initial run + 1 updated collision test):
- `test_config_exists_and_valid` PASSED
- `test_reacher_env_and_ppo_save_resume` PASSED
- `test_sb3_check_env` PASSED
- `test_explicit_target_source_and_random_mode` PASSED
- `test_obs_noise_isolation_and_true_reward` PASSED
- `test_collision_does_not_terminate_penalizes_once_and_blocks_success` PASSED
- `test_set_dynamics_params_matches_fresh_model` PASSED (exact match to `1e-12` on `body_mass`, `body_inertia`, `body_subtreemass`, `body_invweight0`, `dof_invweight0`, and 25-step trajectory)
- `test_smoothness_penalty_uses_zero_prev_action` PASSED
- `test_ik_direction_preserving_scaling` PASSED
- `test_target_files_valid` PASSED

## 4. Extended DLS IK Tuning (100 validation targets ONLY; test unused)

| `lambda` | `k` | Success | Collision eps | Col steps/ep | Final err mean / median (mm) | Torque sat | Total reward mean |
| :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `0.10` | `0.20` | `89.0%` | `9.0%` | `2.7` | `8.37 / 0.17` | `1.13%` | `-17.98` |
| `0.10` | `0.30` | `90.0%` | `9.0%` | `2.3` | `8.24 / 0.16` | `1.13%` | `-17.51` |
| `0.10` | `0.40` | `90.0%` | `9.0%` | `2.2` | `8.13 / 0.11` | `1.13%` | `-17.45` |
| `0.10` | `0.50` | `91.0%` | `8.0%` | `2.2` | `8.09 / 0.11` | `1.13%` | `-17.38` |
| `0.20` | `0.20` | `89.0%` | `5.0%` | `2.4` | `5.89 / 0.28` | `1.67%` | `-16.46` |
| `0.20` | `0.30` | `91.0%` | `5.0%` | `2.4` | `4.41 / 0.18` | `1.69%` | `-16.07` |
| `0.20` | `0.40` | `93.0%` | `5.0%` | `2.4` | `3.58 / 0.12` | `1.69%` | `-15.90` |
| **`0.20`** | **`0.50`** | **`94.0%`** | **`5.0%`** | **`2.3`** | **`3.07 / 0.11`** | **`1.69%`** | **`-15.80`** |
| `0.30` | `0.20` | `80.0%` | `5.0%` | `2.5` | `13.50 / 4.38` | `2.01%` | `-16.87` |
| `0.30` | `0.30` | `91.0%` | `6.0%` | `2.8` | `8.77 / 0.63` | `2.15%` | `-16.17` |
| `0.30` | `0.40` | `93.0%` | `7.0%` | `3.2` | `7.39 / 0.23` | `2.21%` | `-16.22` |
| `0.30` | `0.50` | `93.0%` | `7.0%` | `3.5` | `6.81 / 0.13` | `2.23%` | `-16.28` |

- **Best frozen config:** `lambda = 0.2`, `k = 0.5` (`94.0%` success, `5.0%` collision episodes, `3.07 mm` mean / `0.11 mm` median final error).
- **Grid-edge flag:**
  - `on_lambda_edge = False` (`0.2` is interior to `[0.1, 0.2, 0.3]`).
  - **`on_k_edge = True`** (`0.5` is the upper edge of `[0.2, 0.3, 0.4, 0.5]`, and success rose monotonically `89% → 91% → 93% → 94%` at `lambda = 0.2`).

## 5. Baselines & Reward Term Breakdown (100 val targets, nominal)

| Metric / Episode Reward Sum Mean | Tuned DLS IK (`λ=0.2, k=0.5`) | Random Policy | Zero-Action Policy |
| --- | ---: | ---: | ---: |
| Success rate | **`94.0%` (94/100)** | `0.0%` | `0.0%` |
| Collision episodes | `5.0%` (5/100) | `0.0%` | `0.0%` |
| Collision steps / ep | `2.32` | `0.00` | `0.00` |
| Final pos error (mean / median / p95 / max) | `3.07 / 0.11 / 5.63 / 211.87 mm` | `654.68 / 651.05 / 1031.62 / 1202.05 mm` | `658.01 / 651.50 / 1041.20 / 1259.19 mm` |
| Time to success (mean) | `48.85 steps` (`2.44 s`) | — | — |
| Action smoothness `mean ||a_t-a_{t-1}||^2` | `0.029` | `3.965` | `0.000` |
| Joint limit hits (mean / ep) | `2.32` | `0.00` | `0.00` |
| Torque saturation (`qfrc_actuator`) mean / max | `1.69% / 59.80%` | `0.12% / 1.44%` | `0.00% / 0.00%` |
| `distance` sum | `-14.39 ± 10.59` | `-66.15 ± 22.10` | `-65.80 ± 23.28` |
| `success_bonus` sum | `+0.94 ± 0.24` | `0.00` | `0.00` |
| `action_smoothness` sum | `-0.029 ± 0.006` | `-3.965 ± 0.208` | `0.000` |
| `collision` sum | `-2.32 ± 10.82` | `0.00` | `0.00` |
| **Total reward** | **`-15.80 ± 16.76`** | **`-70.11 ± 22.08`** | **`-65.80 ± 23.28`** |

*Note on reward scale:* Since collisions no longer end the episode early, the early-termination reward-hacking loophole is gone! A colliding robot continues to accrue both `-distance` and `-1.0` on every colliding step.

## 6. Speed Benchmark (20,000 steps per setting, `target_source="random"`, laptop CPU)

| `n_envs` (`DummyVecEnv`) | Total env steps | Elapsed (s) | Throughput (`env steps/s`) |
| :---: | ---: | ---: | ---: |
| `1` | `20,000` | `59.23` | `337.6` |
| `2` | `20,000` | `63.60` | `314.5` |
| **`4`** | `20,000` | `58.61` | **`341.3`** |

Sustained throughput on the Ryzen 3 3250U laptop CPU is ~**315–341 env steps/s** (~1.2M steps/hour).
