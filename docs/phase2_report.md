# Phase 2 Report: Environment, Fixed Targets, DLS IK & Speed Benchmark

**Status:** **Updated — awaiting approval (no PPO training, test targets unused, not committed)**

## 1. Spec Changes Recorded in [PLAN.md](../PLAN.md)
1. **Explicit target source:** `target_source` must be `"random"` (training) or an existing `.npz` path (evaluation). Missing/empty raises `ValueError`; missing file raises `FileNotFoundError`. Training never reads validation/test files.
2. **Non-terminating collisions:** collisions do **not** end the episode (`terminated=False`, episode runs full 100 steps). `-1.0` is applied **once per control step** with any contact.
3. **`+1.0` bonus vs. success metric:** `+1.0` bonus is given on the first 10-step true-distance hold **regardless of earlier collisions** (hold counter ignores collision history). The episode `is_success` metric **still requires no collision anywhere in the episode**.
4. **`set_dynamics_params`:** calls `mujoco.mj_setConst(model, data)` after changing mass/inertia, then resets state.
5. **Phase 4 note:** mass sampled independently **per link**, damping and frictionloss independently **per joint** (not implemented yet).

## 2. Files Updated
- [PLAN.md](../PLAN.md)
- [configs/phase2_env.yaml](../configs/phase2_env.yaml) (fixed `collision_penalty` comment; frozen IK: `damping_lambda: 0.2`, `gain_k: 1.0`)
- [src/gen3_lite_env.py](../src/gen3_lite_env.py)
- [src/phase2_eval.py](../src/phase2_eval.py) (added `--skip-benchmark`)
- [tests/test_phase2_env.py](../tests/test_phase2_env.py)
- Raw output: [results/processed/phase2_validation.json](../results/processed/phase2_validation.json)

## 3. Tests (`pytest tests/ -v`)
**10 / 10 PASSED** (`14.69s`):
- `test_config_exists_and_valid` PASSED
- `test_reacher_env_and_ppo_save_resume` PASSED
- `test_sb3_check_env` PASSED
- `test_explicit_target_source_and_random_mode` PASSED
- `test_obs_noise_isolation_and_true_reward` PASSED
- `test_collision_does_not_terminate_penalizes_once_and_blocks_success` PASSED (verifies `+1.0` bonus fires once after a real step-1 collision while `is_success` remains `False`)
- `test_set_dynamics_params_matches_fresh_model` PASSED
- `test_smoothness_penalty_uses_zero_prev_action` PASSED
- `test_ik_direction_preserving_scaling` PASSED
- `test_target_files_valid` PASSED

## 4. Refined DLS IK Tuning (100 validation targets ONLY; test unused)

| `lambda` | `k` | Success | Collision eps | Col steps/ep | Final err mean / median (mm) | Torque sat | Total reward mean |
| :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `0.15` | `0.50` | `91.0%` | `7.0%` | `1.88` | `3.03 / 0.09` | `1.10%` | `-16.00` |
| `0.15` | `0.60` | `91.0%` | `7.0%` | `1.85` | `2.93 / 0.09` | `1.10%` | `-15.96` |
| `0.15` | `0.80` | `91.0%` | `7.0%` | `1.82` | `2.83 / 0.08` | `1.10%` | `-15.93` |
| `0.15` | `1.00` | `91.0%` | `7.0%` | `1.80` | `2.83 / 0.07` | `1.10%` | `-15.91` |
| `0.20` | `0.50` | `94.0%` | `5.0%` | `2.32` | `3.07 / 0.11` | `1.69%` | `-15.77` |
| `0.20` | `0.60` | `94.0%` | `5.0%` | `2.30` | `2.92 / 0.09` | `1.69%` | `-15.72` |
| `0.20` | `0.80` | `94.0%` | `5.0%` | `2.27` | `2.81 / 0.09` | `1.69%` | `-15.66` |
| **`0.20`** | **`1.00`** | **`95.0%`** | **`5.0%`** | **`2.26`** | **`2.73 / 0.06`** | **`1.69%`** | **`-15.63`** |
| `0.25` | `0.50` | `94.0%` | `6.0%` | `2.59` | `3.88 / 0.12` | `1.69%` | `-15.56` |
| `0.25` | `0.60` | `93.0%` | `7.0%` | `2.76` | `3.58 / 0.08` | `1.69%` | `-15.66` |
| `0.25` | `0.80` | `93.0%` | `7.0%` | `2.91` | `3.33 / 0.07` | `1.69%` | `-15.75` |
| `0.25` | `1.00` | `93.0%` | `7.0%` | `2.94` | `3.23 / 0.07` | `1.69%` | `-15.75` |

- **Best frozen config:** **`lambda = 0.2`, `k = 1.0`** (`95.0%` success, `5.0%` collision episodes — all 5 failures are collisions, mean final err **`2.73 mm`**, median **`0.06 mm`**).
- **Grid-edge check:**
  - `on_lambda_edge = False` (`0.2` is interior to `[0.15, 0.2, 0.25]`).
  - **`on_k_edge = True`** (`1.0` is the upper edge of `[0.5, 0.6, 0.8, 1.0]`).

## 5. Baselines & Reward Term Breakdown (100 val targets, nominal)

| Metric / Episode Reward Sum Mean | Tuned DLS IK (`λ=0.2, k=1.0`) | Random Policy | Zero-Action Policy |
| --- | ---: | ---: | ---: |
| Success rate (`hold10 & no col`) | **`95.0%` (95/100)** | `0.0%` | `0.0%` |
| Collision episodes | `5.0%` (5/100) | `0.0%` | `0.0%` |
| Collision steps / ep | `2.26` | `0.00` | `0.00` |
| Final pos error (mean / median / p95 / max) | `2.73 / 0.06 / 3.95 / 211.87 mm` | `654.68 / 651.05 / 1031.62 / 1202.05 mm` | `658.01 / 651.50 / 1041.20 / 1259.19 mm` |
| Time to success (mean) | `48.15 steps` (`2.41 s`) | — | — |
| Action smoothness `mean ||a_t-a_{t-1}||^2` | `0.037` | `3.965` | `0.000` |
| Joint limit hits (mean / ep) | `2.39` | `0.00` | `0.00` |
| Torque saturation (`qfrc_actuator`) mean / max | `1.69% / 59.80%` | `0.12% / 1.44%` | `0.00% / 0.00%` |
| `distance` sum | `-14.32 ± 10.57` | `-66.15 ± 22.10` | `-65.80 ± 23.28` |
| `success_bonus` sum *(first 10-step hold, ignores col)* | **`+0.98 ± 0.14`** | `0.00` | `0.00` |
| `action_smoothness` sum | `-0.037 ± 0.009` | `-3.965 ± 0.208` | `0.000` |
| `collision` sum | `-2.26 ± 10.81` | `0.00` | `0.00` |
| **Total reward** | **`-15.63 ± 16.63`** | **`-70.11 ± 22.08`** | **`-65.80 ± 23.28`** |

## 6. Speed Benchmark (preserved from previous 20,000-step run, `target_source="random"`, laptop CPU)

| `n_envs` (`DummyVecEnv`) | Total env steps | Elapsed (s) | Throughput (`env steps/s`) |
| :---: | ---: | ---: | ---: |
| `1` | `20,000` | `59.23` | `337.6` |
| `2` | `20,000` | `63.60` | `314.5` |
| **`4`** | `20,000` | `58.61` | **`341.3`** |
