# Phase 2 Report: Environment, Fixed Targets, DLS IK & Speed Benchmark

**Status:** **Gate checks PASSED (no PPO training performed; test targets unused)**

## 1. Files Built
- Config: [configs/phase2_env.yaml](../configs/phase2_env.yaml) (frozen IK: `damping_lambda: 0.1`, `gain_k: 0.5`)
- Environment: [src/gen3_lite_env.py](../src/gen3_lite_env.py) (`Gen3LiteReachEnv`, `obs=(32,)`, `act=(6,)`, 20 Hz / 25 substeps of `0.002 s`)
- Nominal model helper (gravity comp + FK + Jacobian): [src/gravity_comp.py](../src/gravity_comp.py) (`NominalGravityCompensator`)
- DLS IK baseline: [src/ik_controller.py](../src/ik_controller.py) (`DampedLeastSquaresIK`)
- Target generator: [src/generate_targets.py](../src/generate_targets.py) → `data/targets_val.npz` (seed 101, 100 targets, `z_min=0.067 m`), `data/targets_test.npz` (seed 202, 100 targets, `z_min=0.081 m`, **kept unused**)
- Unit tests + SB3 `check_env`: [tests/test_phase2_env.py](../tests/test_phase2_env.py) (**5 passed in 8.64s**)
- Evaluation & benchmark script: [src/phase2_eval.py](../src/phase2_eval.py)
- Raw Phase 2 output: [results/processed/phase2_validation.json](../results/processed/phase2_validation.json)

## 2. Automated Verification (`pytest tests/test_phase2_env.py -v`)
- `test_sb3_check_env`: **PASSED**
- `test_obs_noise_isolation_and_true_reward`: **PASSED** (`qvel`/`q_des` clean, `ee_to_target` from nominal FK of `q_meas`, reward uses true `tool_frame`)
- `test_smoothness_penalty_uses_zero_prev_action`: **PASSED**
- `test_ik_direction_preserving_scaling`: **PASSED**
- `test_target_files_valid`: **PASSED**

## 3. DLS IK Tuning on Validation Targets ONLY (`data/targets_val.npz`)
Best config (frozen in `configs/phase2_env.yaml`): **`lambda = 0.1`, `k = 0.5`**.
- **Success rate:** **`91.0%` (91 / 100)**
- **Collision rate:** `8.0%` (8 / 100) — straight-line IK hits self/floor on 8 folded/low targets
- **Final position error:** mean `16.58 mm`, **median `0.11 mm`**, p95 `122.92 mm`, max `494.92 mm`
- **Time to success (91 successes):** mean `48.62` steps (`2.43 s`)
- **Torque saturation (`qfrc_actuator`):** `0.00%` (max peak `13.82 Nm` on `joint_2`)
- **Joint limit hits:** mean `1.03` / episode

Full 15-config grid (`lambda ∈ {0.02, 0.05, 0.1}`, `k ∈ {0.5, 0.8, 1.0, 1.5, 2.0}`) is in [results/processed/phase2_validation.json](../results/processed/phase2_validation.json).

## 4. Validation Metrics & Reward Term Breakdown (100 val targets, nominal)

| Metric / Episode Reward Sum Mean | Tuned DLS IK (`λ=0.1, k=0.5`) | Random Policy | Zero-Action Policy |
| --- | ---: | ---: | ---: |
| Success rate | **`91.0%`** | `0.0%` | `0.0%` |
| Collision rate | `8.0%` | `0.0%` | `0.0%` |
| Final pos error (mean / median) | `16.58 / 0.11 mm` | `654.68 / 651.05 mm` | `658.01 / 651.50 mm` |
| Action smoothness `mean ||a_t-a_{t-1}||^2` | `0.037` | `3.965` | `0.000` |
| Torque saturation (`qfrc_actuator`) | `0.00%` | `0.12%` | `0.00%` |
| `distance` sum | `-15.82 ± 12.20` | `-66.15 ± 22.10` | `-65.80 ± 23.28` |
| `success_bonus` sum | `+0.91 ± 0.29` | `0.00` | `0.00` |
| `action_smoothness` sum | `-0.035 ± 0.007` | `-3.965 ± 0.208` | `0.000` |
| `collision` sum | `-0.08 ± 0.27` | `0.00` | `0.00` |
| **Total reward** | **`-15.02 ± 12.38`** | **`-70.11 ± 22.08`** | **`-65.80 ± 23.28`** |

### Reward-scale observation (NO silent changes made — proposal for approval)
With the current spec (`-distance`, `+1.0` bonus, `-1.0` collision, early exit on collision):
- A collision terminates the episode immediately with `-1.0`, so **colliding early gives a higher total return than lingering far from the target for 100 steps (`-65.8`)**. This is a classic reward-hacking incentive for PPO.
- Also, the `+1.0` success bonus is only ~6% of the typical `-15.8` distance sum.
- **Proposal (if you want to change before Phase 3):** e.g., increase `collision_penalty` to `-50.0` (or `-100.0`, worse than a full 100-step timeout at typical distance), or leave the reward unchanged if you want to strictly follow the original spec and test whether PPO avoids it anyway.

## 5. Speed Benchmark (Laptop CPU: Ryzen 3 3250U, no rendering)
| `n_envs` (`DummyVecEnv`) | Total steps | Elapsed (s) | Throughput (`steps/s`) |
| :---: | ---: | ---: | ---: |
| `1` | `200` | `0.344` | `581.5` |
| **`2`** | `400` | `0.633` | **`631.8`** |
| `4` | `800` | `2.287` | `349.8` |

`n_envs = 2` is the fastest setting on the laptop CPU (`~632 env steps/s`).
