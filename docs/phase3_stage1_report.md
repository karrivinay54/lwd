# Phase 3, Stage 1 Report: Nominal PPO Pipeline Check (100k Laptop Run)

**Status:** **Software, logging, and paired checkpoint resume PASSED — awaiting approval for Stage 2** (no long run performed; `data/targets_test.npz` unused).

## 1. What Was Built
- [PLAN.md](../PLAN.md) — updated with approved Phase 2 decisions.
- [configs/phase3_nominal_ppo.yaml](../configs/phase3_nominal_ppo.yaml) — all settings starting from SB3 PPO defaults (`lr=3e-4`, `n_steps=2048`, `batch_size=64`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.0`), `VecNormalize` (`norm_obs=True`, `norm_reward=False`, `clip_obs=10.0`), `train_target_source="random"`, `val_targets_path="data/targets_val.npz"`.
- [src/phase3_train.py](../src/phase3_train.py) — standard SB3 `PPO` training script with:
  - `PairedCheckpointCallback` saving **both** `ppo_gen3_<steps>_steps.zip` and `ppo_gen3_<steps>_steps_vecnormalize.pkl`
  - Exact `--resume` loading both model and `VecNormalize` stats with `reset_num_timesteps=False`
  - `ValEvalCallback` evaluating deterministically on all 100 fixed validation targets with **frozen** `VecNormalize` stats and logging success, collisions, final error, joint limit hits, torque saturation, and all reward terms to TensorBoard
  - `--benchmark` mode comparing `DummyVecEnv` vs `SubprocVecEnv` **with PPO updates**
- [notebooks/phase3_colab.ipynb](../notebooks/phase3_colab.ipynb) — Google Colab notebook with Drive-backed paired checkpoints and resume cell.
- Speed benchmark raw output: [results/processed/phase3_stage1_speed.json](../results/processed/phase3_stage1_speed.json).

## 2. Speed Comparison (`DummyVecEnv` vs `SubprocVecEnv`, **with PPO updates**, 8,192 steps each)

| `vec_env_type` | `n_envs` | Elapsed (s) | Throughput (`steps/s`) |
| --- | :---: | ---: | ---: |
| `dummy` | `2` | `37.42` | `218.9` |
| `dummy` | `4` | `33.18` | `246.9` |
| `subproc` | `2` | `33.03` | `248.0` |
| **`subproc`** | **`4`** | **`27.63`** | **`296.5`** |

`SubprocVecEnv` with `n_envs = 4` was fastest (`+35%` over `DummyVecEnv` with `n_envs = 2`) and was selected in `configs/phase3_nominal_ppo.yaml`.

## 3. Laptop 100k Stop-and-Resume Run (`seed=42`, `subproc`, `n_envs=4`)
- **Part 1 (`0 → 57,344` steps):** `249.6 s` (`229.7 FPS` incl. periodic 100-ep val evals).
- **Part 2 (`57,344 → 106,496` steps, separate Python process, `--resume`):** `236.5 s` (`207.8 FPS`). Resumed both `ppo_gen3_57344_steps.zip` and `ppo_gen3_57344_steps_vecnormalize.pkl` without resetting `num_timesteps`.
- **Paired checkpoints saved:** `25000`, `50000`, `57344`, `57348`, `82348`, `106496` steps (each has matching `.zip` + `_vecnormalize.pkl`).
- **TensorBoard:** 2 valid event files inside `tensorboard/PPO_1/` with all `rollout/*`, `train/*`, and `eval/*` metrics.

### Training curve (rollout)
- `ep_rew_mean`: **`-79.4` (8k) → `-70.1` (16k) → `-67.9` (25k) → `-61.7` (41k) → `-56.8` (57k) → `-51.9` (82k) → `-48.2` (106k)**
- `explained_variance`: **`0.024` (16k) → `0.595` (25k) → `0.851` → `0.923` → `0.948` (74k) → `0.923` (106k)**
- `value_loss`: **`44.0` → `2.04`**
- `std`: **`0.995` → `0.942`** (still exploring widely at 106k steps)

### Validation curve (100 fixed val targets, deterministic, frozen `VecNormalize` stats)

| Steps | Success | Col rate | Col steps/ep | Final err mean / med (mm) | Dist rew | Col rew | Total rew | Torque sat |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `25,000` | `0.0%` | `0.0%` | `0.00` | `518.0 / 469.7` | `-53.13` | `0.00` | `-53.13` | `0.00%` |
| `50,000` | `0.0%` | `27.0%` | `5.31` | `601.0 / 565.7` | `-52.88` | `-5.31` | `-58.19` | `1.55%` |
| `57,348` | `0.0%` | `34.0%` | `8.20` | `568.6 / 542.7` | `-50.60` | `-8.20` | `-58.81` | `3.24%` |
| `82,348` | `0.0%` | `55.0%` | `10.91` | `435.9 / 400.3` | `-43.07` | `-10.91` | `-53.99` | `4.33%` |
| `106,496` *(final)* | `0.0%` | `82.0%` | — | `428.2 / —` | — | — | `-59.32` | — |

## 4. Minor Issues Found
1. **Immediate extra eval/checkpoint after resume:** Because `_last_saved` and `_last_eval` in the callbacks initialized to `0`, resuming at `57,344` triggered an immediate checkpoint + eval at `57,348`. Easy fix: set both to `self.model.num_timesteps` in `_init_callback()`.
2. **Rising collision rate at 100k steps:** Distance reward improved steadily (`-53.1 → -43.1`, final error `601 → 428 mm`), but collisions jumped `0% → 82%` because the policy is still in early exploration (`std=0.942`). Needs a much longer run before concluding whether SB3 defaults reach the 90% target without reward/hyperparameter tuning.

## 5. Proposed Training Budget for Phase 3, Stage 2 (Colab)
- **Measured laptop speed (with eval):** `~210–230 steps/s` (~`75 min` per 1M steps on laptop CPU).
- **Estimated Colab speed** *(based on Phase 0 ratio ~1.8× faster than laptop)*: `~380–420 steps/s` (**`~40–45 min` per 1M steps**).
- **Proposal:**
  - Start **1,000,000 steps** on Colab (`subproc`, `n_envs=4`, `eval_freq_steps=50000`, `checkpoint_freq_steps=100000`).
  - Inspect validation success, distance, and collision curves at 1M steps.
  - If still climbing, resume from Drive to **2,000,000–3,000,000 steps**.
