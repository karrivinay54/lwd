# Phase 3 Note: Observation Normalization Fix & Failed 3M Run

## 1. Failed 3M-step Run
- A 3M-step nominal PPO run failed to meet the Phase 3 objective (per student report).
- **Important transparency note:** The raw 3M-step logs, checkpoints, and `val_eval_history.json` are **not** stored in this repository, so no step-by-step metrics are recorded or estimated here.

## 2. Observation Bug Fixed
In `Gen3LiteReachEnv`, the 32-element observation vector ends with two bounded features:
- `obs[-2]`: measured success hold fraction (`obs_hold_count / 10.0`, capped at `1.0`)
- `obs[-1]`: measured bonus-already-given flag (`0.0` or `1.0`)

Standard SB3 `VecNormalize` normalized those two features along with the rest of the observation. Because both features stay `0.0` for most/all early training steps, their running variance stays near zero, causing huge spikes if/when they turn non-zero.

### Fix implemented (PPO settings & reward unchanged)
- Added [src/partial_vec_normalize.py](../src/partial_vec_normalize.py) (`PartialVecNormalize`, subclass of SB3 `VecNormalize` with `raw_tail_dims=2`). It normalizes and clips only `obs[..., :-2]` and returns `obs[..., -2:]` raw (unnormalized, unclipped).
- Updated [src/phase3_train.py](../src/phase3_train.py) to use `PartialVecNormalize` everywhere: training, paired checkpoints, `--resume` (`PartialVecNormalize.load`), `--benchmark`, and frozen validation evaluation (`train_vecnorm._normalize_obs(obs, train_vecnorm.obs_rms)`).
- Added [tests/test_partial_vec_normalize.py](../tests/test_partial_vec_normalize.py) verifying that the last 2 entries pass through unchanged in both 1D and batched forms, including after `save()` and `load()`.
