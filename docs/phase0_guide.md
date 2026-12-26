# Phase 0 Guide: Software Check (`Reacher-v5`)

## What Phase 0 checks
Phase 0 only checks that our software tools work properly on both the laptop and Google Colab:
- **Gymnasium + MuJoCo** can create and step `Reacher-v5`
- **Stable-Baselines3 PPO** can train on CPU with 2 parallel environments
- **TensorBoard** logs are written during training
- **Checkpoints** can be saved, stopped, and resumed cleanly without resetting the step counter

This is **not** a Gen3 Lite experiment and does not test any research claim.

## Files
- [configs/phase0_reacher.yaml](../configs/phase0_reacher.yaml): All settings (environment name, random seed, number of environments, total steps, checkpoint interval, PPO hyperparameters, and output paths).
- [src/phase0_train.py](../src/phase0_train.py): The training script. It builds vectorized `Reacher-v5` environments, wraps them with `Monitor` so episode rewards and lengths are recorded, runs standard SB3 `PPO`, saves checkpoints periodically, writes TensorBoard logs, evaluates deterministically, and saves a metadata JSON file containing exact package versions, seed, and timings.
- [tests/test_phase0_check.py](../tests/test_phase0_check.py): Quick automated smoke test checking config validity, environment creation, saving, loading, and resuming PPO.
- [notebooks/phase0_colab.ipynb](../notebooks/phase0_colab.ipynb): Google Colab notebook that mounts Google Drive, installs pinned versions from `requirements.txt`, trains 50,000 steps, resumes to 100,000 steps from Drive, and opens TensorBoard.
- `requirements.txt`: Exact pinned package versions installed in `.venv`.

## How to run on laptop (PowerShell)
```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run smoke tests
pytest tests/test_phase0_check.py -v

# Part 1: train 0 -> 50,000 steps
python src/phase0_train.py --config configs/phase0_reacher.yaml --total-timesteps 50000 --run-label laptop_part1

# Part 2: resume 50,000 -> 100,000 steps from the latest checkpoint
python src/phase0_train.py --config configs/phase0_reacher.yaml --resume --total-timesteps 100000 --run-label laptop_part2_resumed

# View TensorBoard logs
tensorboard --logdir results/raw/phase0_reacher/seed_42/software_check/tensorboard
```

## How to run on Google Colab
1. Upload this project folder (or push to GitHub and clone it) into Colab.
2. Open `notebooks/phase0_colab.ipynb` in Google Colab.
3. Run cells 1–6 in order.
   - Cell 4 trains `0 -> 50,000` steps and saves checkpoints directly to Google Drive.
   - Cell 5 resumes from the latest checkpoint on Drive and finishes `50,000 -> 100,000` steps.
   - Cell 6 checks the saved files and opens TensorBoard.
4. Record the resulting `metadata_colab_*.json` outputs to verify the Colab half of the Phase 0 gate.
