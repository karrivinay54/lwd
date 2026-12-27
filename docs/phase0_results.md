# Phase 0 Results: Software Check (`Reacher-v5`, `seed=42`)

**Status:** **PASSED on both Laptop and Google Colab** (including resume after full Colab runtime deletion).

| Run | Platform | Python | Steps (`start → end`) | Elapsed (s) | Resumed from | Eval mean reward ± std (10 eps) | Mean length |
| --- | --- | --- | :---: | ---: | --- | :---: | ---: |
| Laptop Part 1 | Windows 10 (x86_64) | `3.12.10` | `0 → 53,248` | `94.74` | `null` | `-9.7470 ± 1.9203` | `50.0` |
| Laptop Part 2 | Windows 10 (x86_64) | `3.12.10` | `53,248 → 102,400` | `106.96` | `checkpoints/ppo_reacher_53248_steps.zip` | `-9.4495 ± 3.9222` | `50.0` |
| **Colab Part 1** | Linux `6.6.159+` (x86_64) | `3.13.18` | `0 → 53,248` | `62.23` | `null` | `-10.6854 ± 1.6526` | `50.0` |
| **Colab Part 2** | Linux `6.6.159+` (x86_64) | `3.13.18` | `53,248 → 102,400` | `53.80` | `/content/drive/MyDrive/.../checkpoints/ppo_reacher_53248_steps.zip` | `-9.5222 ± 3.5704` | `50.0` |

## Package Versions (identical on both Laptop and Colab)
- `gymnasium`: `1.4.0`
- `mujoco`: `4.2.0`
- `stable-baselines3`: `2.9.2`
- `tensorboard`: `2.22.0`
- `torch`: `2.16.0`
- `numpy`: `2.5.5`
- `PyYAML`: `6.0.5`

## Raw Metadata Timestamps (UTC)
- Laptop Part 1: `2026-12-26T17:32:37Z`
- Laptop Part 2: `2026-12-26T17:37:05Z`
- Colab Part 1: `2026-12-27T08:18:05Z`
- Colab Part 2: `2026-12-27T08:27:03Z`
