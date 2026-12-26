"""Phase 0 software check: train SB3 PPO on Reacher-v5 with logging and checkpoint resume."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import random
import re
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_package_versions() -> dict[str, str]:
    packages = [
        "gymnasium",
        "mujoco",
        "stable-baselines3",
        "tensorboard",
        "torch",
        "numpy",
        "PyYAML",
    ]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def make_env(env_id: str, seed: int, rank: int, monitor_dir: Path | None = None):
    def _init():
        env = gym.make(env_id)
        env.reset(seed=seed + rank)
        if monitor_dir is not None:
            monitor_file = str(monitor_dir / f"monitor_rank{rank}")
            env = Monitor(env, filename=monitor_file)
        else:
            env = Monitor(env)
        return env

    return _init


def build_vec_env(env_id: str, n_envs: int, seed: int, vec_env_type: str, monitor_dir: Path):
    env_fns = [make_env(env_id, seed, i, monitor_dir) for i in range(n_envs)]
    if vec_env_type == "subproc" and n_envs > 1:
        return SubprocVecEnv(env_fns)
    return DummyVecEnv(env_fns)


def find_latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    if not checkpoint_dir.exists():
        return None
    checkpoints = list(checkpoint_dir.glob("*.zip"))
    if not checkpoints:
        return None

    def step_key(p: Path) -> tuple[int, float]:
        match = re.search(r"_(\d+)_steps\.zip$", p.name)
        steps = int(match.group(1)) if match else -1
        return (steps, p.stat().st_mtime)

    return max(checkpoints, key=step_key)


def save_metadata(
    meta_path: Path,
    cfg: dict[str, Any],
    start_steps: int,
    end_steps: int,
    elapsed_sec: float,
    resumed_from: str | None,
    eval_mean_reward: float,
    eval_std_reward: float,
    eval_mean_len: float,
) -> None:
    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "package_versions": get_package_versions(),
        "seed": cfg["seed"],
        "env_id": cfg["env_id"],
        "resumed_from": resumed_from,
        "start_timesteps": start_steps,
        "end_timesteps": end_steps,
        "elapsed_seconds": round(elapsed_sec, 2),
        "eval_episodes": cfg["eval_episodes"],
        "eval_mean_reward": round(float(eval_mean_reward), 4),
        "eval_std_reward": round(float(eval_std_reward), 4),
        "eval_mean_length": round(float(eval_mean_len), 2),
        "config": cfg,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 0: SB3 PPO software check on Reacher-v5.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/phase0_reacher.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for output directory (useful for Colab Google Drive paths).",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Optional override for target total timesteps.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint in checkpoint_dir.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Explicit checkpoint .zip path to resume from.",
    )
    parser.add_argument(
        "--run-label",
        type=str,
        default="run",
        help="Label appended to metadata JSON filename.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    output_dir = args.output_dir if args.output_dir is not None else Path(cfg["paths"]["output_dir"])
    tb_log_dir = output_dir / "tensorboard" if args.output_dir is not None else Path(cfg["paths"]["tb_log_dir"])
    checkpoint_dir = output_dir / "checkpoints" if args.output_dir is not None else Path(cfg["paths"]["checkpoint_dir"])
    final_model_path = output_dir / "final_model" if args.output_dir is not None else Path(cfg["paths"]["final_model_path"])
    monitor_dir = output_dir / "monitor"
    eval_log_dir = output_dir / "eval"

    for d in (output_dir, tb_log_dir, checkpoint_dir, monitor_dir, eval_log_dir):
        d.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["seed"])
    n_envs = int(cfg["n_envs"])
    target_total_steps = int(args.total_timesteps if args.total_timesteps is not None else cfg["total_timesteps"])

    set_global_seeds(seed)

    vec_env = build_vec_env(
        env_id=cfg["env_id"],
        n_envs=n_envs,
        seed=seed,
        vec_env_type=cfg.get("vec_env_type", "dummy"),
        monitor_dir=monitor_dir,
    )
    eval_env = DummyVecEnv([make_env(cfg["env_id"], seed + 1000, 0)])

    resumed_from: str | None = None
    ckpt_path: Path | None = None
    if args.resume_from is not None:
        ckpt_path = args.resume_from
    elif args.resume:
        ckpt_path = find_latest_checkpoint(checkpoint_dir)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint .zip found in {checkpoint_dir} to resume from.")

    if ckpt_path is not None:
        print(f"[Phase 0] Resuming PPO from checkpoint: {ckpt_path}")
        model = PPO.load(str(ckpt_path), env=vec_env, device=cfg["ppo"].get("device", "cpu"))
        model.tensorboard_log = str(tb_log_dir)
        resumed_from = str(ckpt_path)
        reset_num_timesteps = False
    else:
        print(f"[Phase 0] Starting fresh PPO training on {cfg['env_id']} (seed={seed}, n_envs={n_envs})")
        ppo_cfg = cfg["ppo"]
        model = PPO(
            policy=ppo_cfg["policy"],
            env=vec_env,
            learning_rate=ppo_cfg["learning_rate"],
            n_steps=ppo_cfg["n_steps"],
            batch_size=ppo_cfg["batch_size"],
            n_epochs=ppo_cfg["n_epochs"],
            gamma=ppo_cfg["gamma"],
            gae_lambda=ppo_cfg["gae_lambda"],
            clip_range=ppo_cfg["clip_range"],
            ent_coef=ppo_cfg["ent_coef"],
            vf_coef=ppo_cfg["vf_coef"],
            max_grad_norm=ppo_cfg["max_grad_norm"],
            device=ppo_cfg.get("device", "cpu"),
            seed=seed,
            tensorboard_log=str(tb_log_dir),
            verbose=1,
        )
        reset_num_timesteps = True

    start_steps = int(model.num_timesteps)
    remaining_steps = target_total_steps - start_steps
    if remaining_steps <= 0:
        print(f"[Phase 0] Model already at {start_steps} steps (target={target_total_steps}). Nothing to train.")
        elapsed = 0.0
    else:
        # CheckpointCallback counts calls, where 1 call = n_envs env steps.
        save_freq = max(1, int(cfg["checkpoint_freq_steps"]) // n_envs)
        eval_freq = max(1, int(cfg["eval_freq_steps"]) // n_envs)

        checkpoint_cb = CheckpointCallback(
            save_freq=save_freq,
            save_path=str(checkpoint_dir),
            name_prefix="ppo_reacher",
            save_replay_buffer=False,
            save_vecnormalize=False,
        )
        eval_cb = EvalCallback(
            eval_env,
            best_model_save_path=str(eval_log_dir / "best_model"),
            log_path=str(eval_log_dir),
            eval_freq=eval_freq,
            n_eval_episodes=int(cfg["eval_episodes"]),
            deterministic=True,
            render=False,
        )
        callbacks = CallbackList([checkpoint_cb, eval_cb])

        print(f"[Phase 0] Training from {start_steps} to {target_total_steps} steps (+{remaining_steps} steps)...")
        t0 = time.perf_counter()
        model.learn(
            total_timesteps=remaining_steps,
            callback=callbacks,
            reset_num_timesteps=reset_num_timesteps,
            tb_log_name="PPO",
            progress_bar=False,
        )
        elapsed = time.perf_counter() - t0

    end_steps = int(model.num_timesteps)

    # Save an explicit resume checkpoint at end of this segment too.
    segment_ckpt = checkpoint_dir / f"ppo_reacher_{end_steps}_steps.zip"
    model.save(str(segment_ckpt.with_suffix("")))
    model.save(str(final_model_path))

    mean_reward, std_reward = evaluate_policy(
        model, eval_env, n_eval_episodes=int(cfg["eval_episodes"]), deterministic=True, return_episode_rewards=False
    )
    ep_rewards, ep_lengths = evaluate_policy(
        model, eval_env, n_eval_episodes=int(cfg["eval_episodes"]), deterministic=True, return_episode_rewards=True
    )
    mean_len = float(np.mean(ep_lengths))
    mean_reward = float(np.mean(ep_rewards))
    std_reward = float(np.std(ep_rewards))

    meta_path = output_dir / f"metadata_{args.run_label}_{end_steps}.json"
    save_metadata(
        meta_path=meta_path,
        cfg=cfg,
        start_steps=start_steps,
        end_steps=end_steps,
        elapsed_sec=elapsed,
        resumed_from=resumed_from,
        eval_mean_reward=mean_reward,
        eval_std_reward=std_reward,
        eval_mean_len=mean_len,
    )

    print(f"[Phase 0] Done. Steps: {start_steps} -> {end_steps} ({elapsed:.1f}s)")
    print(f"[Phase 0] Saved checkpoint: {segment_ckpt}")
    print(f"[Phase 0] Saved final model: {final_model_path}.zip")
    print(f"[Phase 0] Eval ({cfg['eval_episodes']} eps): reward = {mean_reward:.3f} +/- {std_reward:.3f}, mean_len = {mean_len:.1f}")
    print(f"[Phase 0] Saved metadata: {meta_path}")

    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
