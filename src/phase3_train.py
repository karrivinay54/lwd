"""Phase 3: Train SB3 PPO on Gen3LiteReachEnv with VecNormalize (obs only),
paired checkpoints (model + VecNormalize stats), validation-only evaluation logging
to TensorBoard, stop-and-resume support, and DummyVecEnv vs SubprocVecEnv benchmarking.

Never uses test targets.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from gen3_lite_env import Gen3LiteReachEnv
from partial_vec_normalize import PartialVecNormalize


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_package_versions() -> dict[str, str]:
    pkgs = ["gymnasium", "mujoco", "stable-baselines3", "tensorboard", "torch", "numpy", "PyYAML"]
    out = {}
    for p in pkgs:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = "not-installed"
    return out


def make_train_env(env_cfg: str, target_source: str, seed: int, rank: int, monitor_dir: Path | None):
    def _init():
        env = Gen3LiteReachEnv(target_source=target_source, config_path=env_cfg, obs_noise_std=0.0)
        env.reset(seed=seed + rank)
        if monitor_dir is not None:
            env = Monitor(env, filename=str(monitor_dir / f"monitor_rank{rank}"))
        else:
            env = Monitor(env)
        return env

    return _init


def build_vec_env(
    env_cfg: str,
    target_source: str,
    n_envs: int,
    seed: int,
    vec_env_type: str,
    monitor_dir: Path | None,
):
    fns = [make_train_env(env_cfg, target_source, seed, i, monitor_dir) for i in range(n_envs)]
    if vec_env_type == "subproc" and n_envs > 1:
        return SubprocVecEnv(fns)
    return DummyVecEnv(fns)


def find_latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    if not checkpoint_dir.exists():
        return None
    zips = list(checkpoint_dir.glob("ppo_gen3_*.zip"))
    if not zips:
        return None

    def step_key(p: Path) -> tuple[int, float]:
        m = re.search(r"_(\d+)_steps\.zip$", p.name)
        return (int(m.group(1)) if m else -1, p.stat().st_mtime)

    return max(zips, key=step_key)


def vecnorm_path_for_ckpt(ckpt_zip: Path) -> Path:
    stem = ckpt_zip.stem
    return ckpt_zip.parent / f"{stem}_vecnormalize.pkl"


def save_paired_checkpoint(model: PPO, vec_env: PartialVecNormalize, checkpoint_dir: Path, steps: int) -> tuple[Path, Path]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model_path = checkpoint_dir / f"ppo_gen3_{steps}_steps.zip"
    vn_path = checkpoint_dir / f"ppo_gen3_{steps}_steps_vecnormalize.pkl"
    model.save(str(model_path.with_suffix("")))
    vec_env.save(str(vn_path))
    return model_path, vn_path


def evaluate_on_validation(
    model: PPO,
    train_vecnorm: PartialVecNormalize,
    env_cfg: str,
    val_targets_path: str,
    n_episodes: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic evaluation on fixed validation targets using FROZEN PartialVecNormalize stats."""
    raw_env = Gen3LiteReachEnv(target_source=val_targets_path, config_path=env_cfg, obs_noise_std=0.0)
    # _normalize_obs uses obs_rms without updating it, keeping stats frozen during evaluation.
    def norm_obs(obs: np.ndarray) -> np.ndarray:
        return train_vecnorm._normalize_obs(obs, train_vecnorm.obs_rms)

    successes = 0
    collisions = 0
    col_steps = 0
    final_errs = []
    tts = []
    limit_hits = []
    sat_pcts = []
    r_sums = {"distance": [], "success_bonus": [], "action_smoothness": [], "collision": [], "total": []}

    for idx in range(n_episodes):
        obs, _ = raw_env.reset(seed=seed + idx, options={"target_idx": idx})
        done = False
        sd = sb = ss = sc = 0.0
        while not done:
            action, _ = model.predict(norm_obs(obs), deterministic=True)
            obs, _, terminated, truncated, info = raw_env.step(action)
            done = terminated or truncated
            rt = info["reward_terms"]
            sd += rt["distance"]
            sb += rt["success_bonus"]
            ss += rt["action_smoothness"]
            sc += rt["collision"]

        if info["is_success"]:
            successes += 1
            if info["first_success_step"] is not None:
                tts.append(int(info["first_success_step"]))
        if info["collision"]:
            collisions += 1
        col_steps += int(info["ep_collision_steps"])
        final_errs.append(float(info["true_distance_m"]) * 1000.0)
        limit_hits.append(int(info["ep_joint_limit_hits"]))
        sat_pcts.append(float(info["ep_sat_pct"]))
        r_sums["distance"].append(sd)
        r_sums["success_bonus"].append(sb)
        r_sums["action_smoothness"].append(ss)
        r_sums["collision"].append(sc)
        r_sums["total"].append(sd + sb + ss + sc)

    raw_env.close()
    fe = np.array(final_errs)
    return {
        "n_episodes": int(n_episodes),
        "success_rate": float(successes / n_episodes),
        "collision_rate": float(collisions / n_episodes),
        "collision_steps_mean": float(col_steps / n_episodes),
        "final_pos_err_mean_mm": float(np.mean(fe)),
        "final_pos_err_median_mm": float(np.median(fe)),
        "time_to_success_mean_steps": float(np.mean(tts)) if tts else None,
        "joint_limit_hits_mean": float(np.mean(limit_hits)),
        "torque_sat_pct_mean": float(np.mean(sat_pcts)),
        "reward_total_mean": float(np.mean(r_sums["total"])),
        "reward_distance_mean": float(np.mean(r_sums["distance"])),
        "reward_success_bonus_mean": float(np.mean(r_sums["success_bonus"])),
        "reward_action_smoothness_mean": float(np.mean(r_sums["action_smoothness"])),
        "reward_collision_mean": float(np.mean(r_sums["collision"])),
    }


class PairedCheckpointCallback(BaseCallback):
    """Saves BOTH SB3 PPO model and VecNormalize stats at exact step counts."""

    def __init__(self, save_freq_steps: int, checkpoint_dir: Path, vec_env: PartialVecNormalize):
        super().__init__()
        self.save_freq_steps = int(save_freq_steps)
        self.checkpoint_dir = checkpoint_dir
        self.vec_env = vec_env
        self._last_saved = 0

    def _init_callback(self) -> None:
        self._last_saved = self.model.num_timesteps

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_saved >= self.save_freq_steps:
            self._last_saved = self.num_timesteps
            mp, vp = save_paired_checkpoint(self.model, self.vec_env, self.checkpoint_dir, self.num_timesteps)
            print(f"[Checkpoint] Saved {mp.name} + {vp.name}", flush=True)
        return True


class ValEvalCallback(BaseCallback):
    """Periodic deterministic evaluation on validation targets with frozen VecNormalize stats."""

    def __init__(
        self,
        eval_freq_steps: int,
        env_cfg: str,
        val_targets_path: str,
        n_episodes: int,
        vec_env: PartialVecNormalize,
        history_path: Path,
        seed: int = 42,
    ):
        super().__init__()
        self.eval_freq_steps = int(eval_freq_steps)
        self.env_cfg = env_cfg
        self.val_targets_path = val_targets_path
        self.n_episodes = int(n_episodes)
        self.vec_env = vec_env
        self.history_path = history_path
        self.seed = int(seed)
        self._last_eval = 0
        self.history: list[dict[str, Any]] = []
        if self.history_path.exists():
            try:
                self.history = json.loads(self.history_path.read_text(encoding="utf-8"))
            except Exception:
                self.history = []
    def _init_callback(self) -> None:
        self._last_eval = self.model.num_timesteps
        
    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval >= self.eval_freq_steps:
            self._last_eval = self.num_timesteps
            res = evaluate_on_validation(
                self.model, self.vec_env, self.env_cfg, self.val_targets_path,
                n_episodes=self.n_episodes, seed=self.seed,
            )
            res["timesteps"] = int(self.num_timesteps)
            self.history.append(res)
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            self.history_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")

            # Log every required metric to TensorBoard.
            for k in [
                "success_rate", "collision_rate", "collision_steps_mean",
                "final_pos_err_mean_mm", "final_pos_err_median_mm",
                "joint_limit_hits_mean", "torque_sat_pct_mean",
                "reward_total_mean", "reward_distance_mean",
                "reward_success_bonus_mean", "reward_action_smoothness_mean",
                "reward_collision_mean",
            ]:
                self.logger.record(f"eval/{k}", res[k])
            self.logger.dump(self.num_timesteps)
            print(
                f"[ValEval @ {self.num_timesteps}] succ={res['success_rate']*100:.1f}%, "
                f"col={res['collision_rate']*100:.1f}%, err_mean={res['final_pos_err_mean_mm']:.1f} mm, "
                f"rew={res['reward_total_mean']:.2f}, sat={res['torque_sat_pct_mean']:.2f}%",
                flush=True,
            )
        return True


def run_benchmark(cfg: dict[str, Any], bench_steps: int = 8192) -> None:
    """Compare DummyVecEnv vs SubprocVecEnv speed INCLUDING PPO updates."""
    ppo_cfg = cfg["ppo"]
    results = []
    for vec_type in ["dummy", "subproc"]:
        for n_envs in [2, 4]:
            print(f"[Benchmark] vec_type={vec_type}, n_envs={n_envs}, steps={bench_steps} (with PPO updates)...", flush=True)
            raw_vec = build_vec_env(cfg["env_config"], "random", n_envs, cfg["seed"], vec_type, monitor_dir=None)
            vec = PartialVecNormalize(
                raw_vec,
                raw_tail_dims=2,
                norm_obs=cfg["vec_normalize"]["norm_obs"],
                norm_reward=cfg["vec_normalize"]["norm_reward"],
                clip_obs=cfg["vec_normalize"]["clip_obs"],
            )
            model = PPO(
                policy=ppo_cfg["policy"],
                env=vec,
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
                device=ppo_cfg["device"],
                seed=cfg["seed"],
                verbose=0,
            )
            t0 = time.perf_counter()
            model.learn(total_timesteps=bench_steps, reset_num_timesteps=True)
            elapsed = time.perf_counter() - t0
            actual = int(model.num_timesteps)
            fps = actual / elapsed
            print(f"  -> {fps:.1f} steps/s ({elapsed:.2f}s for {actual} steps)", flush=True)
            results.append({
                "vec_env_type": vec_type,
                "n_envs": n_envs,
                "actual_timesteps": actual,
                "elapsed_s": round(elapsed, 2),
                "steps_per_sec": round(fps, 1),
            })
            vec.close()

    out_path = Path("results/processed/phase3_stage1_speed.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Benchmark] Saved {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/phase3_nominal_ppo.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--run-label", type=str, default="run")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=8192)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.benchmark:
        run_benchmark(cfg, bench_steps=args.benchmark_steps)
        return

    output_dir = args.output_dir if args.output_dir is not None else Path(cfg["paths"]["output_dir"])
    tb_dir = output_dir / "tensorboard"
    ckpt_dir = output_dir / "checkpoints"
    monitor_dir = output_dir / "monitor"
    eval_history_path = output_dir / "val_eval_history.json"
    for d in (output_dir, tb_dir, ckpt_dir, monitor_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Guardrail: never allow val or test files as training target source.
    train_src = str(cfg["train_target_source"])
    if train_src != "random":
        raise ValueError(f"Phase 3 training must use train_target_source='random', got '{train_src}'.")

    seed = int(cfg["seed"])
    set_global_seeds(seed)
    n_envs = int(cfg["n_envs"])
    target_steps = int(args.total_timesteps if args.total_timesteps is not None else cfg["total_timesteps"])

    raw_vec = build_vec_env(
        cfg["env_config"], train_src, n_envs, seed, cfg.get("vec_env_type", "dummy"), monitor_dir
    )

    ckpt_zip: Path | None = None
    if args.resume_from is not None:
        ckpt_zip = args.resume_from
    elif args.resume:
        ckpt_zip = find_latest_checkpoint(ckpt_dir)
        if ckpt_zip is None:
            raise FileNotFoundError(f"No checkpoint .zip found in {ckpt_dir}")

    ppo_cfg = cfg["ppo"]
    vn_cfg = cfg["vec_normalize"]
    if ckpt_zip is not None:
        vn_path = vecnorm_path_for_ckpt(ckpt_zip)
        if not vn_path.exists():
            raise FileNotFoundError(f"Missing matching VecNormalize stats file: {vn_path}")
        print(f"[Phase 3] Resuming PPO from {ckpt_zip} and VecNormalize from {vn_path}", flush=True)
        vec_env = PartialVecNormalize.load(str(vn_path), raw_vec)
        if not isinstance(vec_env, PartialVecNormalize):
            raise TypeError(f"Expected PartialVecNormalize checkpoint at {vn_path}, got {type(vec_env).__name__}")
        vec_env.training = True
        vec_env.norm_reward = bool(vn_cfg["norm_reward"])
        model = PPO.load(str(ckpt_zip), env=vec_env, device=ppo_cfg["device"])
        model.set_random_seed(seed + int(model.num_timesteps))
        model.tensorboard_log = str(tb_dir)
        resumed_from = str(ckpt_zip)
        reset_num_timesteps = False
    else:
        print(f"[Phase 3] Starting fresh nominal PPO (seed={seed}, n_envs={n_envs}, vec={cfg.get('vec_env_type','dummy')})", flush=True)
        vec_env = PartialVecNormalize(
            raw_vec,
            raw_tail_dims=2,
            norm_obs=bool(vn_cfg["norm_obs"]),
            norm_reward=bool(vn_cfg["norm_reward"]),
            clip_obs=float(vn_cfg["clip_obs"]),
        )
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
            device=ppo_cfg["device"],
            seed=seed,
            tensorboard_log=str(tb_dir),
            verbose=1,
        )
        resumed_from = None
        reset_num_timesteps = True

    start_steps = int(model.num_timesteps)
    remaining = target_steps - start_steps
    elapsed = 0.0
    if remaining > 0:
        cbs = CallbackList([
            PairedCheckpointCallback(int(cfg["checkpoint_freq_steps"]), ckpt_dir, vec_env),
            ValEvalCallback(
                eval_freq_steps=int(cfg["eval_freq_steps"]),
                env_cfg=cfg["env_config"],
                val_targets_path=cfg["val_targets_path"],
                n_episodes=int(cfg["eval_episodes"]),
                vec_env=vec_env,
                history_path=eval_history_path,
                seed=seed,
            ),
        ])
        t0 = time.perf_counter()
        model.learn(
            total_timesteps=remaining,
            callback=cbs,
            reset_num_timesteps=reset_num_timesteps,
            tb_log_name="PPO",
            progress_bar=False,
        )
        elapsed = time.perf_counter() - t0
    else:
        print(f"[Phase 3] Already at {start_steps} steps (target={target_steps}).", flush=True)

    end_steps = int(model.num_timesteps)
    mp, vp = save_paired_checkpoint(model, vec_env, ckpt_dir, end_steps)
    model.save(str(output_dir / "final_model"))
    vec_env.save(str(output_dir / "final_vecnormalize.pkl"))

    # Final validation evaluation for this segment (frozen VecNormalize stats).
    final_eval = evaluate_on_validation(
        model, vec_env, cfg["env_config"], cfg["val_targets_path"],
        n_episodes=int(cfg["eval_episodes"]), seed=seed,
    )
    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "package_versions": get_package_versions(),
        "seed": seed,
        "resumed_from": resumed_from,
        "start_timesteps": start_steps,
        "end_timesteps": end_steps,
        "elapsed_seconds": round(elapsed, 2),
        "avg_fps": round((end_steps - start_steps) / elapsed, 1) if elapsed > 0 else 0.0,
        "checkpoint_model": str(mp),
        "checkpoint_vecnormalize": str(vp),
        "final_val_eval": final_eval,
        "config": cfg,
    }
    meta_path = output_dir / f"metadata_{args.run_label}_{end_steps}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Phase 3] Done: {start_steps} -> {end_steps} ({elapsed:.1f}s, {meta['avg_fps']} FPS)", flush=True)
    print(f"[Phase 3] Final val eval: succ={final_eval['success_rate']*100:.1f}%, col={final_eval['collision_rate']*100:.1f}%, err_mean={final_eval['final_pos_err_mean_mm']:.1f} mm, rew={final_eval['reward_total_mean']:.2f}", flush=True)
    vec_env.close()


if __name__ == "__main__":
    main()
