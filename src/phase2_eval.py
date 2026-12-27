"""Phase 2 evaluation script (validation targets ONLY — test targets are never touched).

1. Tunes DLS IK (damping_lambda, gain_k) on the 100 validation targets.
2. Evaluates tuned DLS IK, random/untrained policy, and zero-action policy on the
   same 100 validation targets & start poses, logging every metric and reward term.
3. Benchmarks environment stepping speed on laptop CPU (1, 2, 4 DummyVecEnv envs).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv

from gen3_lite_env import Gen3LiteReachEnv
from ik_controller import DampedLeastSquaresIK


VAL_TARGETS = Path("data/targets_val.npz")  # test targets MUST stay unused in Phase 2
OUT_JSON = Path("results/processed/phase2_validation.json")


def evaluate_policy(
    env: Gen3LiteReachEnv,
    policy_fn,
    n_targets: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    successes = 0
    collisions = 0
    final_errs = []
    times_to_success = []
    ep_smooth_vals = []
    ep_limit_hits = []
    ep_sat_pcts = []
    ep_peak_qfrc = []

    r_sums = {"distance": [], "success_bonus": [], "action_smoothness": [], "collision": [], "total": []}

    for idx in range(n_targets):
        obs, info = env.reset(seed=seed + idx, options={"target_idx": idx})
        done = False
        sum_d = sum_b = sum_s = sum_c = 0.0
        step_smooth = []

        while not done:
            action = policy_fn(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            rt = info["reward_terms"]
            sum_d += rt["distance"]
            sum_b += rt["success_bonus"]
            sum_s += rt["action_smoothness"]
            sum_c += rt["collision"]
            step_smooth.append(-rt["action_smoothness"] / max(1e-12, env.r_smooth_coef))

        if info["is_success"]:
            successes += 1
            if info["first_success_step"] is not None:
                times_to_success.append(int(info["first_success_step"]))
        if info["collision"]:
            collisions += 1

        final_errs.append(float(info["true_distance_m"]))
        ep_smooth_vals.append(float(np.mean(step_smooth)) if step_smooth else 0.0)
        ep_limit_hits.append(int(info["ep_joint_limit_hits"]))
        ep_sat_pcts.append(float(info["ep_sat_pct"]))
        ep_peak_qfrc.append(float(np.max(info["ep_peak_qfrc_actuator_nm"])))

        r_sums["distance"].append(sum_d)
        r_sums["success_bonus"].append(sum_b)
        r_sums["action_smoothness"].append(sum_s)
        r_sums["collision"].append(sum_c)
        r_sums["total"].append(sum_d + sum_b + sum_s + sum_c)

    fe = np.array(final_errs)
    return {
        "n_episodes": n_targets,
        "success_rate": float(successes / n_targets),
        "success_count": int(successes),
        "collision_rate": float(collisions / n_targets),
        "collision_count": int(collisions),
        "final_pos_err_mean_mm": float(np.mean(fe) * 1000.0),
        "final_pos_err_median_mm": float(np.median(fe) * 1000.0),
        "final_pos_err_p95_mm": float(np.percentile(fe, 95) * 1000.0),
        "final_pos_err_max_mm": float(np.max(fe) * 1000.0),
        "time_to_success_mean_steps": float(np.mean(times_to_success)) if times_to_success else None,
        "time_to_success_mean_s": float(np.mean(times_to_success) * 0.05) if times_to_success else None,
        "action_smoothness_mean_sq_diff": float(np.mean(ep_smooth_vals)),
        "joint_limit_hits_mean_per_ep": float(np.mean(ep_limit_hits)),
        "torque_sat_pct_mean": float(np.mean(ep_sat_pcts)),
        "torque_sat_pct_max": float(np.max(ep_sat_pcts)),
        "peak_qfrc_actuator_max_nm": float(np.max(ep_peak_qfrc)),
        "reward_terms_ep_sum_mean": {k: float(np.mean(v)) for k, v in r_sums.items()},
        "reward_terms_ep_sum_std": {k: float(np.std(v)) for k, v in r_sums.items()},
    }


def benchmark_speed(cfg_path: str, n_steps_per_env: int = 200) -> list[dict[str, Any]]:
    results = []
    for n_envs in [1, 2, 4]:
        vec = DummyVecEnv([
            (lambda: Gen3LiteReachEnv(config_path=cfg_path, targets_path=VAL_TARGETS))
            for _ in range(n_envs)
        ])
        vec.reset()
        rng = np.random.default_rng(0)
        t0 = time.perf_counter()
        for _ in range(n_steps_per_env):
            actions = rng.uniform(-1.0, 1.0, size=(n_envs, 6)).astype(np.float32)
            vec.step(actions)
        elapsed = time.perf_counter() - t0
        total_steps = n_envs * n_steps_per_env
        results.append({
            "n_envs": n_envs,
            "total_env_steps": total_steps,
            "elapsed_s": round(elapsed, 3),
            "steps_per_sec": round(total_steps / elapsed, 1),
        })
        vec.close()
    return results


def main() -> None:
    cfg_path = "configs/phase2_env.yaml"
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    env = Gen3LiteReachEnv(config_path=cfg_path, targets_path=VAL_TARGETS, obs_noise_std=0.0)

    # 1. Tune DLS IK (lambda, k) on validation targets ONLY.
    lambdas = cfg["ik"]["tune_lambdas"]
    gains = cfg["ik"]["tune_gains"]
    grid_results = []
    best_key = None
    best_cfg = None
    best_res = None

    print(f"[Phase 2] Tuning DLS IK over {len(lambdas)}x{len(gains)} = {len(lambdas)*len(gains)} configs on 100 val targets...")
    for lam in lambdas:
        for k in gains:
            ik = DampedLeastSquaresIK(
                mjcf_path=cfg["mjcf_path"],
                tool_site_name=cfg["tool_site_name"],
                action_scale_rad=cfg["action_scale_rad"],
                damping_lambda=lam,
                gain_k=k,
            )
            res = evaluate_policy(env, lambda obs, info, _ik=ik: _ik.compute_action(info["q_meas"], info["target_pos"]))
            row = {
                "lambda": float(lam),
                "k": float(k),
                "success_rate": res["success_rate"],
                "collision_rate": res["collision_rate"],
                "final_pos_err_mean_mm": res["final_pos_err_mean_mm"],
                "final_pos_err_median_mm": res["final_pos_err_median_mm"],
                "torque_sat_pct_mean": res["torque_sat_pct_mean"],
                "total_reward_mean": res["reward_terms_ep_sum_mean"]["total"],
            }
            grid_results.append(row)
            # Rank: highest success rate, then lowest collision rate, then lowest mean final error.
            key = (res["success_rate"], -res["collision_rate"], -res["final_pos_err_mean_mm"])
            print(
                f"  lam={lam:.2f} k={k:.1f} -> succ={res['success_rate']*100:5.1f}%, "
                f"col={res['collision_rate']*100:4.1f}%, "
                f"final_err={res['final_pos_err_mean_mm']:6.2f} mm, "
                f"sat={res['torque_sat_pct_mean']:4.2f}%",
                flush=True,
            )
            if best_key is None or key > best_key:
                best_key = key
                best_cfg = (float(lam), float(k))
                best_res = res

    print(
        f"[Phase 2] Best DLS IK (val): lambda={best_cfg[0]}, k={best_cfg[1]} -> "
        f"success={best_res['success_rate']*100:.1f}%, col={best_res['collision_rate']*100:.1f}%, "
        f"final_err_mean={best_res['final_pos_err_mean_mm']:.2f} mm, "
        f"sat={best_res['torque_sat_pct_mean']:.2f}%"
    )

    # 2. Evaluate baseline policies on the exact same 100 validation targets.
    rng = np.random.default_rng(123)
    res_random = evaluate_policy(
        env, lambda obs, info: rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
    )
    res_zero = evaluate_policy(
        env, lambda obs, info: np.zeros(6, dtype=np.float32)
    )
    env.close()

    # 3. Speed benchmark (1, 2, 4 DummyVecEnv envs on CPU, no rendering).
    speed = benchmark_speed(cfg_path, n_steps_per_env=200)
    for s in speed:
        print(f"[Phase 2] Speed n_envs={s['n_envs']}: {s['steps_per_sec']} env steps/s ({s['elapsed_s']} s for {s['total_env_steps']} steps)")

    out = {
        "targets_used": str(VAL_TARGETS),
        "test_targets_touched": False,
        "ik_tuning_grid": grid_results,
        "best_ik_params": {"damping_lambda": best_cfg[0], "gain_k": best_cfg[1]},
        "val_eval_tuned_ik": best_res,
        "val_eval_random_policy": res_random,
        "val_eval_zero_action_policy": res_zero,
        "speed_benchmark": speed,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Phase 2] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
