"""Generate fixed, reachable validation (100) and test (100) target sets.

Every target is the world-frame tool_frame position of a random collision-free
joint configuration (ncon == 0) with:
- tool height z >= 0.05 m
- distance from tool_frame at nominal start pose >= 0.10 m
"""

from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np
import yaml


def sample_targets(
    model: mujoco.MjModel,
    site_id: int,
    n_targets: int,
    seed: int,
    start_q_nom: np.ndarray,
    min_height_m: float,
    min_dist_from_start_m: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    lows = model.jnt_range[:6, 0]
    highs = model.jnt_range[:6, 1]

    data.qpos[:6] = start_q_nom
    data.qvel[:6] = 0.0
    mujoco.mj_forward(model, data)
    start_tool = data.site_xpos[site_id].copy()

    targets = []
    q_poses = []
    attempts = 0
    while len(targets) < n_targets:
        attempts += 1
        q = rng.uniform(lows, highs)
        mujoco.mj_resetData(model, data)
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        if data.ncon == 0:
            p = data.site_xpos[site_id].copy()
            if p[2] >= min_height_m and float(np.linalg.norm(p - start_tool)) >= min_dist_from_start_m:
                targets.append(p)
                q_poses.append(q)
    return np.array(targets, dtype=np.float64), np.array(q_poses, dtype=np.float64), attempts


def main() -> None:
    cfg = yaml.safe_load(Path("configs/phase2_env.yaml").read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(cfg["mjcf_path"])
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, cfg["tool_site_name"])
    start_q_nom = np.array(cfg["start_q_nominal_rad"], dtype=np.float64)
    t_cfg = cfg["targets"]

    for split_name, path_key, n_key, seed_key in [
        ("val", "val_path", "n_val", "val_seed"),
        ("test", "test_path", "n_test", "test_seed"),
    ]:
        out_path = Path(t_cfg[path_key])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        targets, q_poses, attempts = sample_targets(
            model=model,
            site_id=sid,
            n_targets=int(t_cfg[n_key]),
            seed=int(t_cfg[seed_key]),
            start_q_nom=start_q_nom,
            min_height_m=float(t_cfg["min_tool_height_m"]),
            min_dist_from_start_m=float(t_cfg["min_dist_from_start_m"]),
        )
        np.savez(
            out_path,
            targets=targets,
            q_poses=q_poses,
            seed=int(t_cfg[seed_key]),
            min_tool_height_m=float(t_cfg["min_tool_height_m"]),
            min_dist_from_start_m=float(t_cfg["min_dist_from_start_m"]),
        )
        print(
            f"[Targets] {split_name}: saved {len(targets)} targets to {out_path} "
            f"(seed={t_cfg[seed_key]}, attempts={attempts}, z_min={targets[:,2].min():.3f} m)"
        )


if __name__ == "__main__":
    main()
