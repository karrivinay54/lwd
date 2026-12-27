"""Phase 1 extended validation of models/gen3_lite.xml against the official Kinova URDF.

Checks:
1. Loaded MuJoCo mass, center of mass (body_ipos), and full 3x3 inertia tensor
   reconstructed from (body_inertia, body_iquat) vs. raw URDF values.
2. Joint axes, position limits, actuator ctrlrange and forcerange.
3. Independent FK comparison (pure-NumPy URDF chain vs MuJoCo mj_forward) at 20 poses.
4. Separate nominal-model gravity compensation (verified invariant to sim mass changes).
5. Hold tests at 500 random collision-free poses (without & with gravity comp)
   reporting tool_frame position error statistics.
6. Joint sweeps at 20 Hz with 1.0 s hold periods after +1.0, -1.0, and 0.0 rad,
   reporting tracking error, hold error, peak torque, and torque saturation.
7. Friction loss test up to 0.5 Nm (nominal, 0.25 Nm, 0.5 Nm) on 500-pose hold
   and joint sweeps.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from gravity_comp import NominalGravityCompensator
from phase1_build_mjcf import URDF_PATH, parse_urdf, rpy_to_rotmat


MJCF_PATH = Path("models/gen3_lite.xml")
OUT_JSON = Path("results/processed/phase1_validation.json")
OUT_ZERO_PNG = Path("results/plots/phase1_zero_pose.png")
OUT_GRID_PNG = Path("results/plots/phase1_joint_grid.png")
OUT_VIDEO_GIF = Path("results/plots/phase1_joint_sweep.gif")

JOINT_NAMES = [f"joint_{i}" for i in range(1, 7)]
SUBSTEPS_20HZ = 25  # 25 * 0.002s = 0.05s = 20 Hz control


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rot_angle_err(r1: np.ndarray, r2: np.ndarray) -> float:
    d = r1.T @ r2
    tr = float(np.clip((np.trace(d) - 1.0) * 0.5, -1.0, 1.0))
    return math.acos(tr)


def urdf_fk_all_links(
    links: dict[str, Any], joints: dict[str, Any], q_dict: dict[str, float]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    children_by_parent: dict[str, list[dict[str, Any]]] = {}
    for j in joints.values():
        children_by_parent.setdefault(j["parent"], []).append(j)

    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {"world": (np.zeros(3), np.eye(3))}

    def traverse(parent_name: str) -> None:
        p_pos, p_rot = poses[parent_name]
        for j in children_by_parent.get(parent_name, []):
            pos = p_pos + p_rot @ j["xyz"]
            rot = p_rot @ rpy_to_rotmat(*j["rpy"])
            if j["name"] in q_dict:
                angle = q_dict[j["name"]]
                ax = j["axis"] / np.linalg.norm(j["axis"])
                k = np.array([
                    [0.0, -ax[2], ax[1]],
                    [ax[2], 0.0, -ax[0]],
                    [-ax[1], ax[0], 0.0],
                ])
                rot = rot @ (np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k))
            poses[j["child"]] = (pos, rot)
            traverse(j["child"])

    traverse("world")
    return poses


def check_inertials_and_com(model: mujoco.MjModel, links: dict[str, Any]) -> dict[str, Any]:
    """Compare MuJoCo's loaded mass, body_ipos (CoM), and reconstructed 3x3 inertia vs URDF."""
    rows = []
    max_mass_err = 0.0
    max_com_err = 0.0
    max_inertia_frob_err = 0.0
    max_inertia_abs_err = 0.0
    max_principal_err = 0.0

    for lname, linfo in links.items():
        if linfo["inertial"] is None:
            continue
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, lname)
        in_d = linfo["inertial"]

        # Mass
        urdf_m = float(in_d["mass"])
        mj_m = float(model.body_mass[bid])
        mass_err = abs(mj_m - urdf_m)

        # Center of mass (body frame)
        urdf_com = np.array(in_d["xyz"], dtype=np.float64)
        mj_com = model.body_ipos[bid].copy()
        com_err = float(np.linalg.norm(mj_com - urdf_com))

        # URDF inertia tensor rotated into body frame (matches rpy=0 for Gen3 Lite)
        r_in = rpy_to_rotmat(*in_d["rpy"])
        i_urdf_local = np.array([
            [in_d["ixx"], in_d["ixy"], in_d["ixz"]],
            [in_d["ixy"], in_d["iyy"], in_d["iyz"]],
            [in_d["ixz"], in_d["iyz"], in_d["izz"]],
        ])
        i_urdf = r_in @ i_urdf_local @ r_in.T
        eig_urdf = np.sort(np.linalg.eigvalsh(i_urdf))

        # Reconstruct MuJoCo's loaded 3x3 inertia matrix in body frame from (body_inertia, body_iquat)
        r_mj_in = quat_wxyz_to_rotmat(model.body_iquat[bid])
        i_mj_diag = np.diag(model.body_inertia[bid])
        i_mj = r_mj_in @ i_mj_diag @ r_mj_in.T
        eig_mj = np.sort(model.body_inertia[bid].copy())

        diff = i_mj - i_urdf
        frob_err = float(np.linalg.norm(diff, ord="fro"))
        abs_err = float(np.max(np.abs(diff)))
        prin_err = float(np.max(np.abs(eig_mj - eig_urdf)))

        pos_def = bool(np.all(eig_urdf > 0) and np.all(eig_mj > 0))
        tri_ok = bool(
            (eig_mj[0] + eig_mj[1] >= eig_mj[2] - 1e-12)
            and (eig_mj[0] + eig_mj[2] >= eig_mj[1] - 1e-12)
            and (eig_mj[1] + eig_mj[2] >= eig_mj[0] - 1e-12)
        )

        max_mass_err = max(max_mass_err, mass_err)
        max_com_err = max(max_com_err, com_err)
        max_inertia_frob_err = max(max_inertia_frob_err, frob_err)
        max_inertia_abs_err = max(max_inertia_abs_err, abs_err)
        max_principal_err = max(max_principal_err, prin_err)

        rows.append({
            "link": lname,
            "urdf_mass_kg": urdf_m,
            "mjcf_mass_kg": mj_m,
            "mass_err_kg": mass_err,
            "urdf_com_m": [float(x) for x in urdf_com],
            "mjcf_com_m": [float(x) for x in mj_com],
            "com_err_m": com_err,
            "urdf_principal_inertia": [float(x) for x in eig_urdf],
            "mjcf_principal_inertia": [float(x) for x in eig_mj],
            "principal_inertia_max_err": prin_err,
            "inertia_matrix_frobenius_err": frob_err,
            "inertia_matrix_max_abs_err": abs_err,
            "positive_definite": pos_def,
            "triangle_inequality_ok": tri_ok,
        })

    return {
        "n_links_checked": len(rows),
        "max_mass_err_kg": max_mass_err,
        "max_com_err_m": max_com_err,
        "max_inertia_matrix_frobenius_err": max_inertia_frob_err,
        "max_inertia_matrix_max_abs_err": max_inertia_abs_err,
        "max_principal_inertia_err": max_principal_err,
        "per_link": rows,
    }


def check_joints_and_actuators(
    model: mujoco.MjModel, joints: dict[str, Any], ros2_limits: dict[str, tuple[float, float]]
) -> list[dict[str, Any]]:
    rows = []
    for jname in JOINT_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_pos")
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_grav")
        urdf_lim = joints[jname]["limit"]
        rows.append({
            "joint": jname,
            "mjcf_axis": [float(x) for x in model.jnt_axis[jid]],
            "urdf_axis": [float(x) for x in joints[jname]["axis"]],
            "mjcf_jnt_range": [float(x) for x in model.jnt_range[jid]],
            "urdf_jnt_range": [urdf_lim["lower"], urdf_lim["upper"]],
            "ros2_control_range": list(ros2_limits.get(jname, [urdf_lim["lower"], urdf_lim["upper"]])),
            "pos_actuator_ctrlrange": [float(x) for x in model.actuator_ctrlrange[aid]],
            "grav_motor_ctrlrange": [float(x) for x in model.actuator_ctrlrange[gid]],
            "joint_actuatorfrclimited": bool(model.jnt_actfrclimited[jid]),
            "joint_actuatorfrcrange": [float(x) for x in model.jnt_actfrcrange[jid]],
            "urdf_effort": urdf_lim["effort"],
            "kp": float(model.actuator_gainprm[aid, 0]),
            "damping": float(model.dof_damping[model.jnt_dofadr[jid]]),
            "frictionloss": float(model.dof_frictionloss[model.jnt_dofadr[jid]]),
        })
    return rows


def check_fk(
    model: mujoco.MjModel, data: mujoco.MjData, links: dict[str, Any], joints: dict[str, Any]
) -> dict[str, Any]:
    rng = np.random.default_rng(12345)
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINT_NAMES]
    lows = np.array([model.jnt_range[jid, 0] for jid in jids])
    highs = np.array([model.jnt_range[jid, 1] for jid in jids])

    test_poses: list[tuple[str, np.ndarray]] = [
        ("zero", np.zeros(6)),
        ("home_like", np.array([0.0, 0.35, -0.9, 0.0, 0.55, 0.0])),
        ("all_plus_0.5", np.full(6, 0.5)),
        ("all_minus_0.5", np.full(6, -0.5)),
        ("near_pos_limit", highs * 0.9),
        ("near_neg_limit", lows * 0.9),
        ("j1_j2_bend", np.array([1.2, 1.0, -1.2, 0.4, 0.8, -0.5])),
        ("elbow_fold", np.array([-0.8, -1.1, 1.5, -0.6, -1.0, 1.2])),
        ("wrist_twist", np.array([0.3, 0.2, -0.4, 2.0, -1.8, 2.1])),
        ("wide_reach", np.array([2.2, 0.8, 0.4, -1.5, 0.7, -2.0])),
    ]
    for k in range(10):
        test_poses.append((f"rand_{k+1:02d}", rng.uniform(lows * 0.95, highs * 0.95)))

    ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "end_effector_link")
    tf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool_frame")

    per_pose = []
    for label, q in test_poses:
        for i, jid in enumerate(jids):
            data.qpos[model.jnt_qposadr[jid]] = q[i]
        mujoco.mj_forward(model, data)

        urdf_poses = urdf_fk_all_links(links, joints, {JOINT_NAMES[i]: float(q[i]) for i in range(6)})
        ee_pos_u, ee_rot_u = urdf_poses["end_effector_link"]
        tf_pos_u, tf_rot_u = urdf_poses["tool_frame"]

        per_pose.append({
            "pose": label,
            "q_rad": [round(float(v), 4) for v in q],
            "ee_pos_err_m": float(np.linalg.norm(data.xpos[ee_bid] - ee_pos_u)),
            "ee_rot_err_rad": rot_angle_err(data.xmat[ee_bid].reshape(3, 3), ee_rot_u),
            "tool_pos_err_m": float(np.linalg.norm(data.xpos[tf_bid] - tf_pos_u)),
            "tool_rot_err_rad": rot_angle_err(data.xmat[tf_bid].reshape(3, 3), tf_rot_u),
            "n_contacts": int(data.ncon),
        })

    return {
        "n_poses": len(per_pose),
        "ee_max_pos_err_m": max(r["ee_pos_err_m"] for r in per_pose),
        "ee_mean_pos_err_m": float(np.mean([r["ee_pos_err_m"] for r in per_pose])),
        "ee_max_rot_err_rad": max(r["ee_rot_err_rad"] for r in per_pose),
        "tool_max_pos_err_m": max(r["tool_pos_err_m"] for r in per_pose),
        "tool_mean_pos_err_m": float(np.mean([r["tool_pos_err_m"] for r in per_pose])),
        "tool_max_rot_err_rad": max(r["tool_rot_err_rad"] for r in per_pose),
        "per_pose": per_pose,
    }


def sample_collision_free_poses(
    model: mujoco.MjModel, n_poses: int = 500, seed: int = 2026
) -> tuple[np.ndarray, int]:
    """Sample n_poses random joint configurations with data.ncon == 0."""
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    lows = model.jnt_range[:6, 0]
    highs = model.jnt_range[:6, 1]

    poses = []
    attempts = 0
    while len(poses) < n_poses:
        attempts += 1
        q = rng.uniform(lows, highs)
        mujoco.mj_resetData(model, data)
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        if data.ncon == 0:
            poses.append(q)
    return np.array(poses), attempts


def check_grav_comp_independence(grav_comp: NominalGravityCompensator) -> dict[str, Any]:
    """Prove that randomizing masses on a separate sim model does NOT alter NominalGravityCompensator."""
    q_test = np.array([0.2, 0.7, -0.8, 0.3, 0.5, -0.4])
    tau_before = grav_comp.compute(q_test)
    sim_model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    nom_mass = float(np.sum(sim_model.body_mass))
    sim_model.body_mass[:] *= 1.20  # +20% mass perturbation on sim model only
    sim_model.body_inertia[:] *= 1.20
    tau_after = grav_comp.compute(q_test)
    diff = float(np.max(np.abs(tau_after - tau_before)))
    return {
        "q_test_rad": q_test.tolist(),
        "nominal_total_mass_kg": nom_mass,
        "perturbed_sim_total_mass_kg": float(np.sum(sim_model.body_mass)),
        "tau_grav_before_nm": [round(float(x), 6) for x in tau_before],
        "tau_grav_after_nm": [round(float(x), 6) for x in tau_after],
        "max_diff_nm": diff,
        "unchanged": diff == 0.0,
    }


def check_total_torque_clamp(model: mujoco.MjModel, grav_comp: NominalGravityCompensator) -> dict[str, Any]:
    """Verify MuJoCo clamps qfrc_actuator = PD + grav_comp to jnt_actfrcrange."""
    data = mujoco.MjData(model)
    effort_limits = model.jnt_actfrcrange[:6, 1].copy()
    # Command opposite extreme limits while sitting at 0 so PD torques are huge (>150 Nm).
    data.qpos[:6] = 0.0
    data.ctrl[:6] = model.jnt_range[:6, 1]
    data.ctrl[6:12] = np.full(6, 50.0)  # will be clipped by motor ctrlrange too
    mujoco.mj_forward(model, data)
    raw_pd = data.actuator_force[:6].copy()
    raw_grav = data.actuator_force[6:12].copy()
    clamped_total = data.qfrc_actuator[:6].copy()
    exceeds = bool(np.any(np.abs(clamped_total) > effort_limits + 1e-12))
    return {
        "raw_pd_Nm": [round(float(x), 3) for x in raw_pd],
        "raw_grav_motor_Nm": [round(float(x), 3) for x in raw_grav],
        "clamped_qfrc_actuator_Nm": [round(float(x), 3) for x in clamped_total],
        "effort_limits_Nm": [float(x) for x in effort_limits],
        "any_exceeds_limit": exceeds,
        "clamp_verified": not exceeds,
    }


def run_hold_tests(
    model: mujoco.MjModel,
    poses: np.ndarray,
    grav_comp: NominalGravityCompensator | None,
    hold_seconds: float = 0.5,
) -> dict[str, Any]:
    """Hold each pose for hold_seconds and measure tool_frame error and qfrc_actuator saturation."""
    data = mujoco.MjData(model)
    tf_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool_frame_site")
    effort_limits = model.jnt_actfrcrange[:6, 1].copy()
    n_steps = int(round(hold_seconds / model.opt.timestep))

    tool_errs = []
    joint_errs = []
    peak_torques = []
    n_sat_steps = 0
    total_steps = 0
    n_contact_poses = 0
    any_nan = False

    for q_target in poses:
        mujoco.mj_resetData(model, data)
        data.qpos[:6] = q_target
        data.ctrl[:6] = q_target
        data.ctrl[6:12] = 0.0
        mujoco.mj_forward(model, data)
        target_tool = data.site_xpos[tf_sid].copy()

        pose_contact = False
        pose_peak_tau = 0.0
        for _ in range(n_steps):
            if grav_comp is not None:
                data.ctrl[6:12] = grav_comp.compute(data.qpos[:6])
            else:
                data.ctrl[6:12] = 0.0
            mujoco.mj_step(model, data)
            total_steps += 1
            if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                any_nan = True
                break
            qa = np.abs(data.qfrc_actuator[:6])
            pose_peak_tau = max(pose_peak_tau, float(np.max(qa)))
            if np.any(qa >= effort_limits - 1e-6):
                n_sat_steps += 1
            if data.ncon > 0:
                pose_contact = True

        if pose_contact:
            n_contact_poses += 1
        tool_errs.append(float(np.linalg.norm(data.site_xpos[tf_sid] - target_tool)))
        joint_errs.append(float(np.max(np.abs(data.qpos[:6] - q_target))))
        peak_torques.append(pose_peak_tau)

    te = np.array(tool_errs)
    je = np.array(joint_errs)
    return {
        "n_poses": int(len(poses)),
        "hold_seconds": hold_seconds,
        "gravity_comp": grav_comp is not None,
        "has_nan_or_inf": any_nan,
        "tool_pos_err_mean_mm": float(np.mean(te) * 1000.0),
        "tool_pos_err_median_mm": float(np.median(te) * 1000.0),
        "tool_pos_err_p95_mm": float(np.percentile(te, 95) * 1000.0),
        "tool_pos_err_p99_mm": float(np.percentile(te, 99) * 1000.0),
        "tool_pos_err_max_mm": float(np.max(te) * 1000.0),
        "max_joint_err_mean_rad": float(np.mean(je)),
        "max_joint_err_max_rad": float(np.max(je)),
        "peak_qfrc_actuator_nm": float(np.max(peak_torques)),
        "saturated_step_count": int(n_sat_steps),
        "total_sim_steps": int(total_steps),
        "saturated_step_pct": float(100.0 * n_sat_steps / max(1, total_steps)),
        "poses_with_contact_during_hold": int(n_contact_poses),
    }


def run_joint_sweeps_with_holds(
    model: mujoco.MjModel,
    grav_comp: NominalGravityCompensator,
    render: bool = False,
) -> list[dict[str, Any]]:
    """Sweep each joint 0 -> +1.0 (hold 1s) -> -1.0 (hold 1s) -> 0 (hold 1s) at 20 Hz."""
    data = mujoco.MjData(model)
    effort_limits = model.jnt_actfrcrange[:6, 1].copy()
    target_angle = 1.0

    # 20 ctrl steps = 1.0 s hold period at 20 Hz
    traj = np.concatenate([
        np.linspace(0.0, target_angle, 20),
        np.full(20, target_angle),           # hold +1.0 rad for 1.0 s
        np.linspace(target_angle, -target_angle, 40),
        np.full(20, -target_angle),          # hold -1.0 rad for 1.0 s
        np.linspace(-target_angle, 0.0, 20),
        np.full(20, 0.0),                    # hold 0.0 rad for 1.0 s
    ])
    idx_hold_pos = 39
    idx_hold_neg = 99
    idx_hold_zero = 139

    renderer = None
    scene_opt = None
    cam = None
    frames: list[np.ndarray] = []
    grid_tiles: list[Image.Image] = []
    if render:
        renderer = mujoco.Renderer(model, height=480, width=640)
        scene_opt = mujoco.MjvOption()
        scene_opt.geomgroup[2] = 0
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.0, 0.0, 0.50]
        cam.distance = 1.85
        cam.elevation = -18.0
        cam.azimuth = 135.0
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam, scene_option=scene_opt)
        OUT_ZERO_PNG.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(renderer.render()).save(OUT_ZERO_PNG)

    stats = []
    for j_idx, jname in enumerate(JOINT_NAMES):
        mujoco.mj_resetData(model, data)
        data.ctrl[:] = 0.0
        mujoco.mj_forward(model, data)

        max_track_err = 0.0
        peak_act_tau = 0.0
        peak_grav_tau = 0.0
        peak_joint_act_tau = 0.0
        sat_steps_any = 0
        sat_steps_this = 0
        total_substeps = 0
        max_contacts = 0
        hold_pos_err = 0.0
        hold_neg_err = 0.0
        hold_zero_err = 0.0

        for step_k, cmd in enumerate(traj):
            ctrl = np.zeros(6)
            ctrl[j_idx] = cmd
            data.ctrl[:6] = ctrl
            for _ in range(SUBSTEPS_20HZ):
                tau_g = grav_comp.compute(data.qpos[:6])
                data.ctrl[6:12] = tau_g
                mujoco.mj_step(model, data)
                total_substeps += 1
                qa = np.abs(data.qfrc_actuator[:6])
                peak_act_tau = max(peak_act_tau, float(np.max(qa)))
                peak_joint_act_tau = max(peak_joint_act_tau, float(qa[j_idx]))
                peak_grav_tau = max(peak_grav_tau, float(np.max(np.abs(tau_g))))
                if np.any(qa >= effort_limits - 1e-6):
                    sat_steps_any += 1
                if qa[j_idx] >= effort_limits[j_idx] - 1e-6:
                    sat_steps_this += 1
                max_contacts = max(max_contacts, int(data.ncon))

            err = abs(float(data.qpos[j_idx]) - float(cmd))
            max_track_err = max(max_track_err, err)
            if step_k == idx_hold_pos:
                hold_pos_err = err
            elif step_k == idx_hold_neg:
                hold_neg_err = err
            elif step_k == idx_hold_zero:
                hold_zero_err = err

            if render and step_k % 3 == 0:
                renderer.update_scene(data, camera=cam, scene_option=scene_opt)
                im = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(im)
                draw.rectangle([8, 8, 390, 42], fill=(0, 0, 0))
                draw.text((16, 16), f"{jname}: cmd={cmd:+.2f} rad, pos={data.qpos[j_idx]:+.2f} rad", fill=(255, 255, 255))
                frames.append(np.array(im))
            if render and step_k == idx_hold_pos:
                renderer.update_scene(data, camera=cam, scene_option=scene_opt)
                tile = Image.fromarray(renderer.render()).resize((420, 315))
                draw = ImageDraw.Draw(tile)
                draw.rectangle([6, 6, 320, 34], fill=(0, 0, 0))
                draw.text((12, 12), f"{jname} hold @ {data.qpos[j_idx]:+.3f} rad (cmd +1.00)", fill=(255, 255, 255))
                grid_tiles.append(tile)

        stats.append({
            "joint": jname,
            "cmd_range_rad": [-target_angle, target_angle],
            "hold_duration_s": 1.0,
            "max_tracking_err_rad": max_track_err,
            "hold_pos_1rad_err_rad": hold_pos_err,
            "hold_neg_1rad_err_rad": hold_neg_err,
            "hold_final_0rad_err_rad": hold_zero_err,
            "peak_joint_qfrc_actuator_nm": peak_joint_act_tau,
            "peak_any_qfrc_actuator_nm": peak_act_tau,
            "peak_gravity_comp_torque_nm": peak_grav_tau,
            "effort_limit_nm": float(effort_limits[j_idx]),
            "joint_saturated_steps": int(sat_steps_this),
            "any_joint_saturated_steps": int(sat_steps_any),
            "total_substeps": int(total_substeps),
            "joint_saturated_pct": float(100.0 * sat_steps_this / total_substeps),
            "any_joint_saturated_pct": float(100.0 * sat_steps_any / total_substeps),
            "max_contacts": int(max_contacts),
        })

    if render and renderer is not None:
        grid = Image.new("RGB", (420 * 3, 315 * 2), (255, 255, 255))
        for i, tile in enumerate(grid_tiles):
            r, c = divmod(i, 3)
            grid.paste(tile, (c * 420, r * 315))
        grid.save(OUT_GRID_PNG)
        gif_imgs = [Image.fromarray(f) for f in frames]
        gif_imgs[0].save(OUT_VIDEO_GIF, save_all=True, append_images=gif_imgs[1:], duration=120, loop=0)
        renderer.close()

    return stats


def main() -> None:
    links, joints, ros2_limits = parse_urdf(URDF_PATH)
    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    data = mujoco.MjData(model)
    grav_comp = NominalGravityCompensator(MJCF_PATH, n_arm_joints=6)

    print(f"[Phase 1] Loaded {MJCF_PATH}: nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}, ngeom={model.ngeom}")

    inertial_com = check_inertials_and_com(model, links)
    joint_check = check_joints_and_actuators(model, joints, ros2_limits)
    fk_check = check_fk(model, data, links, joints)
    grav_indep = check_grav_comp_independence(grav_comp)
    clamp_check = check_total_torque_clamp(model, grav_comp)

    # Sample 500 collision-free poses once and reuse for fair comparisons.
    poses_500, attempts = sample_collision_free_poses(model, n_poses=500, seed=2026)
    print(f"[Phase 1] Sampled 500 collision-free poses in {attempts} attempts")

    # Zero-pose contact check
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    zero_contacts = int(data.ncon)

    # 500-pose hold test: WITHOUT GC, WITH nominal GC, and WITH +35% mass/inertia + nominal GC
    hold_no_gc = run_hold_tests(model, poses_500, grav_comp=None, hold_seconds=0.5)
    hold_with_gc = run_hold_tests(model, poses_500, grav_comp=grav_comp, hold_seconds=0.5)

    m35_model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    m35_model.body_mass[:] *= 1.35
    m35_model.body_inertia[:] *= 1.35
    hold_mass_plus35_nom_gc = run_hold_tests(m35_model, poses_500, grav_comp=grav_comp, hold_seconds=0.5)

    # Joint sweeps with 1.0 s hold periods (nominal frictionloss + gravity comp) + render visuals
    sweeps_nom = run_joint_sweeps_with_holds(model, grav_comp=grav_comp, render=True)

    # Friction tests up to 0.5 Nm (with nominal gravity compensation)
    friction_tests = []
    for f_label, f_vals in [
        ("nominal", model.dof_frictionloss[:6].copy()),
        ("uniform_0.25Nm", np.full(6, 0.25)),
        ("uniform_0.50Nm", np.full(6, 0.50)),
    ]:
        f_model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
        f_model.dof_frictionloss[:6] = f_vals
        f_hold = run_hold_tests(f_model, poses_500, grav_comp=grav_comp, hold_seconds=0.5)
        f_sweep = run_joint_sweeps_with_holds(f_model, grav_comp=grav_comp, render=False)
        friction_tests.append({
            "label": f_label,
            "frictionloss_nm": [float(x) for x in f_vals],
            "hold_500_poses": f_hold,
            "sweeps_max_hold_err_rad": max(
                max(s["hold_pos_1rad_err_rad"], s["hold_neg_1rad_err_rad"], s["hold_final_0rad_err_rad"])
                for s in f_sweep
            ),
            "sweeps_total_sat_steps": int(sum(s["any_joint_saturated_steps"] for s in f_sweep)),
            "sweeps": f_sweep,
        })

    report = {
        "mjcf_path": str(MJCF_PATH),
        "source_urdf": str(URDF_PATH),
        "model_counts": {
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "nbody": int(model.nbody),
            "ngeom": int(model.ngeom),
            "nsite": int(model.nsite),
            "timestep_s": float(model.opt.timestep),
        },
        "zero_pose_contacts": zero_contacts,
        "inertial_and_com_comparison": inertial_com,
        "joint_and_actuator_check": joint_check,
        "fk_comparison": fk_check,
        "gravity_comp_independence": grav_indep,
        "total_torque_clamp_check": clamp_check,
        "hold_500_poses_sampling_attempts": attempts,
        "hold_500_without_grav_comp": hold_no_gc,
        "hold_500_with_nominal_grav_comp": hold_with_gc,
        "hold_500_mass_plus35_with_nominal_grav_comp": hold_mass_plus35_nom_gc,
        "joint_sweeps_nominal_with_holds": sweeps_nom,
        "friction_tests": friction_tests,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[Phase 1] Loaded inertia/CoM max errs: mass={inertial_com['max_mass_err_kg']:.2e} kg, com={inertial_com['max_com_err_m']:.2e} m, I_frob={inertial_com['max_inertia_matrix_frobenius_err']:.2e}")
    print(f"[Phase 1] FK (20 poses): ee={fk_check['ee_max_pos_err_m']:.2e} m, tool={fk_check['tool_max_pos_err_m']:.2e} m")
    print(f"[Phase 1] Grav comp unchanged under +20% sim mass: {grav_indep['unchanged']} (max_diff={grav_indep['max_diff_nm']:.2e} Nm)")
    print(f"[Phase 1] Total torque clamp verified: {clamp_check['clamp_verified']} (clamped={clamp_check['clamped_qfrc_actuator_Nm']})")
    print(f"[Phase 1] 500-pose hold NO  GC: mean={hold_no_gc['tool_pos_err_mean_mm']:.3f} mm, p95={hold_no_gc['tool_pos_err_p95_mm']:.3f} mm, max={hold_no_gc['tool_pos_err_max_mm']:.3f} mm, peak={hold_no_gc['peak_qfrc_actuator_nm']:.2f} Nm, sat={hold_no_gc['saturated_step_pct']:.2f}%")
    print(f"[Phase 1] 500-pose hold NOM GC: mean={hold_with_gc['tool_pos_err_mean_mm']:.3f} mm, p95={hold_with_gc['tool_pos_err_p95_mm']:.3f} mm, max={hold_with_gc['tool_pos_err_max_mm']:.3f} mm, peak={hold_with_gc['peak_qfrc_actuator_nm']:.2f} Nm, sat={hold_with_gc['saturated_step_pct']:.2f}%")
    print(f"[Phase 1] 500-pose hold +35% MASS (NOM GC): mean={hold_mass_plus35_nom_gc['tool_pos_err_mean_mm']:.3f} mm, p95={hold_mass_plus35_nom_gc['tool_pos_err_p95_mm']:.3f} mm, max={hold_mass_plus35_nom_gc['tool_pos_err_max_mm']:.3f} mm, peak={hold_mass_plus35_nom_gc['peak_qfrc_actuator_nm']:.2f} Nm, sat={hold_mass_plus35_nom_gc['saturated_step_pct']:.2f}%")
    print("[Phase 1] Joint sweeps (nominal + GC, 1.0 s holds, qfrc_actuator):")
    for s in sweeps_nom:
        print(
            f"  - {s['joint']}: max_trk={s['max_tracking_err_rad']:.4f}, "
            f"hold(+1/-1/0)={s['hold_pos_1rad_err_rad']:.4f}/{s['hold_neg_1rad_err_rad']:.4f}/{s['hold_final_0rad_err_rad']:.4f} rad, "
            f"peak_qfrc={s['peak_joint_qfrc_actuator_nm']:.2f}/{s['effort_limit_nm']:.0f} Nm, "
            f"sat={s['any_joint_saturated_steps']}/{s['total_substeps']} ({s['any_joint_saturated_pct']:.2f}%)"
        )
    print("[Phase 1] Friction tests (500-pose hold + sweeps, with NOM GC):")
    for ft in friction_tests:
        h = ft["hold_500_poses"]
        print(
            f"  - {ft['label']}: hold mean={h['tool_pos_err_mean_mm']:.3f} mm, p95={h['tool_pos_err_p95_mm']:.3f} mm, "
            f"max={h['tool_pos_err_max_mm']:.3f} mm, sweep_max_hold_err={ft['sweeps_max_hold_err_rad']:.4f} rad, "
            f"sweep_sat_steps={ft['sweeps_total_sat_steps']}"
        )
    print(f"[Phase 1] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
