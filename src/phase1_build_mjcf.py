"""Phase 1: Convert official Kinova ros2_kortex gen3_lite.urdf to MuJoCo MJCF.

Preserves exact URDF kinematics (using quaternions from URDF fixed-axis XYZ rpy),
masses, CoM positions, full 3x3 inertia tensors, joint axes, and effort/position limits.
Adds approximated MuJoCo position-actuator gains, joint damping, frictionloss, floor plane,
and explicit adjacent-link contact exclusions.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
import numpy as np


URDF_PATH = Path("third_party/ros2_kortex/kortex_description/robots/gen3_lite.urdf")
MESH_DIR = Path("models/meshes")
OUT_MJCF = Path("models/gen3_lite.xml")
OUT_META = Path("models/gen3_lite_conversion_meta.json")

# Approximated actuator & joint dynamics parameters (NOT specified in Kinova URDF).
# Documented transparently in docs/phase1_report.md.
APPROX_JOINT_PARAMS = {
    "joint_1": {"kp": 120.0, "kv": 12.0, "damping": 0.5, "frictionloss": 0.2, "armature": 0.02},
    "joint_2": {"kp": 160.0, "kv": 16.0, "damping": 0.8, "frictionloss": 0.3, "armature": 0.03},
    "joint_3": {"kp": 120.0, "kv": 12.0, "damping": 0.5, "frictionloss": 0.2, "armature": 0.02},
    "joint_4": {"kp": 80.0,  "kv": 8.0,  "damping": 0.3, "frictionloss": 0.15, "armature": 0.01},
    "joint_5": {"kp": 80.0,  "kv": 8.0,  "damping": 0.3, "frictionloss": 0.15, "armature": 0.01},
    "joint_6": {"kp": 60.0,  "kv": 6.0,  "damping": 0.2, "frictionloss": 0.1,  "armature": 0.008},
}


def rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis XYZ (equivalently intrinsic ZYX): R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def rotmat_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def parse_vec(text: str | None, default: tuple[float, ...]) -> np.ndarray:
    if text is None:
        return np.array(default, dtype=np.float64)
    return np.array([float(x) for x in text.strip().split()], dtype=np.float64)


def fmt_vec(arr: np.ndarray | list[float] | tuple[float, ...], prec: int = 8) -> str:
    return " ".join(f"{float(x):.{prec}g}" for x in arr)


def parse_urdf(urdf_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, tuple[float, float]]]:
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    # Parse ros2_control position limits for cross-checking.
    ros2_limits: dict[str, tuple[float, float]] = {}
    for rc_joint in root.findall("./ros2_control/joint"):
        jname = rc_joint.attrib["name"]
        for ci in rc_joint.findall("command_interface"):
            if ci.attrib.get("name") == "position":
                params = {p.attrib["name"]: float(p.text) for p in ci.findall("param") if p.text}
                if "min" in params and "max" in params:
                    ros2_limits[jname] = (params["min"], params["max"])

    links: dict[str, dict[str, Any]] = {}
    for link_el in root.findall("link"):
        name = link_el.attrib["name"]
        info: dict[str, Any] = {"name": name, "inertial": None, "visual_mesh": None, "visual_rgba": "0.803 0.824 0.820 1", "collision_mesh": None}

        inert = link_el.find("inertial")
        if inert is not None:
            orig = inert.find("origin")
            xyz = parse_vec(orig.attrib.get("xyz") if orig is not None else None, (0, 0, 0))
            rpy = parse_vec(orig.attrib.get("rpy") if orig is not None else None, (0, 0, 0))
            mass = float(inert.find("mass").attrib["value"])
            iner = inert.find("inertia").attrib
            info["inertial"] = {
                "xyz": xyz,
                "rpy": rpy,
                "mass": mass,
                "ixx": float(iner["ixx"]),
                "ixy": float(iner["ixy"]),
                "ixz": float(iner["ixz"]),
                "iyy": float(iner["iyy"]),
                "iyz": float(iner["iyz"]),
                "izz": float(iner["izz"]),
            }

        vis = link_el.find("visual")
        if vis is not None:
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is not None:
                info["visual_mesh"] = Path(mesh_el.attrib["filename"]).name
            col_el = vis.find("material/color")
            if col_el is not None and "rgba" in col_el.attrib:
                info["visual_rgba"] = col_el.attrib["rgba"]

        col = link_el.find("collision")
        if col is not None:
            mesh_el = col.find("geometry/mesh")
            if mesh_el is not None:
                info["collision_mesh"] = Path(mesh_el.attrib["filename"]).name

        links[name] = info

    joints: dict[str, dict[str, Any]] = {}
    for j_el in root.findall("joint"):
        name = j_el.attrib["name"]
        jtype = j_el.attrib["type"]
        parent = j_el.find("parent").attrib["link"]
        child = j_el.find("child").attrib["link"]
        orig = j_el.find("origin")
        xyz = parse_vec(orig.attrib.get("xyz") if orig is not None else None, (0, 0, 0))
        rpy = parse_vec(orig.attrib.get("rpy") if orig is not None else None, (0, 0, 0))
        axis_el = j_el.find("axis")
        axis = parse_vec(axis_el.attrib.get("xyz") if axis_el is not None else None, (0, 0, 1))
        lim_el = j_el.find("limit")
        limit = None
        if lim_el is not None:
            limit = {
                "lower": float(lim_el.attrib.get("lower", 0.0)),
                "upper": float(lim_el.attrib.get("upper", 0.0)),
                "effort": float(lim_el.attrib.get("effort", 0.0)),
                "velocity": float(lim_el.attrib.get("velocity", 0.0)),
            }
        joints[name] = {
            "name": name,
            "type": jtype,
            "parent": parent,
            "child": child,
            "xyz": xyz,
            "rpy": rpy,
            "axis": axis,
            "limit": limit,
        }

    return links, joints, ros2_limits


def build_mjcf(urdf_path: Path, out_mjcf: Path, out_meta: Path) -> None:
    links, joints, ros2_limits = parse_urdf(urdf_path)

    # Active arm chain (joints 1..6). Gripper fingers are fixed at their zero pose
    # (reaching-only project) so their Kinova mass/inertia is preserved without extra DOFs.
    children_by_parent: dict[str, list[dict[str, Any]]] = {}
    for j in joints.values():
        children_by_parent.setdefault(j["parent"], []).append(j)

    mj = ET.Element("mujoco", model="kinova_gen3_lite")
    ET.SubElement(
        mj,
        "compiler",
        angle="radian",
        meshdir="meshes",
        autolimits="true",
        balanceinertia="false",
    )
    ET.SubElement(
        mj,
        "option",
        timestep="0.002",
        gravity="0 0 -9.81",
        integrator="implicitfast",
    )
    ET.SubElement(mj, "size", njmax="500", nconmax="200")

    visual = ET.SubElement(mj, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.6 0.6 0.6", ambient="0.35 0.35 0.35", specular="0.1 0.1 0.1")
    ET.SubElement(visual, "rgba", haze="0.15 0.25 0.35 1")
    ET.SubElement(visual, "global", azimuth="135", elevation="-20", offwidth="960", offheight="720")

    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "geom", condim="3", friction="1 0.005 0.0001")
    vis_def = ET.SubElement(default, "default", **{"class": "visual"})
    ET.SubElement(vis_def, "geom", type="mesh", contype="0", conaffinity="0", group="1")
    col_def = ET.SubElement(default, "default", **{"class": "collision"})
    ET.SubElement(col_def, "geom", type="mesh", contype="1", conaffinity="1", group="2", rgba="0.8 0.3 0.3 0.35")

    asset = ET.SubElement(mj, "asset")
    ET.SubElement(
        asset, "texture", name="grid_tex", type="2d", builtin="checker",
        rgb1="0.88 0.90 0.92", rgb2="0.78 0.81 0.84", width="512", height="512",
    )
    ET.SubElement(
        asset, "material", name="floor_mat", texture="grid_tex", texrepeat="8 8", reflectance="0.1",
    )
    ET.SubElement(asset, "material", name="kortex_gray", rgba="0.803 0.824 0.820 1", specular="0.25", shininess="0.3")
    ET.SubElement(asset, "material", name="kortex_blue", rgba="0.0 0.055 0.525 1", specular="0.3", shininess="0.35")

    used_meshes = sorted({l["visual_mesh"] for l in links.values() if l["visual_mesh"]})
    for m in used_meshes:
        m_path = MESH_DIR / m
        if not m_path.exists():
            raise FileNotFoundError(f"Missing mesh file: {m_path}")
        ET.SubElement(asset, "mesh", name=Path(m).stem, file=m)

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", pos="1.5 -1.5 2.5", dir="-0.5 0.5 -1.0", diffuse="0.8 0.8 0.8", castshadow="true")
    ET.SubElement(worldbody, "geom", name="floor", type="plane", size="2 2 0.05", material="floor_mat", contype="1", conaffinity="1")

    used_limits: dict[str, dict[str, Any]] = {}
    body_parent_map: dict[str, str] = {}

    def add_link(parent_el: ET.Element, link_name: str, joint_info: dict[str, Any] | None) -> None:
        link = links[link_name]
        attrib: dict[str, str] = {"name": link_name}
        if joint_info is not None:
            q = rotmat_to_quat_wxyz(rpy_to_rotmat(*joint_info["rpy"]))
            attrib["pos"] = fmt_vec(joint_info["xyz"])
            attrib["quat"] = fmt_vec(q)
            body_parent_map[link_name] = joint_info["parent"]
        body_el = ET.SubElement(parent_el, "body", **attrib)

        # Inertial from URDF (fullinertia ordering in MuJoCo: ixx iyy izz ixy ixz iyz).
        # MuJoCo forbids specifying both quat and fullinertia, so rotate I into body frame.
        inert = link["inertial"]
        if inert is not None:
            r_in = rpy_to_rotmat(*inert["rpy"])
            i_local = np.array([
                [inert["ixx"], inert["ixy"], inert["ixz"]],
                [inert["ixy"], inert["iyy"], inert["iyz"]],
                [inert["ixz"], inert["iyz"], inert["izz"]],
            ])
            i_body = r_in @ i_local @ r_in.T
            ET.SubElement(
                body_el,
                "inertial",
                pos=fmt_vec(inert["xyz"]),
                mass=f"{inert['mass']:.8g}",
                fullinertia=fmt_vec([
                    i_body[0, 0], i_body[1, 1], i_body[2, 2],
                    i_body[0, 1], i_body[0, 2], i_body[1, 2],
                ]),
            )

        # Revolute joint only for the 6 arm joints.
        if joint_info is not None and joint_info["name"] in APPROX_JOINT_PARAMS:
            jname = joint_info["name"]
            lim = joint_info["limit"]
            lower, upper = lim["lower"], lim["upper"]
            effort = lim["effort"]
            if jname in ros2_limits:
                r_low, r_high = ros2_limits[jname]
                # Use the intersection (tighter safe limits) if URDF <joint> and <ros2_control> disagree.
                lower = max(lower, r_low)
                upper = min(upper, r_high)
            approx = APPROX_JOINT_PARAMS[jname]
            ET.SubElement(
                body_el,
                "joint",
                name=jname,
                type="hinge",
                axis=fmt_vec(joint_info["axis"]),
                limited="true",
                range=f"{lower:.6g} {upper:.6g}",
                actuatorfrclimited="true",
                actuatorfrcrange=f"{-effort:.6g} {effort:.6g}",
                damping=str(approx["damping"]),
                frictionloss=str(approx["frictionloss"]),
                armature=str(approx["armature"]),
            )
            used_limits[jname] = {
                "lower": lower,
                "upper": upper,
                "effort": effort,
                "velocity_urdf": lim["velocity"],
                "urdf_joint_range": [lim["lower"], lim["upper"]],
                "ros2_control_range": list(ros2_limits.get(jname, [lim["lower"], lim["upper"]])),
                "approx": approx,
            }

        # Visual and collision mesh geoms.
        if link["visual_mesh"]:
            mat = "kortex_blue" if "dist_link" in link_name else "kortex_gray"
            ET.SubElement(
                body_el, "geom", name=f"{link_name}_vis",
                **{"class": "visual"}, mesh=Path(link["visual_mesh"]).stem, material=mat,
            )
        if link["collision_mesh"]:
            ET.SubElement(
                body_el, "geom", name=f"{link_name}_col",
                **{"class": "collision"}, mesh=Path(link["collision_mesh"]).stem,
            )

        # Helpful frame sites for FK verification & visualization.
        if link_name == "end_effector_link":
            ET.SubElement(body_el, "site", name="end_effector_link_site", pos="0 0 0", size="0.012", rgba="1 0.5 0 0.9")
        elif link_name == "tool_frame":
            ET.SubElement(body_el, "site", name="tool_frame_site", pos="0 0 0", size="0.016", rgba="0.1 0.9 0.2 0.95")

        for child_j in children_by_parent.get(link_name, []):
            add_link(body_el, child_j["child"], child_j)

    base_j = joints["base_joint"]
    add_link(worldbody, base_j["child"], base_j)

    # Contact exclusions: floor <-> base_link, every parent <-> child, and adjacent gripper fingers.
    contact = ET.SubElement(mj, "contact")
    ET.SubElement(contact, "exclude", body1="world", body2="base_link")
    for child, parent in body_parent_map.items():
        if parent != "world":
            ET.SubElement(contact, "exclude", body1=parent, body2=child)
    # Exclude internal gripper assembly self-contacts since fingers are fixed at zero pose.
    gripper_bodies = [
        "gripper_base_link", "right_finger_prox_link", "right_finger_dist_link",
        "left_finger_prox_link", "left_finger_dist_link",
    ]
    for i, b1 in enumerate(gripper_bodies):
        for b2 in gripper_bodies[i + 1:]:
            ET.SubElement(contact, "exclude", body1=b1, body2=b2)
    # Also exclude upper_wrist <-> gripper proximal links and base <-> shoulder handled above.

    # Actuators:
    #  - Indices 0..5: position actuators (PD control) for joint_1..joint_6.
    #  - Indices 6..11: motor actuators for nominal gravity compensation torque.
    # Each joint has actuatorfrcrange=[-effort, +effort], so MuJoCo clamps the
    # TOTAL torque (qfrc_actuator = PD + grav_comp) to the Kinova effort limit.
    actuator = ET.SubElement(mj, "actuator")
    for jname in ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]:
        info = used_limits[jname]
        approx = info["approx"]
        ET.SubElement(
            actuator,
            "position",
            name=f"{jname}_pos",
            joint=jname,
            kp=str(approx["kp"]),
            kv=str(approx["kv"]),
            ctrlrange=f"{info['lower']:.6g} {info['upper']:.6g}",
            ctrllimited="true",
        )
    for jname in ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]:
        info = used_limits[jname]
        ET.SubElement(
            actuator,
            "motor",
            name=f"{jname}_grav",
            joint=jname,
            gear="1",
            ctrllimited="true",
            ctrlrange=f"{-info['effort']:.6g} {info['effort']:.6g}",
        )

    ET.indent(mj, space="  ")
    out_mjcf.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(mj).write(out_mjcf, encoding="utf-8", xml_declaration=True)

    meta = {
        "source_urdf": str(urdf_path),
        "output_mjcf": str(out_mjcf),
        "physics_timestep": 0.002,
        "integrator": "implicitfast",
        "joint_limits_and_actuators": used_limits,
        "meshes_copied": used_meshes,
        "gripper_mode": "fixed at zero pose (reaching-only project; preserves mass/inertia)",
    }
    with out_meta.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[Phase 1] Wrote {out_mjcf} and {out_meta}")


if __name__ == "__main__":
    build_mjcf(URDF_PATH, OUT_MJCF, OUT_META)
