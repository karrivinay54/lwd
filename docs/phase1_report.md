# Phase 1 Report: Kinova Gen3 Lite MJCF Conversion & Validation

**Source URDF:** `Kinovarobotics/ros2_kortex`, commit `b2aa46b29ae8fadd5b293c57e3500925c61eb8e8`  
**File:** `kortex_description/robots/gen3_lite.urdf`  
**Output MJCF:** [models/gen3_lite.xml](../models/gen3_lite.xml) (`nq=6, nv=6, nu=12`)  
**Conversion script:** [src/phase1_build_mjcf.py](../src/phase1_build_mjcf.py)  
**Gravity compensator:** [src/gravity_comp.py](../src/gravity_comp.py)  
**Validation script:** [src/phase1_validate.py](../src/phase1_validate.py)  
**Raw validation output:** [results/processed/phase1_validation.json](../results/processed/phase1_validation.json)  
**Decisions log:** [PLAN.md](../PLAN.md)

---

## 1. Values from Kinova (`ros2_kortex`) vs. Approximated Values

### Exact values taken from Kinova URDF
- **Link origins & orientations:** exact `<origin xyz="..." rpy="..."/>` converted to unit quaternions via `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`.
- **Masses, CoM positions, and full 3×3 inertia tensors:** exact `<inertial>` values for all 11 inertial links (`base_link` through `left_finger_dist_link`).
- **Joint axes:** `[0, 0, 1]` in each joint frame for `joint_1..joint_6`.
- **Total joint effort (torque) limits (`actuatorfrcrange`):** `joint_1`: ±10 Nm, `joint_2`: ±14 Nm, `joint_3`: ±10 Nm, `joint_4..6`: ±7 Nm.
- **Joint position limits:** intersection of URDF `<joint>` and `<ros2_control>` limits (`joint_2` capped at `2.36 rad`).
- **Visual & collision meshes:** official Kinova STL files copied into `models/meshes/`.
- **End-effector & tool frames:** `end_effector_link` and `tool_frame` (`xyz="0 0 0.130" rpy="0 0 1.57079632679"` from `dummy_link`).

### Approximated values (NOT provided by Kinova URDF)
| Parameter | Values (`joint_1 .. joint_6`) | Reason / notes |
| --- | --- | --- |
| Position actuator `kp` (Nm/rad) | `120, 160, 120, 80, 80, 60` | Tuned for stable 20 Hz tracking |
| Position actuator `kv` (Nm·s/rad) | `12, 16, 12, 8, 8, 6` | Chosen for well-damped motion without overshoot |
| Joint `damping` (Nm·s/rad) | `0.5, 0.8, 0.5, 0.3, 0.3, 0.2` | Typical small viscous joint damping |
| Joint `frictionloss` (Nm) | `0.2, 0.3, 0.2, 0.15, 0.15, 0.1` | Small nominal Coulomb friction; tested up to `0.50 Nm` |
| Joint `armature` (kg·m²) | `0.02, 0.03, 0.02, 0.01, 0.01, 0.008` | Small reflected rotor inertia for numerical stability |
| Physics timestep / integrator | `0.002 s` (500 Hz), `implicitfast` | 25 physics substeps per 20 Hz control step |
| Gripper fingers | **Fixed at zero (open) pose** | Reaching-only; preserves exact Kinova mass/inertia without mimic-joint DOFs |
| Contact exclusions | `world ↔ base_link`, parent–child pairs, internal gripper pairs | Prevents spurious self-collisions between adjacent convex hulls |
| Collision geometry | MuJoCo convex hulls of official STL meshes | Standard MuJoCo behavior; ground plane added at `z=0` |

### Discrepancy found inside Kinova `ros2_kortex`
| Joint | `gen3_lite.urdf` `<joint>` | `gen3_lite.urdf` `<ros2_control>` | `gen3_lite_macro.xacro` | **Used in MJCF** |
| --- | --- | --- | --- | --- |
| `joint_1` | `[-2.69, 2.69]` | `[-2.69, 2.69]` | `[-2.68, 2.68]` | `[-2.69, 2.69]` |
| `joint_2` | `[-2.69, 2.69]` | **`[-2.69, 2.36]`** | `[-2.61, 2.61]` | **`[-2.69, 2.36]`** |
| `joint_3` | `[-2.69, 2.69]` | `[-2.69, 2.69]` | `[-2.61, 2.61]` | `[-2.69, 2.69]` |
| `joint_4` | `[-2.59, 2.59]` | `[-2.59, 2.59]` | `[-2.60, 2.60]` | `[-2.59, 2.59]` |
| `joint_5` | `[-2.57, 2.57]` | `[-2.57, 2.57]` | `[-2.53, 2.53]` | `[-2.57, 2.57]` |
| `joint_6` | `[-2.59, 2.59]` | `[-2.59, 2.59]` | `[-2.60, 2.60]` | `[-2.59, 2.59]` |

---

## 2. Loaded Inertia & Center of Mass vs. URDF (all 11 inertial links)
- **Max mass error:** `4.00e-08 kg` (text precision only)
- **Max CoM position error (`body_ipos`):** `0.00e+00 m`
- **Max reconstructed 3×3 inertia matrix Frobenius error:** `1.14e-16` (machine epsilon)
- All 11 inertia tensors are positive-definite and satisfy triangle inequalities.

---

## 3. Forward Kinematics Validation (20 poses vs. pure-NumPy URDF FK)
- **`end_effector_link`:** max pos err = **`3.17e-09 m`**, max rot err = **`3.65e-08 rad`**
- **`tool_frame`:** max pos err = **`4.14e-09 m`**, max rot err = **`3.65e-08 rad`**

---

## 4. Gravity Compensation & Total Torque Cap (`qfrc_actuator`)
- **Actuator layout (`nu=12`):**
  - `0..5`: `<position>` actuators (`joint_1_pos .. joint_6_pos`) for PD control.
  - `6..11`: `<motor>` actuators (`joint_1_grav .. joint_6_grav`) receiving nominal gravity torque from `NominalGravityCompensator` (separate nominal `MjModel`/`MjData`).
- **Joint-level cap:** `actuatorfrclimited="true"` and `actuatorfrcrange=[-effort, +effort]` on every joint, so MuJoCo clamps the **total torque sum** `qfrc_actuator = PD + grav_comp` to Kinova's effort limits.
- **Gravity-comp independence test:** `+20%` mass/inertia perturbation on the sim model changed nominal gravity comp output by **`0.00e+00 Nm`** (`unchanged = True`).
- **Torque clamp test:** commanding extreme PD + `50 Nm` gravity motor inputs produced `qfrc_actuator` clamped strictly to **`[10.0, 14.0, 10.0, 7.0, 7.0, 7.0] Nm`** (`clamp_verified = True`).

---

## 5. Hold Tests at 500 Random Collision-Free Poses (0.5 s hold, sampled in 762 attempts)

| Condition | Mean tool err | p95 tool err | Max tool err | Peak `qfrc_actuator` | Sat (`qfrc_actuator`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **No gravity comp** (nominal mass) | `19.381 mm` | `47.791 mm` | **`54.645 mm`** | `11.36 Nm` | `0.00%` |
| **Nominal gravity comp** (nominal mass) | `0.000 mm` | `0.000 mm` | `0.000 mm` | `10.22 Nm` | `0.00%` |
| **Nominal gravity comp (`+35%` mass & inertia)** | **`6.315 mm`** | **`15.742 mm`** | **`18.313 mm`** | **`14.00 Nm`** | **`0.04%`** |

*Note:* With `+35%` uncompensated mass (Phase 4 OOD worst case), static droop reaches up to **18.3 mm** and briefly hits `joint_2`'s `14.0 Nm` cap — confirming that the nominal-vs-true mismatch is physically meaningful for Phase 4.

---

## 6. Joint Sweeps with 1.0 s Hold Periods & Clamped Saturation (Nominal + Gravity Comp)
Trajectory per joint at 20 Hz: `0 → +1.0` (1.0 s hold) → `-1.0` (1.0 s hold) → `0.0` (1.0 s hold). Measured from **`data.qfrc_actuator`**.

| Joint | Max track err (rad) | Hold err `+1 / -1 / 0` (rad) | Peak `qfrc_actuator` / limit (Nm) | Saturated steps |
| --- | ---: | :---: | ---: | ---: |
| `joint_1` | `0.0855` | `0.0005 / 0.0005 / 0.0005` | `6.49 / 10` | `0 / 3500 (0.00%)` |
| `joint_2` | `0.0857` | `0.0013 / 0.0013 / 0.0013` | **`14.00 / 14`** | **`50 / 3500 (1.43%)`** |
| `joint_3` | `0.0851` | `0.0008 / 0.0008 / 0.0008` | `8.49 / 10` | `0 / 3500 (0.00%)` |
| `joint_4` | `0.0855` | `0.0003 / 0.0003 / 0.0003` | `4.37 / 7` | `0 / 3500 (0.00%)` |
| `joint_5` | `0.0854` | `0.0005 / 0.0005 / 0.0005` | `4.46 / 7` | `0 / 3500 (0.00%)` |
| `joint_6` | `0.0849` | `0.0002 / 0.0002 / 0.0002` | `3.26 / 7` | `0 / 3500 (0.00%)` |

All joints settle to **≤ 0.0013 rad (0.07°)** during the 1.0 s holds with **0** collisions. Only `joint_2` saturates briefly (`1.43%` of steps) during the dynamic swing — confirming the total torque cap is actively enforced.

---

## 7. Friction Loss Tests up to `0.50 Nm` (Clamped `qfrc_actuator` + Nominal Gravity Comp)

| Friction setting | 500-pose hold mean / p95 / max (mm) | Sweep max hold err (rad) | Sweep saturated steps |
| --- | :---: | ---: | ---: |
| `nominal` (`[0.2, 0.3, 0.2, 0.15, 0.15, 0.1]` Nm) | `0.000 / 0.000 / 0.000` | `0.0013` | `50` |
| `uniform_0.25Nm` | `0.000 / 0.000 / 0.000` | `0.0010` | `47` |
| `uniform_0.50Nm` | `0.000 / 0.000 / 0.000` | **`0.0021`** | `55` |

Even at `0.50 Nm` uniform friction, all sweeps settle to **≤ 0.0021 rad (~0.12°)** with only a tiny increase in `joint_2` saturation (`50 → 55` of 3,500 steps).

---

## 8. Visual Evidence
- Zero pose PNG: [results/plots/phase1_zero_pose.png](../results/plots/phase1_zero_pose.png)
- 2×3 joint hold grid PNG: [results/plots/phase1_joint_grid.png](../results/plots/phase1_joint_grid.png)
- Animated joint sweep GIF: [results/plots/phase1_joint_sweep.gif](../results/plots/phase1_joint_sweep.gif)
