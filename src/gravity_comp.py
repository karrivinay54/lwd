"""Gravity compensation computed from a separate nominal MuJoCo model.

Keeping a dedicated nominal MjModel/MjData ensures that when the simulation
model's link masses or inertias are randomized (e.g., Phase 4 domain randomization),
the gravity compensation torque tau_g(q) does NOT change — it always reflects
the nominal robot model, just like a real controller with imperfect dynamics knowledge.
"""

from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np


class NominalGravityCompensator:
    """Computes static gravity torque qfrc_bias(q, qvel=0) from a separate nominal model."""

    def __init__(self, nominal_mjcf_path: Path, n_arm_joints: int = 6, tool_site_name: str = "tool_frame_site") -> None:
        self.nominal_mjcf_path = Path(nominal_mjcf_path)
        self.n_arm_joints = n_arm_joints
        self._model = mujoco.MjModel.from_xml_path(str(self.nominal_mjcf_path))
        self._data = mujoco.MjData(self._model)
        self._tool_sid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, tool_site_name)

    def _set_q(self, qpos: np.ndarray) -> None:
        self._data.qpos[: self.n_arm_joints] = qpos[: self.n_arm_joints]
        self._data.qvel[: self.n_arm_joints] = 0.0
        self._data.qacc[: self.n_arm_joints] = 0.0
        mujoco.mj_forward(self._model, self._data)

    def compute(self, qpos: np.ndarray) -> np.ndarray:
        """Return nominal gravity compensation torques (Nm) for joint positions qpos."""
        self._set_q(qpos)
        return self._data.qfrc_bias[: self.n_arm_joints].copy()

    def fk_tool_frame(self, qpos: np.ndarray) -> np.ndarray:
        """Return world-frame tool_frame position (3,) computed from the nominal model."""
        self._set_q(qpos)
        return self._data.site_xpos[self._tool_sid].copy()

    def tool_frame_fk_and_jacp(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (tool_pos (3,), position Jacobian (3, 6)) from the nominal model."""
        self._set_q(qpos)
        jacp = np.zeros((3, self._model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self._model, self._data, jacp, None, self._tool_sid)
        return self._data.site_xpos[self._tool_sid].copy(), jacp[:, : self.n_arm_joints].copy()

    @property
    def total_mass_kg(self) -> float:
        return float(np.sum(self._model.body_mass))
