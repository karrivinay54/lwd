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

    def __init__(self, nominal_mjcf_path: Path, n_arm_joints: int = 6) -> None:
        self.nominal_mjcf_path = Path(nominal_mjcf_path)
        self.n_arm_joints = n_arm_joints
        self._model = mujoco.MjModel.from_xml_path(str(self.nominal_mjcf_path))
        self._data = mujoco.MjData(self._model)

    def compute(self, qpos: np.ndarray) -> np.ndarray:
        """Return nominal gravity compensation torques (Nm) for joint positions qpos."""
        self._data.qpos[: self.n_arm_joints] = qpos[: self.n_arm_joints]
        self._data.qvel[: self.n_arm_joints] = 0.0
        self._data.qacc[: self.n_arm_joints] = 0.0
        # mj_rne with zero velocity/acceleration yields exact gravity torque g(q).
        mujoco.mj_forward(self._model, self._data)
        return self._data.qfrc_bias[: self.n_arm_joints].copy()

    @property
    def total_mass_kg(self) -> float:
        return float(np.sum(self._model.body_mass))
