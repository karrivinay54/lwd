"""Position-only Damped Least Squares (DLS) IK baseline for Gen3 Lite reaching.

Uses the SAME nominal MuJoCo model, action bounds, limits, and noisy measurements
q_meas as PPO. If any component of k * dq / 0.05 exceeds 1.0 in magnitude, the
entire vector is scaled down uniformly to preserve direction.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from gravity_comp import NominalGravityCompensator


class DampedLeastSquaresIK:
    """Computes normalized reaching actions a_t in [-1, 1]^6 using position-only DLS IK."""

    def __init__(
        self,
        mjcf_path: str | Path = "models/gen3_lite.xml",
        tool_site_name: str = "tool_frame_site",
        action_scale_rad: float = 0.05,
        damping_lambda: float = 0.05,
        gain_k: float = 1.0,
    ) -> None:
        self.nominal = NominalGravityCompensator(
            Path(mjcf_path), n_arm_joints=6, tool_site_name=tool_site_name
        )
        self.action_scale_rad = float(action_scale_rad)
        self.damping_lambda = float(damping_lambda)
        self.gain_k = float(gain_k)

    def compute_action(self, q_meas: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
        """Compute normalized action from noisy measured joint positions and target."""
        p_tool, jacp = self.nominal.tool_frame_fk_and_jacp(q_meas)
        err = np.asarray(target_pos, dtype=np.float64) - p_tool

        # Damped least squares: dq = J^T (J J^T + lambda^2 I)^(-1) err
        jjt = jacp @ jacp.T
        damped = jjt + (self.damping_lambda ** 2) * np.eye(3, dtype=np.float64)
        dq = jacp.T @ np.linalg.solve(damped, err)

        raw_action = self.gain_k * dq / self.action_scale_rad
        max_abs = float(np.max(np.abs(raw_action)))
        if max_abs > 1.0:
            raw_action = raw_action / max_abs
        return raw_action.astype(np.float32)
