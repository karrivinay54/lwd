"""Phase 2: Gymnasium reaching environment for the Kinova Gen3 Lite (tool_frame position).

Follows PLAN.md exactly:
- Action a_t in [-1, 1]^6 -> q_des = clip(q_des + 0.05 * a_t, joint_low, joint_high).
- 20 Hz control (25 physics substeps of 0.002 s).
- Gravity compensation computed from a separate nominal model using TRUE qpos,
  applied via 6 <motor> actuators (data.ctrl[6:12]), updated every physics substep.
- Total torque capped per joint by MuJoCo's actuatorfrcrange; saturation tracked
  from data.qfrc_actuator[:6].
- Observation uses q_meas = qpos + noise (when obs_noise_std > 0) and nominal-model
  FK of q_meas for ee_to_target; qvel and q_des are noise-free; obs_hold_count and
  obs_bonus_given are computed from measured distance.
- Reward and true episode success use the TRUE tool_frame position and true counter.
- target_source MUST be set explicitly: "random" (training) or an existing .npz path
  (evaluation only). Fails immediately if missing or file does not exist.
- Collisions DO NOT end the episode: keep stepping, apply -1.0 once per control step
  with any contact. Episode always runs 100 steps (truncated=True, terminated=False).
- Success requires the 10-step true-distance hold AND no collision anywhere in the episode.
- set_dynamics_params calls mujoco.mj_setConst(model, data) after changing mass/inertia,
  then resets the state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from gravity_comp import NominalGravityCompensator


class Gen3LiteReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        target_source: str | Path,
        config_path: str | Path = "configs/phase2_env.yaml",
        obs_noise_std: float = 0.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if target_source is None or str(target_source).strip() == "":
            raise ValueError(
                "target_source must be set explicitly to 'random' or a path to an existing .npz target file."
            )

        self.config_path = Path(config_path)
        with self.config_path.open("r", encoding="utf-8") as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f)

        self.mjcf_path = Path(self.cfg["mjcf_path"])
        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self.data = mujoco.MjData(self.model)

        # Save nominal dynamics arrays for exact reset & randomization scaling.
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_body_inertia = self.model.body_inertia.copy()
        self._nominal_dof_damping = self.model.dof_damping[:6].copy()
        self._nominal_dof_frictionloss = self.model.dof_frictionloss[:6].copy()

        # Separate nominal model for gravity compensation AND noisy-observation FK.
        self.nominal = NominalGravityCompensator(
            self.mjcf_path, n_arm_joints=6, tool_site_name=self.cfg["tool_site_name"]
        )

        self.tool_sid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, self.cfg["tool_site_name"]
        )
        self.joint_low = self.model.jnt_range[:6, 0].astype(np.float64).copy()
        self.joint_high = self.model.jnt_range[:6, 1].astype(np.float64).copy()
        self.effort_limits = self.model.jnt_actfrcrange[:6, 1].astype(np.float64).copy()

        self.substeps = int(self.cfg["substeps"])
        self.action_scale = float(self.cfg["action_scale_rad"])
        self.max_steps = int(self.cfg["max_episode_steps"])
        self.start_q_nom = np.array(self.cfg["start_q_nominal_rad"], dtype=np.float64)
        self.start_q_noise = float(self.cfg["start_q_noise_rad"])
        self.success_thresh = float(self.cfg["success_dist_threshold_m"])
        self.success_hold_req = int(self.cfg["success_hold_steps"])

        r_cfg = self.cfg["reward"]
        self.r_dist_weight = float(r_cfg["dist_weight"])
        self.r_success_bonus = float(r_cfg["success_bonus"])
        self.r_smooth_coef = float(r_cfg["action_smooth_coef"])
        self.r_collision_penalty = float(r_cfg["collision_penalty"])

        self.obs_noise_std = float(obs_noise_std)

        # Explicit target source handling (never silently falls back to val/test files).
        self.target_source_str = str(target_source)
        if self.target_source_str == "random":
            self.use_random_targets = True
            self.targets: np.ndarray | None = None
        else:
            t_path = Path(target_source)
            if not t_path.exists():
                raise FileNotFoundError(f"Target file not found: {t_path}")
            self.use_random_targets = False
            self.targets = np.load(t_path)["targets"].astype(np.float64)

        # Action: 6 normalized increments in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        # Observation (32,): q_meas(6), qvel(6), q_des(6), target(3), ee_to_target_meas(3),
        #                    prev_action(6), obs_hold_frac(1), obs_bonus_given(1)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(32,), dtype=np.float32
        )

        # Episode state
        self.q_des = np.zeros(6, dtype=np.float64)
        self.prev_action = np.zeros(6, dtype=np.float64)
        self.target_pos = np.zeros(3, dtype=np.float64)
        self.step_count = 0
        self.true_hold_count = 0
        self.true_bonus_given = False
        self.true_ever_held_10 = False
        self.first_success_step: int | None = None
        self.ep_had_collision = False
        self.ep_collision_steps = 0
        self.obs_hold_count = 0
        self.obs_bonus_given = False
        self._last_q_meas = np.zeros(6, dtype=np.float64)
        self._last_ee_meas = np.zeros(3, dtype=np.float64)
        self._ep_sat_steps = 0
        self._ep_total_substeps = 0
        self._ep_peak_qfrc = np.zeros(6, dtype=np.float64)
        self._ep_joint_limit_hits = 0

    def set_dynamics_params(
        self,
        mass_scale: float | np.ndarray = 1.0,
        damping_scale: float | np.ndarray = 1.0,
        frictionloss_nm: np.ndarray | float | None = None,
        obs_noise_std: float | None = None,
    ) -> None:
        """Apply physical dynamics changes to the sim model ONLY (nominal compensator unchanged).

        Calls mujoco.mj_setConst(model, data) after updating mass/inertia so MuJoCo
        recomputes body_subtreemass and invweight0 constants, then resets state.
        """
        m_scale = np.asarray(mass_scale, dtype=np.float64)
        self.model.body_mass[:] = self._nominal_body_mass * m_scale
        if m_scale.ndim == 0:
            self.model.body_inertia[:] = self._nominal_body_inertia * float(m_scale)
        else:
            self.model.body_inertia[:] = self._nominal_body_inertia * m_scale[:, None]

        d_scale = np.asarray(damping_scale, dtype=np.float64)
        self.model.dof_damping[:6] = self._nominal_dof_damping * d_scale

        if frictionloss_nm is None:
            self.model.dof_frictionloss[:6] = self._nominal_dof_frictionloss
        elif np.isscalar(frictionloss_nm):
            self.model.dof_frictionloss[:6] = float(frictionloss_nm)
        else:
            self.model.dof_frictionloss[:6] = np.asarray(frictionloss_nm, dtype=np.float64)

        if obs_noise_std is not None:
            self.obs_noise_std = float(obs_noise_std)

        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def _sample_collision_free_start(self) -> np.ndarray:
        for _ in range(1000):
            noise = self.np_random.uniform(-self.start_q_noise, self.start_q_noise, size=6)
            q0 = np.clip(self.start_q_nom + noise, self.joint_low, self.joint_high)
            self.data.qpos[:6] = q0
            self.data.qvel[:6] = 0.0
            mujoco.mj_forward(self.model, self.data)
            if self.data.ncon == 0:
                return q0
        return self.start_q_nom.copy()

    def _sample_random_reachable_target(self) -> np.ndarray:
        start_tool = self.nominal.fk_tool_frame(self.start_q_nom)
        min_h = float(self.cfg["targets"]["min_tool_height_m"])
        min_d = float(self.cfg["targets"]["min_dist_from_start_m"])
        tmp = mujoco.MjData(self.model)
        for _ in range(5000):
            q = self.np_random.uniform(self.joint_low, self.joint_high)
            tmp.qpos[:6] = q
            tmp.qvel[:6] = 0.0
            mujoco.mj_forward(self.model, tmp)
            if tmp.ncon == 0:
                p = tmp.site_xpos[self.tool_sid].copy()
                if p[2] >= min_h and float(np.linalg.norm(p - start_tool)) >= min_d:
                    return p
        raise RuntimeError("Failed to sample a valid reachable target.")

    def _compute_obs(self) -> np.ndarray:
        q_true = self.data.qpos[:6].copy()
        if self.obs_noise_std > 0.0:
            q_meas = q_true + self.np_random.normal(0.0, self.obs_noise_std, size=6)
        else:
            q_meas = q_true
        self._last_q_meas = q_meas

        # Nominal-model FK of q_meas (never leaks true EE position when noisy).
        ee_meas = self.nominal.fk_tool_frame(q_meas)
        self._last_ee_meas = ee_meas
        ee_to_target_meas = self.target_pos - ee_meas
        dist_meas = float(np.linalg.norm(ee_to_target_meas))

        # Update measured-distance counter and bonus flag (separate from true counters).
        if dist_meas < self.success_thresh:
            self.obs_hold_count += 1
        else:
            self.obs_hold_count = 0
        if self.obs_hold_count >= self.success_hold_req:
            self.obs_bonus_given = True

        obs_hold_frac = min(self.obs_hold_count / float(self.success_hold_req), 1.0)
        obs = np.concatenate([
            q_meas,                                            # 6
            self.data.qvel[:6].copy(),                         # 6 (noise-free)
            self.q_des.copy(),                                 # 6 (noise-free)
            self.target_pos.copy(),                            # 3
            ee_to_target_meas,                                 # 3
            self.prev_action.copy(),                           # 6
            np.array([obs_hold_frac], dtype=np.float64),       # 1
            np.array([1.0 if self.obs_bonus_given else 0.0]),  # 1
        ]).astype(np.float32)
        return obs

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        mujoco.mj_resetData(self.model, self.data)

        if "start_q" in options:
            q0 = np.clip(np.asarray(options["start_q"], dtype=np.float64), self.joint_low, self.joint_high)
        else:
            q0 = self._sample_collision_free_start()

        self.data.qpos[:6] = q0
        self.data.qvel[:6] = 0.0
        self.q_des = q0.copy()
        self.data.ctrl[:6] = self.q_des
        self.data.ctrl[6:12] = self.nominal.compute(q0)
        mujoco.mj_forward(self.model, self.data)

        if "target_pos" in options:
            self.target_pos = np.asarray(options["target_pos"], dtype=np.float64).copy()
        elif "target_idx" in options and self.targets is not None:
            self.target_pos = self.targets[int(options["target_idx"])].copy()
        elif self.targets is not None:
            idx = int(self.np_random.integers(0, len(self.targets)))
            self.target_pos = self.targets[idx].copy()
        else:
            self.target_pos = self._sample_random_reachable_target()

        self.prev_action = np.zeros(6, dtype=np.float64)
        self.step_count = 0
        self.true_hold_count = 0
        self.true_bonus_given = False
        self.true_ever_held_10 = False
        self.first_success_step = None
        self.ep_had_collision = False
        self.ep_collision_steps = 0
        self.obs_hold_count = 0
        self.obs_bonus_given = False
        self._ep_sat_steps = 0
        self._ep_total_substeps = 0
        self._ep_peak_qfrc = np.zeros(6, dtype=np.float64)
        self._ep_joint_limit_hits = 0

        obs = self._compute_obs()
        true_dist = float(np.linalg.norm(self.target_pos - self.data.site_xpos[self.tool_sid]))
        info = {
            "true_distance_m": true_dist,
            "q_meas": self._last_q_meas.copy(),
            "target_pos": self.target_pos.copy(),
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        a_t = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        q_des_unclipped = self.q_des + self.action_scale * a_t
        limit_hit = bool(
            np.any(q_des_unclipped < self.joint_low) or np.any(q_des_unclipped > self.joint_high)
        )
        if limit_hit:
            self._ep_joint_limit_hits += 1
        self.q_des = np.clip(q_des_unclipped, self.joint_low, self.joint_high)
        self.data.ctrl[:6] = self.q_des

        # Collisions DO NOT end the episode — keep stepping through all substeps.
        step_collision = False
        step_sat = 0
        for _ in range(self.substeps):
            # Gravity comp ALWAYS uses true qpos from the separate nominal model.
            self.data.ctrl[6:12] = self.nominal.compute(self.data.qpos[:6])
            mujoco.mj_step(self.model, self.data)
            self._ep_total_substeps += 1
            qa = np.abs(self.data.qfrc_actuator[:6])
            self._ep_peak_qfrc = np.maximum(self._ep_peak_qfrc, qa)
            if np.any(qa >= self.effort_limits - 1e-6):
                step_sat += 1
            if self.data.ncon > 0:
                step_collision = True

        self._ep_sat_steps += step_sat
        if step_collision:
            self.ep_had_collision = True
            self.ep_collision_steps += 1
        self.step_count += 1

        # True distance & true success counter (never noisy).
        true_ee = self.data.site_xpos[self.tool_sid].copy()
        true_dist = float(np.linalg.norm(self.target_pos - true_ee))

        if (not self.ep_had_collision) and (true_dist < self.success_thresh):
            self.true_hold_count += 1
        else:
            self.true_hold_count = 0

        r_bonus = 0.0
        if (
            (not self.true_bonus_given)
            and (not self.ep_had_collision)
            and (self.true_hold_count >= self.success_hold_req)
        ):
            self.true_bonus_given = True
            self.true_ever_held_10 = True
            self.first_success_step = self.step_count
            r_bonus = self.r_success_bonus

        r_dist = -self.r_dist_weight * true_dist
        r_smooth = -self.r_smooth_coef * float(np.sum((a_t - self.prev_action) ** 2))
        r_collision = -self.r_collision_penalty if step_collision else 0.0
        reward = r_dist + r_bonus + r_smooth + r_collision

        self.prev_action = a_t.copy()

        # Episode never terminates early on collision; always runs to max_steps.
        terminated = False
        truncated = bool(self.step_count >= self.max_steps)

        is_success = bool(self.true_ever_held_10 and (not self.ep_had_collision))
        obs = self._compute_obs()
        info = {
            "reward_terms": {
                "distance": r_dist,
                "success_bonus": r_bonus,
                "action_smoothness": r_smooth,
                "collision": r_collision,
            },
            "true_distance_m": true_dist,
            "true_hold_count": self.true_hold_count,
            "is_success": is_success,
            "first_success_step": self.first_success_step if is_success else None,
            "step_collision": step_collision,
            "collision": self.ep_had_collision,
            "ep_collision_steps": self.ep_collision_steps,
            "joint_limit_hit": limit_hit,
            "ep_joint_limit_hits": self._ep_joint_limit_hits,
            "step_sat_substeps": step_sat,
            "ep_sat_substeps": self._ep_sat_steps,
            "ep_total_substeps": self._ep_total_substeps,
            "ep_sat_pct": float(100.0 * self._ep_sat_steps / max(1, self._ep_total_substeps)),
            "ep_peak_qfrc_actuator_nm": self._ep_peak_qfrc.copy(),
            "q_meas": self._last_q_meas.copy(),
            "target_pos": self.target_pos.copy(),
        }
        return obs, float(reward), terminated, truncated, info
