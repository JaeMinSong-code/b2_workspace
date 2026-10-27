"""Upright balance and commanded walking, without standup or recovery training."""

import math

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from ..b2_standup.b2_standup_env import B2StandupEnv
from .b2_biped_walk_env_cfg import B2BipedWalkEnvCfg
from .gait import GAIT_REWARD_KEYS, height_error, motion_requested, reference, scores
from ..b2_modes.standing_states import FIELDS, load_standing_states, seed_delayed_targets


class B2BipedWalkEnv(B2StandupEnv):
    """Reuse scene, sensors, observations and multi-reward step plumbing only."""

    cfg: B2BipedWalkEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        bank = (load_standing_states(cfg.standing_states_path)
                if cfg.standing_states_path and getattr(cfg, "training_profile", "biped") == "biped" else None)
        if cfg.gait_enabled:
            if not (cfg.gait_period > 0 and cfg.gait_height > 0 and 0 < cfg.gait_bias_ratio < 1
                    and 0 < cfg.gait_smoothing <= 1 - cfg.gait_bias_ratio
                    and cfg.gait_height_sigma > 0 and 0 <= cfg.gait_height_baseline < 1
                    and cfg.gait_height_mode in ("tracking", "minimum")):
                raise ValueError("Invalid gait period, clearance, smoothing or height reward settings")
        super().__init__(cfg, render_mode, **kwargs)
        self._processed_actions = self._robot.data.default_joint_pos.clone()
        self._biped_standing_states = None
        if bank is not None:
            load_standing_states(cfg.standing_states_path, self._robot.joint_names, self.step_dt)
            self._biped_standing_states = {k: bank[k].to(self.device) for k in FIELDS}
            print(f"[B2Biped] Learned standing resets: {len(bank['root_state'])} states from {bank['source_checkpoint']}", flush=True)
        self._biped_bank_indices = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.critic_names = ["posture", "locomotion", "safety"]
        self.num_critics = 3
        self.is_standing.fill_(1.0)
        self._fall_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._fail_steps_required = math.ceil(cfg.fail_duration_s / self.step_dt)
        self._command_time_left = torch.zeros(self.num_envs, device=self.device)
        self._episode_steps = torch.zeros(self.num_envs, device=self.device)
        self._moving_steps = torch.zeros_like(self._episode_steps)
        self._gait_steps = torch.zeros_like(self._episode_steps)
        self._gait_phase = torch.zeros_like(self._episode_steps)
        self._gait_last_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self._body_weight = self._robot.root_physx_view.get_masses().sum(-1).to(self.device) * 9.81
        self._calf_contact_ids, _ = self._contact_sensor.find_bodies("[FR][LR]_calf")
        self._rear_foot_body_ids = self._feet_body_ids[2:]
        self._rear_foot_contact_ids = self._feet_contact_ids[2:]
        self._front_foot_contact_ids = self._feet_contact_ids[:2]
        self._reward_terms = [
            "orientation", "height", "lin_vel_track", "yaw_track", "rear_foot_lift", "dof_torques",
            "dof_acc", "action_rate", "joint_pos_limit", "joint_vel_limit",
            "joint_torque_limit", "undesired_contact", "base_contact",
            "front_contact", "rear_slip", "failure",
        ]
        if cfg.gait_enabled:
            self._reward_terms += list(GAIT_REWARD_KEYS)
        # The inherited step also accumulates these four diagnostic keys.
        self._episode_sums = {
            k: torch.zeros(self.num_envs, device=self.device)
            for k in self._reward_terms + ["alpha", "beta", "recoverability", "is_standing_frac"]
        }
        self._metric_sums = {
            k: torch.zeros(self.num_envs, device=self.device)
            for k in ["vx_error", "vy_error", "yaw_error", "vx", "vy", "yaw_rate",
                      "base_height", "upright_fraction", "calf_contact_fraction",
                      "front_contact_fraction", "rear_foot_contact_fraction", "rear_slip",
                      "moving_vx_error", "moving_vy_error", "moving_yaw_error"]
        }
        if cfg.gait_enabled:
            for key in ("height_error", "flight_fraction", "single_support_fraction",
                        "double_support_fraction", "contact_match", "slip_speed",
                        "left_clearance", "right_clearance", "left_target", "right_target",
                        "left_air_fraction", "right_air_fraction", "left_touchdowns_per_s",
                        "right_touchdowns_per_s"):
                self._metric_sums["gait_" + key] = torch.zeros_like(self._episode_steps)

    def _gait_active(self):
        return motion_requested(self.commands, self.cfg.gait_command_threshold)

    def _advance_gait(self):
        if self.cfg.gait_enabled:
            # Exactly once per action, before physics: rewards use t+dt, next obs
            # contains that same clock. Observation reads never advance time.
            self._gait_phase[:] = torch.where(
                self._gait_active(), (self._gait_phase + self.step_dt / self.cfg.gait_period) % 1.0, 0.0)

    def _get_observations(self):
        obs = super()._get_observations()
        if self.cfg.gait_enabled:
            angle = 2 * math.pi * self._gait_phase
            clock = torch.stack((angle.sin(), angle.cos()), -1) * self._gait_active()[:, None]
            obs = {key: torch.cat((value, clock), -1) for key, value in obs.items()}
        return obs

    def _pre_physics_step(self, actions):
        self._advance_gait()
        self.is_standing.fill_(1.0)
        # Preserve the allocated action buffer across rollout and reset calls.
        self._actions.copy_(actions.clamp(-100.0, 100.0))
        self._compute_mode()
        self._processed_actions = self._robot.data.default_joint_pos + self.cfg.action_scale * self._actions

    def _compute_critic_weights(self):
        return self.commands.new_tensor([1.0, 1.0, self.cfg.safety_weight]).expand(self.num_envs, -1)

    def _ground_velocity(self):
        """Forward is the horizontal projection of the chest direction (-body z)."""
        chest = torch.zeros(self.num_envs, 3, device=self.device)
        chest[:, 2] = -1.0
        forward = quat_apply(self._robot.data.root_quat_w, chest)
        forward[:, 2] = 0.0
        forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        left = torch.stack([-forward[:, 1], forward[:, 0], torch.zeros_like(forward[:, 0])], dim=-1)
        velocity = self._robot.data.root_lin_vel_w
        return torch.stack([
            (velocity * forward).sum(-1), (velocity * left).sum(-1),
            self._robot.data.root_ang_vel_w[:, 2],
        ], dim=-1)

    def _contacts(self):
        force = self._contact_sensor.data.net_forces_w_history.norm(dim=-1).amax(dim=1)
        return force > self.cfg.contact_force_threshold

    def _get_dones(self):
        height = self._robot.data.root_pos_w[:, 2] - self._terrain.env_origins[:, 2]
        upright = -self._robot.data.projected_gravity_b[:, 0]
        fallen = (upright < self.cfg.fail_upright_threshold) | (height < self.cfg.fail_height)
        self._fall_steps[:] = torch.where(fallen, self._fall_steps + 1, 0)
        return self._fall_steps >= self._fail_steps_required, self.episode_length_buf >= self.max_episode_length - 1

    def _foot_lift_score(self, clearance, rear_contact, air_time, eligible):
        """Bounded clearance shaping during single support, not a gait guarantee."""
        swing = (~rear_contact) & (air_time > 0.0) & (air_time <= self.cfg.rear_foot_lift_max_air_time)
        lift = (clearance / self.cfg.rear_foot_lift_height).clamp(0.0, 1.0)
        single_support = rear_contact.sum(-1) == 1
        return (lift * swing).sum(-1) * single_support * eligible

    def _get_rewards(self):
        cfg, data, dt = self.cfg, self._robot.data, self.step_dt
        height = data.root_pos_w[:, 2] - self._terrain.env_origins[:, 2]
        motion = self._ground_velocity()
        error = self.commands - motion
        contact = self._contacts()
        rear_contact = contact[:, self._rear_foot_contact_ids]
        clearance = (
            data.body_link_pos_w[:, self._rear_foot_body_ids, 2]
            - self._terrain.env_origins[:, 2:3] - cfg.rear_foot_radius
        )
        motion_requested = (
            (self.commands[:, :2].norm(dim=-1) > cfg.rear_foot_lift_command_threshold)
            | (self.commands[:, 2].abs() > cfg.rear_foot_lift_command_threshold)
        )
        lift_eligible = (
            motion_requested & (-data.projected_gravity_b[:, 0] > 0.9) & (height >= 0.75)
            & ~contact[:, self._base_contact_ids].any(-1)
            & ~contact[:, self._front_foot_contact_ids].any(-1)
        )
        foot_lift = self._foot_lift_score(
            clearance, rear_contact,
            self._contact_sensor.data.current_air_time[:, self._rear_foot_contact_ids], lift_eligible,
        )
        rear_slip = (
            data.body_lin_vel_w[:, self._rear_foot_body_ids, :2].square().sum(-1)
            * contact[:, self._rear_foot_contact_ids]
        ).sum(-1)
        barrier = self.joint_limit_log_barrier
        terms = {
            "orientation": torch.exp(-(-1.0 - data.projected_gravity_b[:, 0]).square() / 0.25) * cfg.stand_orientation_scale * dt,
            "height": (1.0 - torch.exp(-(cfg.target_stand_height - height).square() / cfg.height_tracking_variance)) * cfg.stand_base_height_scale * dt,
            "lin_vel_track": torch.exp(-error[:, :2].square().sum(-1) / cfg.linear_tracking_variance) * cfg.lin_vel_scale * dt,
            "yaw_track": torch.exp(-error[:, 2].square() / cfg.yaw_tracking_variance) * cfg.yaw_rate_scale * dt,
            "rear_foot_lift": foot_lift * cfg.rear_foot_lift_scale * dt,
            "dof_torques": data.applied_torque.square().sum(-1) * cfg.joint_torque_scale * dt,
            "dof_acc": data.joint_acc.square().sum(-1) * cfg.joint_accel_scale * dt,
            "action_rate": (self._actions - self.last_actions).square().sum(-1) * cfg.action_rate_scale * dt,
            "joint_pos_limit": barrier(data.joint_pos, self._joint_pos_limits[:, 0], self._joint_pos_limits[:, 1], margin_ratio=0.1).sum(-1) * cfg.joint_pos_limit_scale * dt,
            "joint_vel_limit": barrier(data.joint_vel, -self._joint_vel_limits, self._joint_vel_limits, margin_ratio=0.3).sum(-1) * cfg.joint_vel_limit_scale * dt,
            "joint_torque_limit": barrier(data.computed_torque, -self._torque_limits, self._torque_limits, margin_ratio=0.1).sum(-1) * cfg.joint_torque_limit_scale * dt,
            "undesired_contact": contact[:, self._undesired_contact_ids].float().sum(-1) * cfg.undesired_contact_scale * dt,
            "base_contact": contact[:, self._base_contact_ids].float().sum(-1) * cfg.base_contact_scale * dt,
            "front_contact": contact[:, self._front_foot_contact_ids].float().sum(-1) * cfg.front_contact_scale * dt,
            "rear_slip": rear_slip * cfg.rear_slip_scale * dt,
            "failure": self.reset_terminated.float() * cfg.failure_scale,
        }
        metrics = {
            "vx_error": error[:, 0].abs(), "vy_error": error[:, 1].abs(), "yaw_error": error[:, 2].abs(),
            "vx": motion[:, 0], "vy": motion[:, 1], "yaw_rate": motion[:, 2], "base_height": height,
            "upright_fraction": ((-data.projected_gravity_b[:, 0] > 0.9) & (height >= 0.75)).float(),
            "calf_contact_fraction": contact[:, self._calf_contact_ids].any(-1).float(),
            "front_contact_fraction": contact[:, self._front_foot_contact_ids].any(-1).float(),
            "rear_foot_contact_fraction": contact[:, self._rear_foot_contact_ids].any(-1).float(),
            "rear_slip": rear_slip,
        }
        if cfg.gait_enabled:
            self._add_gait_rewards(terms, metrics, clearance)
        self._adapt_reward_terms(terms, metrics, contact, height)
        for key, value in terms.items():
            self._episode_sums[key] += value
        moving = self.commands.norm(dim=-1) > 1e-3
        for key in ("vx_error", "vy_error", "yaw_error"):
            metrics["moving_" + key] = metrics[key] * moving
        for key, value in metrics.items():
            self._metric_sums[key] += value
        self._episode_steps += 1
        self._moving_steps += moving
        if cfg.gait_enabled:
            self._gait_steps += self._gait_active()
        locomotion_keys = {"lin_vel_track", "yaw_track", "rear_foot_lift", *GAIT_REWARD_KEYS}
        return {
            "posture": terms["orientation"] + terms["height"],
            "locomotion": sum(terms[k] for k in locomotion_keys if k in terms),
            "safety": sum(terms[k] for k in self._reward_terms if k not in {
                "orientation", "height", *locomotion_keys,
            }),
        }

    def _add_gait_rewards(self, terms, metrics, clearance):
        cfg, data, dt = self.cfg, self._robot.data, self.step_dt
        active = self._gait_active()
        target, swing = reference(self._gait_phase, active, cfg.gait_height, cfg.gait_bias_ratio, cfg.gait_smoothing)
        # Instantaneous forces avoid rewarding contact left over in sensor history
        # when a foot has already lifted. Body and contact sensor IDs differ.
        force = self._contact_sensor.data.net_forces_w[:, self._rear_foot_contact_ids].norm(dim=-1)
        contact = force > cfg.contact_force_threshold
        velocity = data.body_lin_vel_w[:, self._rear_foot_body_ids, :2]
        values = scores(clearance, contact, force, velocity, self._body_weight,
                        target, swing, active, cfg.gait_height_sigma, cfg.gait_height_baseline,
                        cfg.gait_height_mode)
        for key, value in values.items():
            terms[key] = value * getattr(cfg, key + "_scale") * dt
        # Replace the old single-support lift bonus, which has no alternation.
        terms["rear_foot_lift"].zero_()
        slip = (velocity.square().sum(-1) * contact).sum(-1)
        # Preserve legacy stationary/transition safety; strengthen moving slip only.
        terms["rear_slip"] = torch.where(active, slip * cfg.gait_slip_scale * dt, terms["rear_slip"])
        count = contact.sum(-1)
        touchdown = contact & ~self._gait_last_contact
        self._gait_last_contact.copy_(contact)
        values = {
            "height_error": height_error(clearance, target, cfg.gait_height_mode).abs().mean(-1),
            "flight_fraction": (count == 0).float(),
            "single_support_fraction": (count == 1).float(),
            "double_support_fraction": (count == 2).float(),
            "contact_match": ((target <= 0) == contact).float().mean(-1),
            "slip_speed": (velocity.norm(dim=-1) * contact).sum(-1) / count.clamp_min(1),
            "left_clearance": clearance[:, 0], "right_clearance": clearance[:, 1],
            "left_target": target[:, 0], "right_target": target[:, 1],
            "left_air_fraction": (~contact[:, 0]).float(), "right_air_fraction": (~contact[:, 1]).float(),
            "left_touchdowns_per_s": touchdown[:, 0].float() / dt,
            "right_touchdowns_per_s": touchdown[:, 1].float() / dt,
        }
        metrics.update({"gait_" + key: value * active for key, value in values.items()})

    def _adapt_reward_terms(self, terms, metrics, contact, height):
        """Extension hook for tasks sharing the biped safety and tracking terms."""

    def _sample_commands(self, env_ids):
        super()._sample_commands(env_ids)
        self._command_time_left[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.command_resampling_time)

    def set_commands(self, commands):
        """Set play/evaluation commands, clipped to the training distribution."""
        value = torch.as_tensor(commands, dtype=self.commands.dtype, device=self.device)
        low = self.commands.new_tensor([self.cfg.cmd_lin_vel_x[0], self.cfg.cmd_lin_vel_y[0], self.cfg.cmd_yaw[0]])
        high = self.commands.new_tensor([self.cfg.cmd_lin_vel_x[1], self.cfg.cmd_lin_vel_y[1], self.cfg.cmd_yaw[1]])
        self.commands[:] = value.clamp(low, high)

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        # Aggregate using actual collected steps, not randomized episode clocks.
        valid_ids = env_ids[self._episode_steps[env_ids] > 0]
        self.extras["log"] = {}
        if len(valid_ids):
            duration = self._episode_steps[valid_ids] * self.step_dt
            for key in self._reward_terms:
                self.extras["log"]["Episode_Reward/" + key] = (self._episode_sums[key][valid_ids] / duration).mean()
            for key, value in self._metric_sums.items():
                ids = valid_ids
                count = self._episode_steps
                if key.startswith("moving_"):
                    ids = ids[self._moving_steps[ids] > 0]
                    count = self._moving_steps
                elif key.startswith("gait_"):
                    ids = ids[self._gait_steps[ids] > 0]
                    count = self._gait_steps
                self.extras["log"]["Biped/" + key] = (value[ids] / count[ids]).mean() if len(ids) else value.new_zeros(())
        DirectRLEnv._reset_idx(self, env_ids)
        for sums in (self._episode_sums, self._metric_sums):
            for value in sums.values():
                value[env_ids] = 0.0
        self._episode_steps[env_ids] = 0
        self._moving_steps[env_ids] = 0
        self._gait_steps[env_ids] = 0
        # Both 0 and half-cycle are double support; randomize which foot leads.
        if self.cfg.gait_enabled:
            self._gait_phase[env_ids] = torch.randint(2, (len(env_ids),), device=self.device) * 0.5
            self._gait_last_contact[env_ids] = True
        self._fall_steps[env_ids] = 0
        self._actions[env_ids] = 0
        self.last_actions[env_ids] = 0
        self.is_standing[env_ids] = 1.0
        self._sample_commands(env_ids)
        if self._biped_standing_states is not None:
            self._reset_from_standing_bank(env_ids)
            return
        root = self._robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self._terrain.env_origins[env_ids]
        zero = torch.zeros(len(env_ids), device=self.device)
        yaw = torch.empty_like(zero).uniform_(-math.pi, math.pi)
        root[:, 3:7] = quat_from_euler_xyz(zero, zero - math.pi / 2, yaw)
        root[:, 7:] = 0
        self._robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(
            self._robot.data.default_joint_pos[env_ids],
            torch.zeros_like(self._robot.data.default_joint_vel[env_ids]), env_ids=env_ids,
        )
        # DirectRLEnv.reset() writes actuator targets before the first policy step.
        # Seed the delay buffer with the reset pose, not stale/zero joint targets.
        self._robot.set_joint_position_target(self._robot.data.default_joint_pos[env_ids], env_ids=env_ids)

    def _reset_from_standing_bank(self, env_ids):
        """Restore the same physical state and delayed targets as quad_return."""
        bank = self._biped_standing_states
        ids = torch.randint(len(bank['root_state']), (len(env_ids),), device=self.device)
        self._biped_bank_indices[env_ids] = ids
        state = {k: v[ids] for k, v in bank.items()}
        root = state['root_state'].clone()
        root[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(state['joint_pos'], state['joint_vel'], env_ids=env_ids)
        self._robot.set_joint_position_target(state['joint_target'], env_ids=env_ids)
        self._processed_actions[env_ids] = state['joint_target']
        self._actions[env_ids] = state['actions']
        self.last_actions[env_ids] = state['actions']
        for actuator in self._robot.actuators.values():
            seed_delayed_targets(actuator, env_ids, state['joint_target'][:, actuator.joint_indices])
        self._compute_mode()

    def step(self, action):
        self.extras.pop("log", None)
        obs, rewards, terminated, truncated, extras = super().step(action)
        # Resample after reward computation so the transition keeps its old command.
        if self.cfg.command_resampling:
            self._command_time_left[~self.reset_buf] -= self.step_dt
            ids = ((self._command_time_left <= 0) & ~self.reset_buf).nonzero(as_tuple=False).flatten()
            if len(ids):
                self._sample_commands(ids)
                self.obs_buf = obs = self._get_observations()
        return obs, rewards, terminated, truncated, extras
