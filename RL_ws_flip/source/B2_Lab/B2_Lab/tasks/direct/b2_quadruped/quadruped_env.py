"""48-observation quadruped teachers sharing the existing scene and multi-critic step."""
import math
import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_from_euler_xyz
from ..b2_biped_walk.b2_biped_walk_env import B2BipedWalkEnv
from ..b2_modes.standing_states import seed_delayed_targets
from .fallen_states import FIELDS, load_fallen_states
from .logic import FALL_CLASSES, ready_mask, recovery_events


class B2QuadrupedEnv(B2BipedWalkEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        if cfg.training_profile not in ("quad_walk", "fall_recovery"):
            raise ValueError("Expected quadruped teacher profile")
        probabilities = cfg.recovery_curriculum_probabilities
        if len(probabilities) != 3 or any(len(row) != 4 or min(row) < 0 or not math.isclose(sum(row), 1.0) for row in probabilities):
            raise ValueError("Recovery curriculum requires three normalized four-class probability rows")
        if not 0 <= cfg.recovery_height_start < cfg.recovery_regularization_height < cfg.quad_height - cfg.recovery_height_tolerance:
            raise ValueError("Recovery height gates must precede the standing height tolerance")
        super().__init__(cfg, render_mode, **kwargs)
        self.recovery = cfg.training_profile == "fall_recovery"
        self.is_standing.zero_()
        self._quad_pose = self._robot.data.default_joint_pos.clone()
        for ids, value in ((self._hip_ids, cfg.quad_hip), (self._thigh_ids, cfg.quad_thigh), (self._calf_ids, cfg.quad_calf)):
            self._quad_pose[:, ids] = value
        self._bank = None
        if self.recovery and not cfg.recovery_collect:
            bank = load_fallen_states(cfg.recovery_states_path, self._robot.joint_names, self.step_dt,
                                      self._quad_pose[0], cfg.action_scale)
            self._bank = {key: bank[key].to(self.device) for key in (*FIELDS, "labels")}
            self._class_indices = [(self._bank["labels"] == k).nonzero().flatten() for k in range(4)]
        # The torso USD distributes collisions over fixed accessory links as well.
        self._body_contact_ids, _ = self._contact_sensor.find_bodies(
            "base_link|f_dc_link|f_oc_link|head_Link|imu_link|lidar_link|r_dc_link|r_oc_link|tail_link")
        for name in ("_ready_steps", "_hold_steps", "_labels", "_bank_indices"):
            setattr(self, name, torch.zeros(self.num_envs, dtype=torch.long, device=self.device))
        for name in ("_achieved", "_hold_pending", "_new_success", "_new_hold"):
            setattr(self, name, torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
        self._elapsed = torch.zeros(self.num_envs, device=self.device)
        self._recovery_time = torch.zeros_like(self._elapsed)
        self._previous_upright = torch.zeros_like(self._elapsed)
        self._foot_air_time = torch.zeros(self.num_envs, 4, device=self.device)
        self._foot_last_contact = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)
        self._curriculum_level = 0
        self._curriculum_trials = self._curriculum_successes = 0
        self._evaluation_class = None
        self._stats = {key: torch.zeros(4, device=self.device) for key in (
            "completed", "successes", "recovery_time_sum", "hold_evaluated", "hold_passed", "hold_censored", "timeouts", "failures")}
        self._reward_terms = ["orientation", "height", "pose", "stop_motion", "support", "progress", "success", "hold",
                              "lin_vel_track", "yaw_track", "air_time", "clearance", "flight", "slip",
                              "dof_torques", "dof_acc", "action_rate", "joint_pos_limit", "joint_vel_limit",
                              "joint_torque_limit", "body_contact", "calf_contact", "undesired_contact", "impact", "failure"]
        self._episode_sums = {k: torch.zeros_like(self._elapsed) for k in self._reward_terms + ["alpha", "beta", "recoverability", "is_standing_frac"]}
        self._metric_sums = {k: torch.zeros_like(self._elapsed) for k in (
            "vx_error", "vy_error", "yaw_error", "vx", "vy", "yaw_rate", "height", "upright", "slip",
            "stop_speed", "action_abs", "action_saturation", "body_contact", "calf_contact")}
        self._last_metrics = {}
        self._last_terms = {}

    def set_commands(self, commands):
        super().set_commands(commands)
        if self.recovery:
            self.commands.zero_()

    def _sample_commands(self, env_ids):
        n = len(env_ids)
        for axis, bounds in enumerate((self.cfg.cmd_lin_vel_x, self.cfg.cmd_lin_vel_y, self.cfg.cmd_yaw)):
            self.commands[env_ids, axis] = torch.empty(n, device=self.device).uniform_(*bounds)
        zero = torch.rand(n, device=self.device) < self.cfg.zero_cmd_prob
        self.commands[env_ids[zero]] = 0
        if self.recovery:
            self.commands[env_ids] = 0
        self._command_time_left[env_ids] = torch.empty(n, device=self.device).uniform_(*self.cfg.command_resampling_time)

    def _pre_physics_step(self, actions):
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Nonfinite teacher action")
        self._actions.copy_(actions.clamp(-100.0, 100.0))
        self.is_standing.zero_()
        self._compute_mode()
        self._previous_upright.copy_(-self._robot.data.projected_gravity_b[:, 2])
        self._processed_actions = self._quad_pose + self.cfg.action_scale * self._actions

    def _compute_critic_weights(self):
        return self.commands.new_tensor([1.0, 0.0 if self.recovery else 1.0, self.cfg.safety_weight]).expand(self.num_envs, -1)

    def _ground_velocity(self):
        return torch.cat((self._robot.data.root_lin_vel_b[:, :2], self._robot.data.root_ang_vel_b[:, 2:3]), -1)

    def _ready(self):
        d, cfg = self._robot.data, self.cfg
        c = self._contacts()
        return ready_mask(d.projected_gravity_b, d.root_pos_w[:, 2] - self._terrain.env_origins[:, 2],
                          c[:, self._feet_contact_ids], c[:, self._body_contact_ids].any(-1) | c[:, self._calf_contact_ids].any(-1),
                          d.root_lin_vel_w.norm(dim=-1), d.root_ang_vel_w.norm(dim=-1), cfg)

    def _get_dones(self):
        d, cfg = self._robot.data, self.cfg
        self._elapsed += self.step_dt
        finite = torch.isfinite(d.root_state_w).all(-1) & torch.isfinite(d.joint_pos).all(-1) & torch.isfinite(d.joint_vel).all(-1)
        height = d.root_pos_w[:, 2] - self._terrain.env_origins[:, 2]
        invalid = ~finite | (height < -0.1) | (height > 3.0)
        self._new_success.zero_()
        self._new_hold.zero_()
        if self.recovery:
            events = recovery_events(self._ready(), self._ready_steps, self._achieved, self._hold_steps, self._hold_pending,
                                     math.ceil(cfg.recovery_ready_s / self.step_dt), math.ceil(cfg.recovery_hold_s / self.step_dt))
            self._ready_steps, self._achieved, self._hold_steps, self._hold_pending, self._new_success, self._new_hold, lost = events
            self._recovery_time[self._new_success] = self._elapsed[self._new_success]
            for key, mask in (("hold_evaluated", self._new_hold | lost), ("hold_passed", self._new_hold)):
                self._stats[key].scatter_add_(0, self._labels, mask.float())
            timed_out = (self._elapsed >= cfg.recovery_timeout_s) & ~self._achieved
            failed = invalid | timed_out
        else:
            bad = (height < cfg.quad_fail_height) | (-d.projected_gravity_b[:, 2] < cfg.quad_fail_upright)
            self._fall_steps[:] = torch.where(bad, self._fall_steps + 1, 0)
            failed = invalid | (self._fall_steps >= self._fail_steps_required)
        if cfg.recovery_collect:
            failed = invalid
        return failed, self.episode_length_buf >= self.max_episode_length - 1

    def _get_rewards(self):
        d, cfg, dt = self._robot.data, self.cfg, self.step_dt
        contact = self._contacts()
        feet = contact[:, self._feet_contact_ids]
        body = contact[:, self._body_contact_ids].any(-1).float()
        calf = contact[:, self._calf_contact_ids].any(-1).float()
        height = d.root_pos_w[:, 2] - self._terrain.env_origins[:, 2]
        upright = -d.projected_gravity_b[:, 2]
        # Do not give a strong height/pose/contact objective while still inverted.
        gate = ((upright - 0.4) / 0.5).clamp(0, 1) if self.recovery else torch.ones_like(height)
        moving = (self.commands[:, :2].norm(dim=-1) > cfg.quad_command_threshold) | (self.commands[:, 2].abs() > cfg.quad_command_threshold)
        if self.recovery:
            # Rolling and extending the legs must precede stationary regularization.
            extension = ((height - cfg.recovery_height_start) / (cfg.quad_height - cfg.recovery_height_start)).clamp(0, 1)
            regularization = gate * ((height - cfg.recovery_regularization_height)
                                     / (cfg.quad_height - cfg.recovery_height_tolerance - cfg.recovery_regularization_height)).clamp(0, 1)
            stationary = regularization * self._achieved
            height_score = extension
            pose_weight = torch.where(self._achieved, cfg.quad_stop_pose_scale, cfg.recovery_pose_scale)
            pose_gate = gate
        else:
            regularization = stationary = gate
            height_score = torch.exp(-(height - cfg.quad_height).square() / cfg.quad_height_variance)
            pose_weight = torch.where(moving, cfg.quad_pose_scale, cfg.quad_stop_pose_scale)
            pose_gate = gate
        motion = self._ground_velocity()
        error = self.commands - motion
        slip = (d.body_lin_vel_w[:, self._feet_body_ids, :2].square().sum(-1) * feet).sum(-1)
        clearance = (d.body_link_pos_w[:, self._feet_body_ids, 2] - self._terrain.env_origins[:, 2:3] - cfg.rear_foot_radius).clamp_min(0)
        # Use instantaneous contact for touchdown; historical contact would blur events.
        force = self._contact_sensor.data.net_forces_w[:, self._feet_contact_ids].norm(dim=-1)
        now = force > cfg.contact_force_threshold
        air = self._foot_air_time + dt
        touchdown = now & ~self._foot_last_contact & (self._foot_air_time > 0)
        air_score = ((air - cfg.quad_air_time_target).clamp(-cfg.quad_air_time_target, cfg.quad_air_time_target)
                     * touchdown * (air < cfg.quad_air_time_max)).sum(-1)
        self._foot_air_time[:] = torch.where(now, 0, air)
        self._foot_last_contact.copy_(now)
        zeros = torch.zeros_like(height)
        terms = {key: zeros.clone() for key in self._reward_terms}
        terms.update(
            orientation=((upright + 1) * 0.5 if self.recovery else torch.exp(-d.projected_gravity_b[:, :2].square().sum(-1) / 0.15))
                        * (cfg.recovery_orientation_scale if self.recovery else cfg.quad_orientation_scale) * dt,
            height=height_score * cfg.quad_height_scale * gate * dt,
            pose=(d.joint_pos - self._quad_pose).square().sum(-1)
                 * pose_weight * pose_gate * dt,
            stop_motion=(d.root_lin_vel_w.square().sum(-1) + d.root_ang_vel_w.square().sum(-1))
                        * cfg.quad_stop_motion_scale * ~moving * stationary * dt,
            slip=slip * cfg.quad_slip_scale * regularization * dt,
            dof_torques=d.applied_torque.square().sum(-1) * cfg.joint_torque_scale * dt,
            dof_acc=d.joint_acc.square().sum(-1) * cfg.joint_accel_scale * dt,
            action_rate=(self._actions - self.last_actions).square().sum(-1) * cfg.action_rate_scale * dt,
            joint_pos_limit=self.joint_limit_log_barrier(d.joint_pos, self._joint_pos_limits[:, 0], self._joint_pos_limits[:, 1]).sum(-1) * cfg.joint_pos_limit_scale * dt,
            joint_vel_limit=self.joint_limit_log_barrier(d.joint_vel, -self._joint_vel_limits, self._joint_vel_limits, margin_ratio=0.3).sum(-1) * cfg.joint_vel_limit_scale * dt,
            joint_torque_limit=self.joint_limit_log_barrier(d.computed_torque, -self._torque_limits, self._torque_limits).sum(-1) * cfg.joint_torque_limit_scale * dt,
            body_contact=body * cfg.base_contact_scale * regularization * dt,
            calf_contact=calf * cfg.undesired_contact_scale * regularization * dt,
            undesired_contact=contact[:, self._undesired_contact_ids].float().sum(-1) * cfg.undesired_contact_scale * regularization * dt,
            # Weight-normalized excess impact, including necessary recovery contacts.
            impact=(self._contact_sensor.data.net_forces_w.norm(dim=-1).amax(-1) / self._body_weight - 3).clamp_min(0).square() * -0.1 * dt,
            failure=self.reset_terminated.float() * cfg.failure_scale,
        )
        if self.recovery:
            terms["progress"] = (upright - self._previous_upright) * cfg.recovery_progress_scale
            terms["support"] = feet.all(-1) * gate * cfg.recovery_support_scale * dt
            terms["success"] = self._new_success.float() * cfg.recovery_success_bonus
            terms["hold"] = self._new_hold.float() * cfg.recovery_hold_bonus
        else:
            terms["lin_vel_track"] = torch.exp(-error[:, :2].square().sum(-1) / cfg.linear_tracking_variance) * cfg.lin_vel_scale * dt
            terms["yaw_track"] = torch.exp(-error[:, 2].square() / cfg.yaw_tracking_variance) * cfg.yaw_rate_scale * dt
            terms["air_time"] = air_score * moving * cfg.quad_air_time_scale * dt
            terms["clearance"] = ((clearance - cfg.quad_clearance).square() * ~now
                                  * d.body_lin_vel_w[:, self._feet_body_ids, :2].norm(dim=-1)).sum(-1) * moving * cfg.quad_clearance_scale * dt
            terms["flight"] = ~feet.any(-1) * moving * cfg.quad_flight_scale * dt
        metrics = dict(vx_error=error[:, 0].abs(), vy_error=error[:, 1].abs(), yaw_error=error[:, 2].abs(),
                       vx=motion[:, 0], vy=motion[:, 1], yaw_rate=motion[:, 2], height=height, upright=upright,
                       slip=slip, stop_speed=d.root_lin_vel_w.norm(dim=-1) * ~moving,
                       action_abs=self._actions.abs().mean(-1), action_saturation=(self._actions.abs() >= 99.9).float().mean(-1),
                       body_contact=body, calf_contact=calf)
        for key, value in terms.items():
            self._episode_sums[key] += value
        for key, value in metrics.items():
            self._metric_sums[key] += value
        self._last_terms, self._last_metrics = terms, metrics
        self._episode_steps += 1
        posture = {"orientation", "height", "pose", "stop_motion", "support", "progress", "success", "hold"}
        locomotion = {"lin_vel_track", "yaw_track", "air_time", "clearance", "flight"}
        rewards = {"posture": sum(terms[k] for k in posture), "locomotion": sum(terms[k] for k in locomotion),
                   "safety": sum(terms[k] for k in terms.keys() - posture - locomotion)}
        if not torch.isfinite(torch.stack(list(rewards.values()))).all():
            raise FloatingPointError("Nonfinite quadruped teacher reward")
        return rewards

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        valid = env_ids[self._episode_steps[env_ids] > 0]
        self.extras["log"] = {}
        if len(valid):
            duration = self._episode_steps[valid] * self.step_dt
            for key in self._reward_terms:
                self.extras["log"]["Episode_Reward/" + key] = (self._episode_sums[key][valid] / duration).mean()
            for key, value in self._metric_sums.items():
                self.extras["log"]["Quadruped/" + key] = (value[valid] / self._episode_steps[valid]).mean()
            if self.recovery:
                completed = self.reset_terminated[valid] | self.reset_time_outs[valid]
                successes = completed & self._achieved[valid]
                for key, values in (("completed", completed.float()), ("successes", successes.float()),
                                    ("recovery_time_sum", self._recovery_time[valid] * successes),
                                    ("timeouts", (completed & ~self._achieved[valid] & (self._elapsed[valid] >= self.cfg.recovery_timeout_s)).float()),
                                    ("failures", (completed & self.reset_terminated[valid]).float()),
                                    ("hold_censored", self._hold_pending[valid].float())):
                    self._stats[key].scatter_add_(0, self._labels[valid], values)
                self._curriculum_trials += int(completed.sum())
                self._curriculum_successes += int(successes.sum())
                if (self.cfg.recovery_curriculum and self._curriculum_level < 2
                        and self._curriculum_trials >= self.cfg.recovery_curriculum_min_trials):
                    if self._curriculum_successes / self._curriculum_trials >= self.cfg.recovery_curriculum_success:
                        self._curriculum_level += 1
                    self._curriculum_trials = self._curriculum_successes = 0
                self.extras["log"]["Recovery/curriculum_level"] = float(self._curriculum_level)
                self.extras["log"]["Recovery/completed_success_rate"] = self._stats["successes"].sum() / self._stats["completed"].sum().clamp_min(1)
                for k, name in enumerate(FALL_CLASSES):
                    self.extras["log"][f"Recovery/{name}_success_rate"] = self._stats["successes"][k] / self._stats["completed"][k].clamp_min(1)
                self.extras["log"]["Recovery/mean_recovery_time"] = self._stats["recovery_time_sum"].sum() / self._stats["successes"].sum().clamp_min(1)
                self.extras["log"]["Recovery/hold_rate"] = self._stats["hold_passed"].sum() / self._stats["hold_evaluated"].sum().clamp_min(1)
        DirectRLEnv._reset_idx(self, env_ids)
        for sums in (self._episode_sums, self._metric_sums):
            for value in sums.values():
                value[env_ids] = 0
        for name in ("_episode_steps", "_moving_steps", "_gait_steps", "_elapsed", "_recovery_time", "_fall_steps", "_ready_steps", "_hold_steps"):
            getattr(self, name)[env_ids] = 0
        for name in ("_achieved", "_hold_pending", "_new_success", "_new_hold"):
            getattr(self, name)[env_ids] = False
        self._foot_air_time[env_ids] = 0
        self._foot_last_contact[env_ids] = False
        self.is_standing[env_ids] = 0
        self._sample_commands(env_ids)
        n = len(env_ids)
        if self._bank is not None:
            if self._evaluation_class is not None:
                labels = torch.full((n,), self._evaluation_class, dtype=torch.long, device=self.device)
            elif self.cfg.recovery_curriculum:
                probabilities = self.commands.new_tensor(self.cfg.recovery_curriculum_probabilities[self._curriculum_level])
                labels = torch.multinomial(probabilities, n, replacement=True)
            else:
                labels = torch.randint(4, (n,), device=self.device)
            indices = torch.empty(n, dtype=torch.long, device=self.device)
            for k, rows in enumerate(self._class_indices):
                mask = labels == k
                indices[mask] = rows[torch.randint(len(rows), (int(mask.sum()),), device=self.device)]
            self._bank_indices[env_ids], self._labels[env_ids] = indices, labels
            state = {key: self._bank[key][indices] for key in FIELDS}
            root, q, qd, action, target = (state[k].clone() for k in FIELDS)
        else:
            root = self._robot.data.default_root_state[env_ids].clone()
            root[:, :3] = 0
            root[:, 2] = self.cfg.quad_height
            zero = torch.zeros(n, device=self.device)
            root[:, 3:7] = quat_from_euler_xyz(zero, zero, torch.empty_like(zero).uniform_(-math.pi, math.pi))
            root[:, 7:] = torch.empty(n, 6, device=self.device).uniform_(-self.cfg.quad_reset_velocity_noise, self.cfg.quad_reset_velocity_noise)
            q = self._quad_pose[env_ids] + torch.empty(n, 12, device=self.device).uniform_(-self.cfg.quad_reset_joint_noise, self.cfg.quad_reset_joint_noise)
            q = q.clamp(self._joint_pos_limits[:, 0], self._joint_pos_limits[:, 1])
            qd, action, target = torch.zeros_like(q), torch.zeros_like(q), self._quad_pose[env_ids].clone()
        root[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
        self._robot.set_joint_position_target(target, env_ids=env_ids)
        self._processed_actions[env_ids] = target
        self._actions[env_ids] = action
        self.last_actions[env_ids] = action
        for actuator in self._robot.actuators.values():
            seed_delayed_targets(actuator, env_ids, target[:, actuator.joint_indices])
        self._compute_mode()

    def teacher_state(self):
        return {"curriculum_level": self._curriculum_level, "curriculum_trials": self._curriculum_trials,
                "curriculum_successes": self._curriculum_successes}

    def restore_teacher_state(self, state):
        self._curriculum_level = int(state["curriculum_level"])
        self._curriculum_trials = int(state["curriculum_trials"])
        self._curriculum_successes = int(state["curriculum_successes"])
