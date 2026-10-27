"""Three modes, with velocity tracking exclusively in upright walking mode."""

import math

import torch
from isaaclab.utils.math import quat_from_euler_xyz

from ..b2_biped_walk.b2_biped_walk_env import B2BipedWalkEnv
from .b2_modes_env_cfg import B2ModesEnvCfg
from .hip_alignment import hip_alignment_reward_rate
from ..b2_biped_walk.gait import GAIT_REWARD_KEYS


class B2ModesEnv(B2BipedWalkEnv):
    cfg: B2ModesEnvCfg
    STAND_UP, WALK, QUAD = 1, 2, 3

    def __init__(self, cfg, render_mode=None, **kwargs):
        if cfg.training_profile not in ("modes", "stand_hold", "quad_return"):
            raise ValueError("training_profile must be modes, stand_hold, or quad_return")
        if len(cfg.reset_mode_probabilities) != 3 or min(cfg.reset_mode_probabilities) < 0 or not math.isclose(sum(cfg.reset_mode_probabilities), 1.0):
            raise ValueError("reset_mode_probabilities must contain three probabilities summing to one")
        if not 0 <= cfg.pose_blend_upright_start < cfg.pose_blend_upright_end <= 1:
            raise ValueError("Invalid upright thresholds for pose blending")
        if cfg.stand_hold_hip_tolerance < 0 or cfg.stand_hold_hip_scale > 0:
            raise ValueError("Hip alignment requires a nonnegative tolerance and nonpositive scale")
        if any(lo >= hi for lo, hi in (cfg.stand_hold_hip_upright_range, cfg.stand_hold_hip_height_range)):
            raise ValueError("Hip alignment gates require increasing bounds")
        super().__init__(cfg, render_mode, **kwargs)
        if not 0 <= cfg.stand_hold_episode_probability <= 1:
            raise ValueError("stand_hold_episode_probability must lie in [0,1]")
        self._hold_only = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._return_states = None
        if cfg.return_states_path:
            from .standing_states import load_standing_states, FIELDS
            bank = load_standing_states(cfg.return_states_path, self._robot.joint_names, self.step_dt)
            self._return_states = {k: bank[k].to(self.device) for k in FIELDS}
        self._processed_actions = self._robot.data.default_joint_pos.clone()
        self._stand_hold_rear_hip_ids, _ = self._robot.find_joints(
            ["RL_hip_joint", "RR_hip_joint"], preserve_order=True)
        if len(self._stand_hold_rear_hip_ids) != 2:
            raise ValueError("Expected exactly two rear hip joints")
        self.mode = torch.full((self.num_envs,), self.QUAD, dtype=torch.long, device=self.device)
        self._requested_mode = self.mode.clone()
        self._stand_achieved = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._quad_achieved = torch.zeros_like(self._stand_achieved)
        self.pose_blend = torch.zeros(self.num_envs, device=self.device)
        self._ready_steps = torch.zeros_like(self.mode)
        self._quad_ready_steps = torch.zeros_like(self.mode)
        self._hold_steps = torch.zeros_like(self.mode)
        self._hold_pending = torch.zeros_like(self._stand_achieved)
        self._mode_elapsed = torch.zeros_like(self.pose_blend)
        self._mode_time_left = torch.zeros_like(self.pose_blend)
        self._requested_commands = torch.zeros_like(self.commands)
        self._quad_pose = self._robot.data.default_joint_pos.clone()
        self._quad_pose[:, self._hip_ids] = 0.0
        self._quad_pose[:, self._thigh_ids] = 0.7732
        self._quad_pose[:, self._calf_ids] = -1.5
        self._ready_steps_required = math.ceil(cfg.readiness_hold_s / self.step_dt)
        self._hold_steps_required = math.ceil(cfg.stand_hold_eval_s / self.step_dt)
        # Cumulative counters, not averages over completed episodes.
        self._reset_counts = torch.zeros(3, dtype=torch.long, device=self.device)
        self._step_counts = torch.zeros_like(self._reset_counts)
        self._stand_stats = {key: torch.zeros((), dtype=torch.long, device=self.device)
                             for key in ("attempts", "successes", "hold_evaluated", "hold_passed", "hold_censored")}
        for key in ("mode_standup", "mode_walk", "mode_quad", "quad_ready", "stand_ready",
                    "rear_hip_abs_rad", "rear_hip_excess_rad", "stand_hip_alignment_reward_rate"):
            self._metric_sums[key] = torch.zeros(self.num_envs, device=self.device)

    def _refresh_commands(self):
        self.is_standing[:] = (self.mode != self.QUAD).float()
        self.commands[:] = self._requested_commands * (self.mode == self.WALK).unsqueeze(-1)
        if self.cfg.training_profile == "stand_hold":
            self.commands.zero_()

    def set_commands(self, commands):
        super().set_commands(commands)
        self._requested_commands.copy_(self.commands)
        self._refresh_commands()

    def _sample_commands(self, env_ids):
        n = len(env_ids)
        for axis, bounds in enumerate((self.cfg.cmd_lin_vel_x, self.cfg.cmd_lin_vel_y, self.cfg.cmd_yaw)):
            self._requested_commands[env_ids, axis] = torch.empty(n, device=self.device).uniform_(*bounds)
        zero = torch.rand(n, device=self.device) < self.cfg.zero_cmd_prob
        self._requested_commands[env_ids[zero]] = 0.0
        self._command_time_left[env_ids] = torch.empty(n, device=self.device).uniform_(*self.cfg.command_resampling_time)
        self._refresh_commands()

    def _update_pose_blend(self):
        u = (-self._robot.data.projected_gravity_b[:, 0]).clamp(0.0, 1.0)
        t = ((u - self.cfg.pose_blend_upright_start)
             / (self.cfg.pose_blend_upright_end - self.cfg.pose_blend_upright_start)).clamp(0.0, 1.0)
        self.pose_blend[:] = torch.where(self.mode == self.WALK, 1.0, t.square() * (3.0 - 2.0 * t))

    def _close_hold_trials(self, env_ids, failed=None):
        """A reset/mode change before 5 s is censored unless it was a failure."""
        pending = self._hold_pending[env_ids]
        failed = torch.zeros_like(pending) if failed is None else failed
        self._stand_stats["hold_evaluated"] += (pending & failed).sum()
        self._stand_stats["hold_censored"] += (pending & ~failed).sum()
        self._hold_pending[env_ids] = False

    def _readiness(self, *, holding=False):
        data = self._robot.data
        height = data.root_pos_w[:, 2] - self._terrain.env_origins[:, 2]
        contact = self._contacts()
        clean = ~contact[:, self._base_contact_ids].any(-1)
        rear_contact = contact[:, self._rear_foot_contact_ids]
        # Entry needs both rear feet; holding permits weight shifts onto one foot.
        rear_support = rear_contact.any(-1) if holding else rear_contact.all(-1)
        stand = (
            (-data.projected_gravity_b[:, 0] > self.cfg.stand_ready_upright)
            & (height >= self.cfg.stand_ready_height) & clean
            & rear_support
            & ~contact[:, self._front_foot_contact_ids].any(-1)
        )
        quad = (
            (-data.projected_gravity_b[:, 2] > self.cfg.quad_ready_upright)
            & ((height - self.cfg.quad_height).abs() < self.cfg.quad_ready_height_tolerance)
            & contact[:, self._feet_contact_ids].all(-1) & clean
        )
        return stand, quad

    def _enter_mode(self, mode, env_ids):
        self._close_hold_trials(env_ids)
        self.mode[env_ids] = mode
        if self.cfg.gait_enabled:
            self._gait_phase[env_ids] = torch.randint(2, (len(env_ids),), device=self.device) * 0.5
        self._mode_elapsed[env_ids] = 0.0
        self._ready_steps[env_ids] = 0
        self._quad_ready_steps[env_ids] = 0
        self._hold_steps[env_ids] = 0
        self._fall_steps[env_ids] = 0
        self._stand_achieved[env_ids] = mode == self.WALK
        self._quad_achieved[env_ids] = False
        bounds = {self.WALK: self.cfg.walk_dwell_time, self.QUAD: (self.cfg.quad_stop_time_s, self.cfg.quad_stop_time_s),
                  self.STAND_UP: self.cfg.stand_hold_time}[mode]
        self._mode_time_left[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*bounds)
        if mode == self.STAND_UP:
            self._stand_stats["attempts"] += len(env_ids)
            self._hold_only[env_ids] = torch.rand(len(env_ids), device=self.device) < self.cfg.stand_hold_episode_probability
        self._refresh_commands()

    def set_mode(self, mode, env_ids=None):
        """1 rises and holds, 2 walks after readiness, 3 descends and holds."""
        if mode not in (self.STAND_UP, self.WALK, self.QUAD):
            raise ValueError("mode must be 1 (rise), 2 (walk), or 3 (return/hold)")
        if self.cfg.training_profile == "stand_hold" and mode != self.STAND_UP:
            raise ValueError("stand_hold profile only supports mode 1")
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        self._requested_mode[env_ids] = mode
        if mode == self.WALK:
            # Never bypass the sustained readiness check when starting on four feet.
            env_ids = env_ids[self.mode[env_ids] != self.WALK]
            mode = self.STAND_UP
        self._enter_mode(mode, env_ids[self.mode[env_ids] != mode])

    def _get_observations(self):
        obs = super()._get_observations()
        self._update_pose_blend()
        extra = torch.cat([
            torch.nn.functional.one_hot(self.mode - 1, 3).to(self.commands.dtype),
            self.pose_blend.unsqueeze(-1),
        ], dim=-1)
        if self.cfg.gait_enabled:
            # Keep legacy mode indices 48:52; phase is appended at 52:54.
            return {key: torch.cat([value[:, :-2], extra, value[:, -2:]], dim=-1) for key, value in obs.items()}
        return {key: torch.cat([value, extra], dim=-1) for key, value in obs.items()}

    def _pre_physics_step(self, actions):
        self._actions.copy_(actions.clamp(-100.0, 100.0))
        self._refresh_commands()
        self._advance_gait()
        self._compute_mode()
        self._update_pose_blend()
        target = torch.lerp(self._quad_pose, self._robot.data.default_joint_pos, self.pose_blend.unsqueeze(-1))
        self._processed_actions = target + self.cfg.action_scale * self._actions

    def _compute_critic_weights(self):
        return torch.stack([
            torch.ones_like(self.pose_blend), (self.mode == self.WALK).float(),
            torch.full_like(self.pose_blend, self.cfg.safety_weight),
        ], dim=-1)

    def _adapt_reward_terms(self, terms, metrics, contact, height):
        cfg, data, dt = self.cfg, self._robot.data, self.step_dt
        walk = self.mode == self.WALK
        quad = self.mode == self.QUAD
        # Positive tracking scores at command=0 must not leak into rise/descent.
        for key in ("lin_vel_track", "yaw_track", "rear_foot_lift"):
            terms[key] *= walk
        for key in GAIT_REWARD_KEYS:
            if key in terms:
                terms[key] *= walk
        # Front feet are necessary support during rise/descent, not a violation.
        hold = (self.mode == self.STAND_UP) & self._stand_achieved
        terms["front_contact"] *= walk | hold
        hold_motion = (
            data.root_lin_vel_w[:, :2].square().sum(-1) * cfg.quad_linear_motion_scale
            + data.root_ang_vel_w.square().sum(-1) * cfg.quad_angular_motion_scale
        )
        terms["orientation"] += hold * hold_motion * dt
        quad_orientation = torch.exp(-(-1.0 - data.projected_gravity_b[:, 2]).square() / 0.25)
        quad_posture = quad_orientation * cfg.stand_orientation_scale
        quad_posture += (data.joint_pos - self._quad_pose).square().sum(-1) * cfg.quad_pose_scale
        quad_posture += data.root_lin_vel_w[:, :2].square().sum(-1) * cfg.quad_linear_motion_scale
        quad_posture += data.root_ang_vel_w.square().sum(-1) * cfg.quad_angular_motion_scale
        quad_posture += contact[:, self._feet_contact_ids].all(-1) * quad_orientation * cfg.quad_support_scale
        terms["orientation"] = torch.where(quad, quad_posture * dt, terms["orientation"])
        quad_height = (1.0 - torch.exp(-(cfg.quad_height - height).square() / cfg.height_tracking_variance))
        terms["height"] = torch.where(quad, quad_height * cfg.stand_base_height_scale * dt, terms["height"])
        rear_hip_pos = data.joint_pos[:, self._stand_hold_rear_hip_ids]
        hip_reward_rate = torch.zeros_like(height)
        if cfg.training_profile == "stand_hold" or (cfg.training_profile == "modes" and cfg.modes_stand_hip_alignment):
            hip_reward_rate = hip_alignment_reward_rate(
                rear_hip_pos, -data.projected_gravity_b[:, 0], height,
                target=cfg.stand_hold_hip_target, tolerance=cfg.stand_hold_hip_tolerance,
                scale=cfg.stand_hold_hip_scale, upright_range=cfg.stand_hold_hip_upright_range,
                height_range=cfg.stand_hold_hip_height_range,
            ) * (self.mode == self.STAND_UP)
            # Orientation belongs exclusively to the posture critic. Keep the
            # shaping separate in diagnostics, without routing it into safety.
            terms["orientation"] += hip_reward_rate * dt
        stand_ready, quad_ready = self._readiness()
        metrics.update({
            "mode_standup": (self.mode == self.STAND_UP).float(), "mode_walk": walk.float(),
            "mode_quad": quad.float(), "quad_ready": quad_ready.float(), "stand_ready": stand_ready.float(),
            "rear_hip_abs_rad": rear_hip_pos.abs().mean(-1),
            "rear_hip_excess_rad": ((rear_hip_pos - cfg.stand_hold_hip_target).abs()
                                    - cfg.stand_hold_hip_tolerance).clamp_min(0).mean(-1),
            "stand_hip_alignment_reward_rate": hip_reward_rate,
        })

    def _get_dones(self):
        data = self._robot.data
        height = data.root_pos_w[:, 2] - self._terrain.env_origins[:, 2]
        gravity = data.projected_gravity_b
        walk_failed = (-gravity[:, 0] < self.cfg.fail_upright_threshold) | (height < self.cfg.fail_height)
        transition_failed = (
            (height < self.cfg.transition_min_height) | (gravity[:, 1].abs() > self.cfg.transition_max_lateral_gravity)
            | (gravity[:, 2] > 0.5)
        )
        upright_mode = (self.mode == self.WALK) | ((self.mode == self.STAND_UP) & self._stand_achieved)
        bad = torch.where(upright_mode, walk_failed, transition_failed)
        self._fall_steps[:] = torch.where(bad, self._fall_steps + 1, 0)
        timed_out = (self._mode_elapsed >= self.cfg.transition_timeout_s) & (
            ((self.mode == self.STAND_UP) & ~self._stand_achieved)
            | ((self.mode == self.QUAD) & ~self._quad_achieved)
        )
        return (self._fall_steps >= self._fail_steps_required) | timed_out, self.episode_length_buf >= self.max_episode_length - 1

    def _advance_modes(self, active):
        self._mode_elapsed[active] += self.step_dt
        self._update_pose_blend()
        stand_ready, quad_ready = self._readiness()
        rising = (self.mode == self.STAND_UP) & active
        returning = (self.mode == self.QUAD) & active
        self._ready_steps[:] = torch.where(rising & stand_ready, self._ready_steps + 1, 0)
        self._quad_ready_steps[:] = torch.where(returning & quad_ready, self._quad_ready_steps + 1, 0)
        ready = (self._ready_steps >= self._ready_steps_required) & (self.pose_blend >= 1.0)
        quad_stable = self._quad_ready_steps >= self._ready_steps_required
        new_quad = returning & quad_stable & ~self._quad_achieved
        self._quad_achieved[new_quad] = True
        # Count a full second after the first sustained quad readiness interval.
        self._mode_time_left[new_quad] = self.cfg.quad_stop_time_s
        newly_stood = rising & ready & ~self._stand_achieved
        self._stand_stats["successes"] += newly_stood.sum()
        self._hold_pending[newly_stood] = True
        self._hold_steps[newly_stood] = 0
        self._stand_achieved[rising & ready] = True
        # Evaluate the first five seconds after entry, allowing single-foot support.
        hold_ready = self._readiness(holding=True)[0]
        checking = rising & self._hold_pending & ~newly_stood
        hold_failed = checking & ~hold_ready
        self._hold_steps[checking & hold_ready] += 1
        hold_passed = checking & (self._hold_steps >= self._hold_steps_required)
        self._stand_stats["hold_evaluated"] += (hold_failed | hold_passed).sum()
        self._stand_stats["hold_passed"] += hold_passed.sum()
        self._hold_pending[hold_failed | hold_passed] = False
        count_dwell = active & ((self.mode == self.WALK)
                                | (returning & self._quad_achieved & ~new_quad) | (rising & ready))
        self._mode_time_left[count_dwell] -= self.step_dt
        cycling = self.cfg.automatic_mode_cycle and self.cfg.training_profile == "modes"
        if cycling:
            # Training explicitly issues a WALK request only after a stationary hold.
            request_walk = rising & ready & (self._mode_time_left <= 0) & ~self._hold_only
            self._requested_mode[request_walk] = self.WALK
        # A walking step may lift a foot: two-foot contact is only an entry test.
        enter_walk = (rising & ready & (self._requested_mode == self.WALK)).nonzero().flatten()
        self._enter_mode(self.WALK, enter_walk)
        if cycling:
            enter_quad = (active & (self.mode == self.WALK) & (self._mode_time_left <= 0)).nonzero().flatten()
            self._requested_mode[enter_quad] = self.QUAD
            self._enter_mode(self.QUAD, enter_quad)
            enter_stand = (active & (self.mode == self.QUAD) & quad_stable
                           & self._quad_achieved & (self._mode_time_left <= 1e-6)).nonzero().flatten()
            self._requested_mode[enter_stand] = self.STAND_UP
            self._enter_mode(self.STAND_UP, enter_stand)
        self._update_pose_blend()
        self._refresh_commands()

    def _sample_reset_modes(self, count):
        if self.cfg.training_profile == "stand_hold":
            return torch.full((count,), self.STAND_UP, dtype=torch.long, device=self.device)
        if self.cfg.play_start_quad:
            return torch.full((count,), self.QUAD, dtype=torch.long, device=self.device)
        return torch.multinomial(self.commands.new_tensor(self.cfg.reset_mode_probabilities), count, replacement=True) + 1

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        self._close_hold_trials(env_ids, self.reset_terminated[env_ids])
        super()._reset_idx(env_ids)
        starts = self._sample_reset_modes(len(env_ids))
        self._reset_counts += torch.bincount(starts - 1, minlength=3)
        for mode in (self.STAND_UP, self.WALK, self.QUAD):
            ids = env_ids[starts == mode]
            self._enter_mode(mode, ids)
            self._requested_mode[ids] = mode
        # Integrated return starts upright. Manual play always starts on four feet.
        quad_ids = env_ids if self.cfg.play_start_quad else env_ids[starts == self.STAND_UP]
        if len(quad_ids):
            pose = self._robot.data.root_link_pose_w[quad_ids].clone()
            pose[:, 2] = self._terrain.env_origins[quad_ids, 2] + self.cfg.quad_height
            zero = torch.zeros(len(quad_ids), device=self.device)
            pose[:, 3:7] = quat_from_euler_xyz(zero, zero, torch.empty_like(zero).uniform_(-math.pi, math.pi))
            self._robot.write_root_pose_to_sim(pose, quad_ids)
            self._robot.write_joint_state_to_sim(self._quad_pose[quad_ids], torch.zeros_like(self._quad_pose[quad_ids]), env_ids=quad_ids)
            self._robot.set_joint_position_target(self._quad_pose[quad_ids], env_ids=quad_ids)
        if self._return_states is not None and not self.cfg.play_start_quad:
            from .standing_states import seed_delayed_targets
            ids = env_ids[starts == self.QUAD]
            indices = torch.randint(len(self._return_states['root_state']), (len(ids),), device=self.device)
            state = {k: v[indices] for k, v in self._return_states.items()}
            root = state['root_state'].clone()
            root[:, :3] += self._terrain.env_origins[ids]
            if len(ids):
                self._robot.write_root_pose_to_sim(root[:, :7], ids)
                self._robot.write_root_velocity_to_sim(root[:, 7:], ids)
                self._robot.write_joint_state_to_sim(state['joint_pos'], state['joint_vel'], env_ids=ids)
                self._robot.set_joint_position_target(state['joint_target'], env_ids=ids)
                self._processed_actions[ids] = state['joint_target']
                self._actions[ids] = state['actions']
                self.last_actions[ids] = state['actions']
                for actuator in self._robot.actuators.values():
                    seed_delayed_targets(actuator, ids, state['joint_target'][:, actuator.joint_indices])
        self._update_pose_blend()

    def step(self, action):
        action_mode = self.mode.clone()
        _, rewards, terminated, truncated, extras = super().step(action)
        counts = torch.bincount(action_mode - 1, minlength=3)
        self._step_counts += counts
        # Keep the reward and PPO mixture paired with the mode used for this action.
        self._advance_modes(~self.reset_buf)
        self.obs_buf = self._get_observations()
        # Report rollout sample fractions every step; unequal episode lengths do
        # not bias them. Clone totals because the runner keeps these dictionaries.
        log = extras.setdefault("log", {})
        for i in range(3):
            log[f"Samples/step_fraction_mode_{i + 1}"] = counts[i].float() / self.num_envs
            log[f"Samples/steps_mode_{i + 1}"] = self._step_counts[i].clone()
            log[f"Samples/reset_fraction_mode_{i + 1}"] = self._reset_counts[i].float() / self._reset_counts.sum().clamp_min(1)
        for key, value in self._stand_stats.items():
            log[f"Stand/{key}"] = value.clone()
        log["Stand/success_rate"] = self._stand_stats["successes"].float() / self._stand_stats["attempts"].clamp_min(1)
        log["Stand/hold_5s_rate"] = self._stand_stats["hold_passed"].float() / self._stand_stats["hold_evaluated"].clamp_min(1)
        return self.obs_buf, rewards, terminated, truncated, extras
