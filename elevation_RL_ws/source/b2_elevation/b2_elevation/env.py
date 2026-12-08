"""B2 elevation-map locomotion: velocity-command tracking over curriculum terrain."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.envs.common import VecEnvStepReturn
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz

from .constraints import Constraints
from .env_cfg import B2ElevationEnvCfg
from .landing import LandingReward
from .rewards import Rewards
from .scan_model import ScanModel, TerrainMap

FOOT_ORDER = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
OUT_OF_BOUNDS_BUFFER = 3.0  # m from the outer terrain border


def uniform(low, high, shape, device):
    return (high - low) * torch.rand(shape, device=device) + low


class B2ElevationEnv(DirectRLEnv):
    cfg: B2ElevationEnvCfg

    def __init__(self, cfg: B2ElevationEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.dt = self.cfg.sim.dt * self.cfg.decimation  # control period
        self._init_buffers()
        self.constraints = Constraints(self)
        self._prepare_rewards()
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self.scene.write_data_to_sim()
        self.sim.forward()

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        self._height_scanner = RayCaster(self.cfg.height_scanner)
        self.scene.sensors["height_scanner"] = self._height_scanner

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _init_buffers(self):
        n, device = self.num_envs, self.device
        self.num_actions = gym.spaces.flatdim(self.single_action_space)
        self._max_episode_length = np.ceil(self.cfg.episode_length_s / self.dt)

        # actions
        self._actions = torch.zeros(n, self.num_actions, device=device)
        self.last_actions = torch.zeros_like(self._actions)
        self._processed_actions = self._robot.data.default_joint_pos.clone()   # joint position targets
        self.last_joint_targets = self._processed_actions.clone()
        self.last_last_joint_targets = self._processed_actions.clone()
        self._hip_roll_joint_ids, _ = self._robot.find_joints(".*_hip_joint")
        self._action_scale = torch.full((self.num_actions,), self.cfg.action_scale, device=device)
        self._action_scale[self._hip_roll_joint_ids] *= self.cfg.hip_roll_action_scale_factor
        self.last_dof_vel = torch.zeros_like(self._actions)

        # commands [vx, vy, wz] in the body frame
        self._commands = torch.zeros(n, 3, device=device)

        # gait reference
        self._gait_phase = torch.zeros(n, device=device)
        self._phase_offset = torch.tensor(self.cfg.gait.phase_offset, device=device)
        self._stand_latch = torch.zeros(n, 4, dtype=torch.bool, device=device)
        self.foot_phase = torch.zeros(n, 4, device=device)            # 0..1, stance first
        self.clock_inputs = torch.zeros(n, 4, device=device)
        self.desired_contact_states = torch.ones(n, 4, device=device)  # smooth 0..1

        # Body indices. Articulation and contact sensor order bodies differently.
        self._feet_ids, _ = self._robot.find_bodies(FOOT_ORDER, preserve_order=True)
        self._feet_ids_contact, _ = self._contact_sensor.find_bodies(FOOT_ORDER, preserve_order=True)
        self._termination_contact_ids, names = self._contact_sensor.find_bodies(
            self.cfg.termination_contact_bodies, preserve_order=True
        )
        if set(names) != set(self.cfg.termination_contact_bodies):
            raise RuntimeError(f"Missing torso contact bodies: {self.cfg.termination_contact_bodies}; found {names}")
        self._penalised_contact_ids, _ = self._contact_sensor.find_bodies([".*thigh.*", ".*calf.*"])

        # contact state
        self.foot_force = torch.zeros(n, 4, 3, device=device)
        self.foot_contact_state = torch.zeros(n, 4, dtype=torch.bool, device=device)
        self._terminated_base_contact = torch.zeros(n, dtype=torch.bool, device=device)
        self._out_of_bounds = torch.zeros(n, dtype=torch.bool, device=device)

        # Privileged quantities fixed at startup by the randomization events.
        materials = self._robot.root_physx_view.get_material_properties().to(device)  # [N, shapes, 3]
        self.dynamic_fric_coeffs = materials[:, self._foot_shape_ids(), 1]
        self.actuator_stiffness_gains = torch.zeros(n, self.num_actions, device=device)
        self.actuator_damping_gains = torch.zeros(n, self.num_actions, device=device)
        for actuator in self._robot.actuators.values():  # relative deviation from the nominal gains
            ids = actuator.joint_indices
            self.actuator_stiffness_gains[:, ids] = (
                actuator.stiffness / self._robot.data.default_joint_stiffness[:, ids].clamp(min=1e-6) - 1.0
            )
            self.actuator_damping_gains[:, ids] = (
                actuator.damping / self._robot.data.default_joint_damping[:, ids].clamp(min=1e-6) - 1.0
            )

        # observations
        self.base_height = torch.zeros(n, 1, device=device)  # above the mean scanned ground
        self._lin_vel_bias = torch.zeros(n, 3, device=device)
        self.obs_history_buf = torch.zeros(n, self.cfg.num_history_len, self.cfg.num_proprio, device=device)

        # terrain
        rewards = self.cfg.rewards
        self._terrain_map = TerrainMap(self, rewards.feet_edge_width, rewards.feet_edge_height)
        self._scan_model = ScanModel(self, self._terrain_map) if self.cfg.scan.enabled else None
        generator = self.cfg.terrain.terrain_generator if self.cfg.terrain.terrain_type == "generator" else None
        self._landing = None
        if generator is None:
            self.terrain_column_names = None
            self.on_flat = torch.ones(n, dtype=torch.bool, device=device)
            self._terrain_half_extent = None
        else:
            # Same column -> sub-terrain assignment as Isaac Lab's curriculum generator.
            names = list(generator.sub_terrains)
            bounds = np.cumsum([sub.proportion for sub in generator.sub_terrains.values()])
            bounds /= bounds[-1]
            self.terrain_column_names = [
                names[int(np.argmax(col / generator.num_cols + 0.001 < bounds))] for col in range(generator.num_cols)
            ]
            if rewards.scales.tread_landing:
                mesh = RayCaster.meshes[self.cfg.height_scanner.mesh_prim_paths[0]]
                self._landing = LandingReward(mesh, generator, self.terrain_column_names, n, device,
                                              rewards.landing_edge_zero_m, rewards.landing_edge_full_m,
                                              rewards.landing_min_step_height_m)
            flat_columns = torch.tensor([name == "flat" for name in self.terrain_column_names], device=device)
            self.on_flat = flat_columns[self._terrain.terrain_types]  # tile type never changes for an env
            self._terrain_half_extent = torch.tensor(
                [generator.num_rows * generator.size[0], generator.num_cols * generator.size[1]], device=device
            ) / 2 + generator.border_width - OUT_OF_BOUNDS_BUFFER

    def _foot_shape_ids(self):
        """Collision-shape indices of the four feet (shape counts per body vary between USDs)."""
        shapes_per_body = [
            self._robot._physics_sim_view.create_rigid_body_view(path).max_shapes
            for path in self._robot.root_physx_view.link_paths[0]
        ]
        ids = []
        for body_id in self._feet_ids:
            start = sum(shapes_per_body[:body_id])
            ids.extend(range(start, start + shapes_per_body[body_id]))
        return ids

    # ------------------------------------------------------------------- step
    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        self.extras["log"] = {}  # episode metrics are published only on a reset step
        self._pre_physics_step(action.to(self.device))
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        if self._landing is not None:
            self._landing.bonus.zero_()
            walking = self._commands[:, :2].abs().amax(dim=1) >= self.cfg.gait.zero_command_threshold
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)
            if self._landing is not None:
                self._landing.update(self._robot.data.body_pos_w[:, self._feet_ids],
                                     self._contact_sensor.data.net_forces_w[:, self._feet_ids_contact],
                                     walking, self.cfg.gait.foot_radius)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self._refresh_contact_state()
        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones()
        self.reset_buf = self.reset_terminated | self.reset_time_outs
        self._compute_reward()
        self.extras["costs"] = self.constraints.compute()

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self._reset_idx(reset_env_ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
        if self.cfg.events and "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.obs_buf = self._get_observations()

        self.last_actions[:] = self._actions
        self.last_last_joint_targets[:] = self.last_joint_targets
        self.last_joint_targets[:] = self._processed_actions
        self.last_dof_vel[:] = self._robot.data.joint_vel
        return self.obs_buf, self.rew_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clone()
        self._processed_actions = self._action_scale * self._actions + self._robot.data.default_joint_pos

    def _apply_action(self):
        self._robot.set_joint_position_target(self._processed_actions)

    def _refresh_contact_state(self):
        self.foot_force = self._contact_sensor.data.net_forces_w[:, self._feet_ids_contact, :]
        # Any contact during the physics substeps of this control step.
        history = self._contact_sensor.data.net_forces_w_history
        self.foot_contact_state = torch.norm(history[:, :, self._feet_ids_contact], dim=-1).amax(dim=1) > 1.0

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        history = self._contact_sensor.data.net_forces_w_history
        self._terminated_base_contact[:] = (
            torch.norm(history[:, :, self._termination_contact_ids], dim=-1).amax(dim=1) > 1.0
        ).any(dim=1)
        if self._terrain_half_extent is None:
            self._out_of_bounds.zero_()
        else:
            self._out_of_bounds[:] = (self._robot.data.root_pos_w[:, :2].abs() > self._terrain_half_extent).any(dim=1)
        # Leaving the terrain is not a failure; a fall must not be bootstrapped as a timeout.
        time_out = (self.episode_length_buf >= self._max_episode_length - 1) | self._out_of_bounds
        return self._terminated_base_contact.clone(), time_out & ~self._terminated_base_contact

    # ----------------------------------------------------------- observations
    def _get_observations(self) -> dict:
        self._update_commands()
        self._update_gait()
        noise = self.cfg.noise

        def noisy(value, scale):
            return value + (2.0 * torch.rand_like(value) - 1.0) * scale if noise.enabled else value

        robot = self._robot.data
        # Height scan: base height above each scanned ground point, offset and clipped.
        height_scan = (
            self._height_scanner.data.pos_w[:, 2].unsqueeze(1) - self._height_scanner.data.ray_hits_w[..., 2] - 0.5
        ).clip(-1.0, 1.0)                                                   # [N, 187], clean
        self.base_height = torch.mean(height_scan, dim=-1, keepdim=True) + 0.5
        # The policy sees the scan as the elevation map would deliver it; the critic keeps the clean one.
        policy_scan = height_scan if self._scan_model is None else self._scan_model.step()

        proprio = torch.cat(
            [
                noisy(robot.root_ang_vel_b, noise.ang_vel) * 0.25,                           # 3
                noisy(robot.projected_gravity_b, noise.gravity),                             # 3
                self._commands,                                                              # 3
                noisy(robot.joint_pos - robot.default_joint_pos, noise.joint_pos),           # 12
                noisy(robot.joint_vel, noise.joint_vel) * 0.05,                              # 12
                self._actions,                                                               # 12
                self.clock_inputs,                                                           # 4
            ],
            dim=-1,
        )                                                                   # [N, 49]
        lin_vel = robot.root_lin_vel_b
        if noise.enabled:
            lin_vel = noisy(lin_vel, noise.lin_vel) + self._lin_vel_bias
        privileged = torch.cat(
            [
                self.foot_contact_state,            # 4
                self.dynamic_fric_coeffs,           # 4
                self.actuator_stiffness_gains,      # 12
                self.actuator_damping_gains,        # 12
                self.base_height * 5.0,             # 1
            ],
            dim=-1,
        )                                                                   # [N, 33]
        # A new episode starts with the history filled by its first frame.
        self.obs_history_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None],
            torch.stack([proprio] * self.cfg.num_history_len, dim=1),
            torch.cat([self.obs_history_buf[:, 1:], proprio.unsqueeze(1)], dim=1),
        )
        history = self.obs_history_buf.view(self.num_envs, -1)             # [N, 490]

        policy_obs = torch.cat([proprio, policy_scan, lin_vel * 2.0, privileged, history], dim=-1)
        if self._scan_model is None:
            return {"policy": policy_obs, "critic_obs": policy_obs}
        critic_obs = torch.cat([proprio, height_scan, lin_vel * 2.0, privileged, history], dim=-1)
        return {"policy": policy_obs, "critic_obs": critic_obs}

    # --------------------------------------------------------------- commands
    def _update_commands(self):
        interval = int(self.cfg.commands.resampling_time / self.dt)
        self._resample_commands((self.episode_length_buf % interval == 0).nonzero(as_tuple=False).flatten())

    def _resample_commands(self, env_ids):
        if len(env_ids) == 0:
            return
        cfg, shape = self.cfg.commands, (len(env_ids),)
        self._commands[env_ids, 0] = uniform(*cfg.lin_vel_x, shape, self.device)
        self._commands[env_ids, 1] = uniform(*cfg.lin_vel_y, shape, self.device)
        self._commands[env_ids, 2] = uniform(*cfg.ang_vel_z, shape, self.device)
        standing = torch.rand(shape, device=self.device) < cfg.zero_command_probability
        self._commands[env_ids[standing]] = 0.0

    def _update_gait(self):
        """Advance the reference gait: per-foot phase, clock observation and desired contact."""
        cfg = self.cfg.gait
        stance = cfg.stance_fraction
        self._gait_phase = (self._gait_phase + self.dt * cfg.frequency_hz) % 1.0
        phase = (self._gait_phase.unsqueeze(1) + self._phase_offset) % 1.0
        # Zero command: each foot stops at its next touchdown (phase 0) and stays in stance.
        standing = (self._commands.abs() < cfg.zero_command_threshold).all(dim=1, keepdim=True)
        self._stand_latch = standing & (self._stand_latch | (phase < 0.05))
        self.foot_phase = torch.where(self._stand_latch, 0.0, phase)

        # Clock: stance maps to the first half of the sine, swing to the second.
        phase = self.foot_phase
        warped = torch.where(phase < stance, phase * (0.5 / stance), 0.5 + (phase - stance) * (0.5 / (1.0 - stance)))
        self.clock_inputs = torch.sin(2.0 * torch.pi * warped)

        # Desired contact: 1 in stance, 0 in swing, blended over `kappa` at both transitions.
        cdf = torch.distributions.Normal(0.0, cfg.kappa).cdf
        desired = (cdf(phase) * (1.0 - cdf(phase - stance))
                   + cdf(phase - 1.0) * (1.0 - cdf(phase - 1.0 - stance)))
        self.desired_contact_states = torch.where(self._stand_latch, 1.0, desired)

    # ---------------------------------------------------------------- rewards
    def _prepare_rewards(self):
        self.rew_buf = torch.zeros(self.num_envs, device=self.device)
        scales = self.cfg.rewards.scales
        self.reward_scales = {
            name: value * self.dt for name, value in vars(scales).items()
            if not name.startswith("_") and isinstance(value, (int, float)) and value != 0
        }
        rewards = Rewards(self)
        self.reward_functions = {name: getattr(rewards, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {
            name: torch.zeros(self.num_envs, device=self.device) for name in (*self.reward_scales, "total")
        }

    def _compute_reward(self):
        positive = torch.zeros_like(self.rew_buf)
        negative = torch.zeros_like(self.rew_buf)
        for name, reward_fn in self.reward_functions.items():
            reward = reward_fn() * self.reward_scales[name]
            if self.reward_scales[name] > 0:
                positive.add_(reward)
            else:
                negative.add_(reward)
            self.episode_sums[name] += reward
        sigma = self.cfg.rewards.sigma_rew_neg
        self.rew_buf = positive + negative if sigma is None else positive * torch.exp(negative / sigma)
        self.episode_sums["total"] += self.rew_buf

    # ------------------------------------------------------------------ reset
    def _update_terrain_levels(self, env_ids: torch.Tensor):
        """Promote envs that walked off their tile, demote those that covered less than
        half the commanded distance. Call before the root state is overwritten."""
        if self.common_step_counter == 0:  # initial placement, no rollout yet
            return
        env_ids = env_ids[self.episode_length_buf[env_ids] > 0]
        if len(env_ids) == 0:
            return
        distance = torch.norm(
            self._robot.data.root_pos_w[env_ids, :2] - self._terrain.env_origins[env_ids, :2], dim=1
        )
        move_up = distance > self._terrain.cfg.terrain_generator.size[0] / 2
        commanded = torch.norm(self._commands[env_ids, :2], dim=1) * self.cfg.episode_length_s
        move_down = (distance < 0.5 * commanded) & ~move_up
        self._terrain.update_env_origins(env_ids, move_up, move_down)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        on_generated_terrain = self.terrain_column_names is not None
        if self.cfg.terrain_curriculum and on_generated_terrain:
            self._update_terrain_levels(env_ids)

        log = {f"Episode_Reward/{name}": total[env_ids].mean() / self.cfg.episode_length_s
               for name, total in self.episode_sums.items()}
        log["Episode_Termination/base_contact"] = self._terminated_base_contact[env_ids].count_nonzero()
        log["Episode_Termination/out_of_bounds"] = self._out_of_bounds[env_ids].count_nonzero()
        log["Episode_Termination/time_out"] = self.reset_time_outs[env_ids].count_nonzero()
        if on_generated_terrain:
            levels, types = self._terrain.terrain_levels.float(), self._terrain.terrain_types
            log["Curriculum/terrain_level"] = levels.mean()
            for name in dict.fromkeys(self.terrain_column_names):
                columns = [c for c, column_name in enumerate(self.terrain_column_names) if column_name == name]
                mask = torch.isin(types, torch.tensor(columns, device=self.device))
                if mask.any():
                    log[f"Curriculum/terrain_level_{name}"] = levels[mask].mean()
        self.extras["log"] = log

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if len(env_ids) == self.num_envs:
            # Spread the first resets over time instead of resetting every env together.
            m = int(self._max_episode_length)
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, low=max(1, m // 2), high=m)
        for name in ("_actions", "last_actions", "last_dof_vel", "foot_force"):
            getattr(self, name)[env_ids] = 0.0
        self.foot_contact_state[env_ids] = False
        if self._landing is not None:
            self._landing.reset(env_ids)
        self._terminated_base_contact[env_ids] = False
        self._out_of_bounds[env_ids] = False
        for total in self.episode_sums.values():
            total[env_ids] = 0.0
        self.constraints.height_difference[env_ids] = 0.0
        self._gait_phase[env_ids] = 0.0
        self._stand_latch[env_ids] = False
        self._lin_vel_bias[env_ids] = uniform(-1.0, 1.0, (len(env_ids), 3), self.device) * self.cfg.noise.lin_vel_bias
        if self._scan_model is not None:
            self._scan_model.reset(env_ids)
        self._resample_commands(env_ids)

        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        self._processed_actions[env_ids] = joint_pos
        self.last_joint_targets[env_ids] = joint_pos
        self.last_last_joint_targets[env_ids] = joint_pos
        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self._terrain.env_origins[env_ids]
        roll, pitch, _ = euler_xyz_from_quat(root_state[:, 3:7])
        yaw = uniform(*self.cfg.initial_yaw_range, (len(env_ids),), self.device)
        root_state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
