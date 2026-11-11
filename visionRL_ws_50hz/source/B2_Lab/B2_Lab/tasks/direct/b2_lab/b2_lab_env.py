"""B2 parkour environment: waypoint navigation, height scans, and optional depth."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.envs.common import VecEnvStepReturn
from isaaclab.sensors import ContactSensor, RayCaster, TiledCamera
from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi

from .b2_lab_env_cfg import B2LabEnvCfg
from .b2quad_reward import B2Reward


def torch_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(shape, device=device) + lower


class B2LabEnv(DirectRLEnv):
    cfg: B2LabEnvCfg

    def __init__(self, cfg: B2LabEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._parse_cfg()
        self._init_buffers()
        self._prepare_reward_function()
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self.scene.write_data_to_sim()
        self.sim.forward()

    def _setup_scene(self):
        # Register sensors before cloning environments.
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        self._height_scanner = RayCaster(self.cfg.height_scanner)
        self.scene.sensors["height_scanner"] = self._height_scanner
        self._foot_scanner_fl = RayCaster(self.cfg.foot_scanner_FL)
        self.scene.sensors["foot_scanner_fl"] = self._foot_scanner_fl
        self._foot_scanner_fr = RayCaster(self.cfg.foot_scanner_FR)
        self.scene.sensors["foot_scanner_fr"] = self._foot_scanner_fr
        self._foot_scanner_rl = RayCaster(self.cfg.foot_scanner_RL)
        self.scene.sensors["foot_scanner_rl"] = self._foot_scanner_rl
        self._foot_scanner_rr = RayCaster(self.cfg.foot_scanner_RR)
        self.scene.sensors["foot_scanner_rr"] = self._foot_scanner_rr

        # depth camera (parkour student perception); skipped for phase-1 teacher.
        self._has_depth = (
            self.cfg.enable_depth
            and self.cfg.depth_camera is not None
        )
        if self._has_depth:
            self._depth_camera = TiledCamera(self.cfg.depth_camera)
            self.scene.sensors["depth_camera"] = self._depth_camera

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)

        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clone()
        self._processed_actions = self._action_scale * self._actions + self._robot.data.default_joint_pos

        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)

    def _refresh_reward_state(self):
        """Sample current, post-physics state before evaluating EP rewards."""
        self.foot_positions = self._robot.data.body_pos_w[:, self._feet_ids, :]
        self.foot_force = self._contact_sensor.data.net_forces_w[:, self._feet_ids_contact, :]
        contact = torch.norm(self.foot_force, dim=-1) > 2.0
        self.contact_filt = contact | self.last_contacts
        self.last_contacts = contact
        # Keep the existing observation contact threshold; EP's reward contact
        # filter above uses >2 N and the current/previous control steps.
        net_contact_forces = self._contact_sensor.data.net_forces_w_history
        foot_forces_norm = torch.norm(net_contact_forces[:, :, self._feet_ids_contact], dim=-1)  # [num_envs, history_len, 4]
        max_foot_forces, _ = torch.max(foot_forces_norm, dim=1)  # [num_envs, 4] - history에서 최대값
        self.foot_contact_state = max_foot_forces > 1.0

    def _post_physics_step(self):
        self.last_actions[:] = self._actions
        self.last_dof_vel[:] = self._robot.data.joint_vel
        self.last_torques = self._robot.data.applied_torque.clone()

    def _apply_action(self):
        self._robot.set_joint_position_target(self._processed_actions, env_ids=self._robot._ALL_INDICES)

    def _get_observations(self) -> dict:
        self._step_contact_targets()
        height_data = (
            self._height_scanner.data.pos_w[:, 2].unsqueeze(1)
            - self._height_scanner.data.ray_hits_w[..., 2]
            - 0.5
        ).clip(-1.0, 1.0)
        self.com_height = torch.mean(height_data, dim=-1, keepdim=True) + 0.5
        self.foot_height_vec = self._scan_foot_heights()
        self.privileged_obs_buf = torch.cat(
            (
                self.foot_contact_state,           # 4
                self.dynamic_fric_coeffs,           # 4
                self.actuator_stiffness_gains,      # 12
                self.actuator_damping_gains,        # 12
                self.com_height * 5.0,                    # 1
            ),
            dim=-1,
        )

        scandots = height_data
        priv_latent = self.privileged_obs_buf                              # [N, 33]
        priv_explicit = self._robot.data.root_lin_vel_b * 2.0             # [N, 3]

        # Proprioception (49), with [cmd_vel, delta_yaw, delta_next_yaw].
        # The depth backbone
        # predicts (delta_yaw, delta_next_yaw) and overwrites indices [7:9].
        proprio = torch.cat(
            [
                self._robot.data.root_ang_vel_b * 0.25,                    # 3
                self._robot.data.projected_gravity_b,                      # 3
                torch.stack([self.cmd_vel, self.delta_yaw, self.delta_next_yaw], dim=-1),  # 3
                self._robot.data.joint_pos - self._robot.data.default_joint_pos,           # 12
                self._robot.data.joint_vel * 0.05,                         # 12
                self._actions,                                             # 12
                self.clock_inputs,                                         # 4
            ],
            dim=-1,
        )  # [N, 49]

        # Roll the parkour proprio history.
        self.obs_history_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None],
            torch.stack([proprio] * self.cfg.num_history_len, dim=1),
            torch.cat([self.obs_history_buf[:, 1:], proprio.unsqueeze(1)], dim=1),
        )
        history = self.obs_history_buf.view(self.num_envs, -1)     # [N, 490]

        # Extreme-Parkour flat policy observation (696).
        policy_obs = torch.cat([proprio, scandots, priv_explicit, priv_latent, history], dim=-1)

        obs_dict = {"policy": policy_obs, "critic_obs": policy_obs, "prop_obs": proprio}
        if self._has_depth:
            obs_dict["depth"] = self._get_depth_image()
        return obs_dict

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self._max_episode_length - 1
        net_contact_forces = self._contact_sensor.data.net_forces_w_history
        base_contact = torch.any(torch.max(torch.norm(net_contact_forces[:, :, self._base_id], dim=-1), dim=1)[0] > 1.0, dim=1)
        died = base_contact
        self._update_parkour_goals()
        # success: the robot has passed the last waypoint of its course (EP reach-goal cutoff)
        time_out = time_out | (self.cur_goal_idx >= self.num_goals)
        return died, time_out

    def _update_terrain_levels(self, env_ids: torch.Tensor):
        """이번 에피소드 이동거리를 보고 해당 env의 terrain level을 올리거나 내린다.
        (IsaacLab ``mdp.terrain_levels_vel`` 과 동일 로직, direct env용 이식)
        주의: root state를 새 위치로 쓰기 전에(=에피소드 종료 위치일 때) 호출해야 한다."""
        # Initial placement has no completed rollout and must not change difficulty.
        if self.common_step_counter == 0:
            return
        env_ids = env_ids[self.episode_length_buf[env_ids] > 0]
        if len(env_ids) == 0:
            return
        # 스폰 원점에서 실제로 이동한 수평 거리
        distance = torch.norm(
            self._robot.data.root_pos_w[env_ids, :2] - self._terrain.env_origins[env_ids, :2],
            dim=1,
        )
        # Some courses finish before half a tile. A successful completion must
        # promote them rather than trigger the distance-based demotion below.
        completed = (self.cur_goal_idx[env_ids] >= self.num_goals) & ~self.reset_terminated[env_ids]
        move_up = completed | (distance > self._terrain.cfg.terrain_generator.size[0] / 2)
        # 명령대로 갔어야 할 거리의 절반도 못 감 → 강등 (진급 대상은 제외)
        move_down = (
            distance < torch.norm(self._commands[env_ids, :2], dim=1) * self._max_episode_length_s * 0.5
        )
        move_down *= ~move_up
        self._terrain.update_env_origins(env_ids, move_up, move_down)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        # terrain curriculum: root state를 덮어쓰기 전에 레벨 갱신.
        # plane 지형(terrain_generator=None)에서는 절대 실행 안 함(방어).
        if getattr(self.cfg, "terrain_curriculum", False) and self._terrain.cfg.terrain_generator is not None:
            self._update_terrain_levels(env_ids)
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if len(env_ids) == self.num_envs:
            m = int(self._max_episode_length)
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, low=max(1, int(0.5 * m)), high=m)
        self._actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.0
        self.last_torques[env_ids] = 0.0
        self.gait_indices[env_ids] = 0
        self.foot_contact_state[env_ids] = False
        self.last_contacts[env_ids] = False
        self.contact_filt[env_ids] = False
        self.feet_at_edge[env_ids] = False
        self.foot_force[env_ids] = 0.0
        self.zero_hold_state[env_ids] = False
        self._resample_commands(env_ids)
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        default_root_state = self._robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        episode_rewards = {}
        for name, total in self.episode_sums.items():
            episode_rewards[f"rew_{name}"] = total[env_ids].mean() / self.max_episode_length_s
            total[env_ids] = 0.0
        self.extras["log"] = {
            "Episode_Reward": episode_rewards,
            "Episode_Termination/base_contact": self.reset_terminated[env_ids].count_nonzero(),
            "Episode_Termination/time_out": self.reset_time_outs[env_ids].count_nonzero(),
            "Episode_Termination/success": (
                (self.cur_goal_idx[env_ids] >= self.num_goals) & ~self.reset_terminated[env_ids]
            ).count_nonzero(),
        }

        # terrain curriculum 진행도 로깅 (평균 terrain level). plane 지형엔 terrain_levels 없음(방어).
        if getattr(self.cfg, "terrain_curriculum", False) and getattr(self._terrain, "terrain_levels", None) is not None:
            self.extras["log"]["Curriculum/terrain_level"] = torch.mean(self._terrain.terrain_levels.float())

        # Lay out goal waypoints. On the Extreme-Parkour terrain, goals are absolute world
        # positions defined per course tile (placed at the obstacles, zig-zagging laterally);
        # otherwise fall back to a straight forward line from the spawn origin.
        terrain_goals = getattr(self._terrain, "terrain_goals", None)
        if terrain_goals is not None:
            lvl = self._terrain.terrain_levels[env_ids]
            typ = self._terrain.terrain_types[env_ids]
            self.goal_positions[env_ids] = terrain_goals[lvl, typ]         # [k, num_goals, 3] world
            self.env_class[env_ids] = self._terrain.terrain_classes[lvl, typ]
        else:
            origins = self._terrain.env_origins[env_ids]                   # [k, 3]
            self.goal_positions[env_ids] = origins.unsqueeze(1) + self._goal_offsets.unsqueeze(0)
            self.env_class[env_ids] = 17 if self._terrain.cfg.terrain_generator is None else -1
        self.cur_goal_idx[env_ids] = 0
        self.reach_goal_timer[env_ids] = 0.0

    def _step_contact_targets(self):
        self.gait_indices = torch.remainder(self.gait_indices + self.dt * 1.4, 1.0)
        durations = torch.full((self.num_envs, 1), 0.6, device=self.device)
        trott = torch.tensor([0.0, 0.5, 0.5, 0.0], device=self.device).unsqueeze(0)
        gait_offsets = trott
        foot_indices = torch.remainder(self.gait_indices.unsqueeze(1) + gait_offsets, 1.0)
        self.foot_indices = foot_indices.clone()
        self.zero_command = (
            self._commands[:, :3].abs() < self.cfg.commands.zero_command_threshold
        ).all(dim=1)

        mask_zero = self.zero_command.unsqueeze(1)
        foot_at_zero = torch.abs(foot_indices) < 0.05

        self.zero_hold_state = torch.where(
            mask_zero,
            self.zero_hold_state | (mask_zero & foot_at_zero),  # 기존 래치 유지 + 새로운 래치
            torch.zeros_like(self.zero_hold_state)  # zero_command 해제시 모든 래치 초기화
        )

        self.foot_indices = torch.where(
            self.zero_hold_state,
            torch.zeros_like(self.foot_indices),  # foot_indices를 0으로 고정
            self.foot_indices
        )

        # clock inputs (sawtooth normalization)
        remainder = torch.remainder(self.foot_indices, 1.0)
        stance_mask = remainder < durations
        swing_mask = remainder > durations

        clock_inputs = torch.zeros_like(self.foot_indices)
        durations_exp = durations.expand_as(self.foot_indices)
        # stance phase
        clock_inputs[stance_mask] = remainder[stance_mask] * (0.5 / durations_exp[stance_mask])
        # swing phase
        clock_inputs[swing_mask] = 0.5 + (remainder[swing_mask] - durations_exp[swing_mask]) * (
            0.5 / (1.0 - durations_exp[swing_mask])
        )
        self.clock_inputs = torch.sin(2 * np.pi * clock_inputs)

        # smoothing contact pattern
        # stance 구간 [0, durations)를 smoothing한 목표접촉. durations를 반영해야
        # clock_inputs(관측)·desired_contact_states(목표)·swing mask가 같은 duty를 가리킴.
        # durations=0.5면 기존과 동일, 0.6이면 대각쌍 stance가 겹쳐 4점지지 목표가 생김.
        kappa = self.cfg.rewards.kappa_gait_probs
        normal_dist = torch.distributions.normal.Normal(0, kappa)
        r = torch.remainder(self.foot_indices, 1.0)
        smoothing = (normal_dist.cdf(r) * (1.0 - normal_dist.cdf(r - durations))
                     + normal_dist.cdf(r - 1.0) * (1.0 - normal_dist.cdf(r - (1.0 + durations))))
        self.desired_contact_states = smoothing

        self.desired_contact_states = torch.where(
            self.zero_hold_state,
            torch.ones_like(self.desired_contact_states),
            self.desired_contact_states,
        )

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        action = action.to(self.device)
        if self.cfg.action_noise_model:
            action = self._action_noise_model(action)

        self.extras["log"] = {}  # publish episode metrics only on a reset step
        self._pre_physics_step(action)
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)

            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()

            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self._refresh_reward_state()
        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones()
        self.reset_buf = self.reset_terminated | self.reset_time_outs

        self.compute_reward()

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self._reset_idx(reset_env_ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
            # IsaacLab 2.3.2: rerender_on_reset 은 deprecated → num_rerenders_on_reset 사용
            if self.sim.has_rtx_sensors() and self.cfg.num_rerenders_on_reset > 0:
                for _ in range(self.cfg.num_rerenders_on_reset):
                    self.sim.render()

        # apply interval events
        if self.cfg.events:
            if "interval" in self.event_manager.available_modes:
                self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.obs_buf = self._get_observations()

        self._post_physics_step()
        return self.obs_buf, self.rew_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _parse_cfg(self):
        # control dt = sim dt × decimation (200Hz × 4 = 50Hz). 하드코딩 대신 유도해
        # sim/decimation 바뀌어도 reward scale(*=dt)·gait·episode length가 자동 정합.
        self.dt = self.cfg.sim.dt * self.cfg.decimation
        self._max_episode_length_s = self.cfg.episode_length_s
        self._max_episode_length = np.ceil(self._max_episode_length_s / self.dt)

    def _compute_foot_shape_ids(self):
        """각 발(body)의 collision shape 인덱스 목록. USD별 shape 개수 차이에 robust
        (IsaacLab randomize_rigid_body_material 과 동일한 body→shape 매핑 방식)."""
        num_shapes_per_body = []
        for link_path in self._robot.root_physx_view.link_paths[0]:
            link_view = self._robot._physics_sim_view.create_rigid_body_view(link_path)
            num_shapes_per_body.append(link_view.max_shapes)
        shape_ids = []
        for body_id in self._feet_ids:
            start = sum(num_shapes_per_body[:body_id])
            end = start + num_shapes_per_body[body_id]
            shape_ids.extend(range(start, end))
        return shape_ids

    def _init_buffers(self):
        self.num_actions = gym.spaces.flatdim(self.single_action_space)  # B2 : 12
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._hip_roll_joint_ids, _ = self._robot.find_joints(".*_hip_joint")
        self._action_scale = torch.full((self.num_actions,), self.cfg.action_scale, device=self.device)
        self._action_scale[self._hip_roll_joint_ids] *= self.cfg.hip_roll_action_scale_factor
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self.gait_indices = torch.zeros(self.num_envs, device=self.device)
        self.clock_inputs = torch.ones(self.num_envs, 4, device=self.device)
        self.desired_contact_states = torch.ones(self.num_envs, 4, device=self.device)
        self.foot_contact_state = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.bool)  # 발 접촉 상태
        # articulation 과 contact sensor 의 body 순서가 다르므로 인덱스를 분리하고
        # 발 순서를 [FL,FR,RL,RR] 로 명시 고정한다(preserve_order).
        _FOOT_ORDER = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        self._feet_ids, _ = self._robot.find_bodies(_FOOT_ORDER, preserve_order=True)                 # articulation 데이터용(body_pos/vel)
        self._feet_ids_contact, _ = self._contact_sensor.find_bodies(_FOOT_ORDER, preserve_order=True)  # contact 데이터용(net_forces)
        self._base_id, _ = self._contact_sensor.find_bodies("base_link")

        self._undesired_contact_body_ids, _ = self._contact_sensor.find_bodies([".*calf.*"])
        # 발 4개의 collision shape 인덱스를 body→shape 매핑으로 정확히 계산 (USD 마다 shape 개수 상이)
        self._foot_shape_ids = self._compute_foot_shape_ids()
        self.actuator_stiffness_gains = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actuator_damping_gains = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        mat = self._robot.root_physx_view.get_material_properties().to(self.device)  # [N, num_shapes, 3]
        self.dynamic_fric_coeffs = mat[:, self._foot_shape_ids, 1]
        # privileged obs용 gain 편차: 기본값 대비 상대 비율(±0.1 수준)로 저장.
        # actuator 그룹별로 해당 joint 인덱스에만 기록 (그룹이 여러 개여도 안전)
        for actuator in self._robot.actuators.values():
            ids = actuator.joint_indices
            self.actuator_stiffness_gains[:, ids] = (
                actuator.stiffness / self._robot.data.default_joint_stiffness[:, ids].clamp(min=1e-6) - 1.0
            )
            self.actuator_damping_gains[:, ids] = (
                actuator.damping / self._robot.data.default_joint_damping[:, ids].clamp(min=1e-6) - 1.0
            )

        self.rew_buf = torch.zeros(self.num_envs, device=self.device)
        self.obs_buf = {}  # observation 딕셔너리 초기화
        self.com_height = torch.zeros(self.num_envs, 1, device=self.device)

        self.privileged_obs_buf = torch.zeros(self.num_envs, self.cfg.num_privileged_obs, device=self.device, dtype=torch.float)

        self.foot_positions = torch.zeros(self.num_envs, 4, 3, device=self.device)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.last_actions)
        self.last_contacts = torch.zeros_like(self.foot_contact_state)
        self.contact_filt = torch.zeros_like(self.foot_contact_state)

        self.foot_force = torch.zeros(self.num_envs, 4, 3, device=self.device)
        self.zero_command = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.zero_hold_state = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)
        self.foot_height_vec = torch.zeros(self.num_envs, 4 * 25, device=self.device)

        n = self.num_envs
        g = self.cfg.goals
        self.env_class = torch.full((n,), 17, dtype=torch.long, device=self.device)
        # parkour task buffers
        self.cmd_vel = torch.zeros(n, device=self.device)          # commanded forward speed
        self.delta_yaw = torch.zeros(n, device=self.device)
        self.delta_next_yaw = torch.zeros(n, device=self.device)
        # world-frame relative vectors / headings to current and next goal (EP convention)
        self.target_pos_rel = torch.zeros(n, 2, device=self.device)
        self.next_target_pos_rel = torch.zeros(n, 2, device=self.device)
        self.target_yaw = torch.zeros(n, device=self.device)
        self.yaw = torch.zeros(n, device=self.device)
        self.next_target_yaw = torch.zeros(n, device=self.device)
        self.last_torques = torch.zeros(n, self.num_actions, device=self.device)

        # world-space goal waypoints
        self.num_goals = g.num_goals
        self.goal_positions = torch.zeros(n, g.num_goals, 3, device=self.device)
        self.cur_goal_idx = torch.zeros(n, dtype=torch.long, device=self.device)
        # dwell timer: advance only after staying within next_goal_threshold for reach_goal_delay (EP)
        self.reach_goal_timer = torch.zeros(n, device=self.device)
        # forward offsets along +x (world), applied from each env's spawn origin
        self._goal_offsets = torch.zeros(g.num_goals, 3, device=self.device)
        self._goal_offsets[:, 0] = torch.arange(1, g.num_goals + 1, device=self.device) * g.spacing
        # per-foot edge flags (for feet_edge reward)
        self.feet_at_edge = torch.zeros(n, 4, dtype=torch.bool, device=self.device)

        # Proprioception history for RMA adaptation.
        self.obs_history_buf = torch.zeros(
            n, self.cfg.num_history_len, self.cfg.num_proprio, device=self.device
        )

        # Match Go1RoughCfg.asset.penalize_contacts_on: thighs and calves only.
        thigh_ids, _ = self._contact_sensor.find_bodies([".*thigh.*"])
        self._penalised_contact_ids = list(thigh_ids) + list(self._undesired_contact_body_ids)


    def _prepare_reward_function(self):
        self.reward_container = B2Reward(self)
        scales = self.cfg.rewards.scales
        self.reward_scales = {
            name: getattr(scales, name) * self.dt
            for name in dir(scales)
            if not name.startswith("_") and isinstance(getattr(scales, name), (int, float))
            and getattr(scales, name) != 0
        }
        self.reward_functions = {
            name: getattr(self.reward_container, f"_reward_{name}")
            for name in self.reward_scales if name != "termination"
        }
        self.episode_sums = {
            name: torch.zeros(self.num_envs, device=self.device)
            for name in (*self.reward_scales, "total")
        }

    def compute_reward(self):
        self.rew_buf.zero_()
        for name, reward_fn in self.reward_functions.items():
            reward = reward_fn() * self.reward_scales[name]
            self.rew_buf += reward
            self.episode_sums[name] += reward
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf.clamp_(min=0.0)
        # EP adds any explicitly configured termination term after clipping.
        if "termination" in self.reward_scales:
            reward = self.reward_container._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += reward
            self.episode_sums["termination"] += reward
        self.episode_sums["total"] += self.rew_buf

    def _resample_commands(self, env_ids):
        # Goals are position-based (set on reset); here we only resample the
        # commanded forward speed and keep the base velocity command consistent
        # so the gait clock / zero-command logic behaves.
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        rng = self.cfg.commands
        self.cmd_vel[env_ids] = torch_rand_float(
            rng.speed_range[0], rng.speed_range[1], (n, 1), device=self.device
        ).squeeze(1)
        self._commands[env_ids, 0] = self.cmd_vel[env_ids]
        self._commands[env_ids, 1] = 0.0
        self._commands[env_ids, 2] = 0.0

    def _scan_foot_heights(self):
        """Normalized per-ray foot clearance, in FL/FR/RL/RR order."""
        heights = []
        scanners = (self._foot_scanner_fl, self._foot_scanner_fr, self._foot_scanner_rl, self._foot_scanner_rr)
        for foot_idx, scanner in enumerate(scanners):
            ray_z = scanner.data.ray_hits_w[..., 2]
            # Missing ray hits represent distant ground and clip to +1.
            ground_z = torch.where(torch.isfinite(ray_z), ray_z, torch.full_like(ray_z, -1e6))
            foot_z = self._robot.data.body_pos_w[:, self._feet_ids[foot_idx], 2].unsqueeze(1)
            heights.append(((foot_z - ground_z - self.cfg.foot_radius) / 0.55).clamp(-1.0, 1.0))
        return torch.cat(heights, dim=1)

    def _base_yaw(self):
        _, _, yaw = euler_xyz_from_quat(self._robot.data.root_quat_w)
        return wrap_to_pi(yaw)

    def _cur_goal(self, idx):
        return self.goal_positions[torch.arange(self.num_envs, device=self.device), idx]

    def _update_parkour_goals(self):
        """Extreme-Parkour goal/heading update: dwell-timer advance + world-frame headings."""
        base_pos = self._robot.data.root_pos_w[:, :2]
        base_yaw = self._base_yaw()
        self.yaw = base_yaw

        # advance to the next goal once the robot has dwelt near this one long enough
        next_flag = self.reach_goal_timer > self.cfg.goals.reach_goal_delay / self.dt
        self.cur_goal_idx[next_flag] += 1
        self.reach_goal_timer[next_flag] = 0.0

        cur_idx = torch.clamp(self.cur_goal_idx, max=self.num_goals - 1)
        cur_goal = self._cur_goal(cur_idx)[:, :2]                            # [N,2] world xy
        reached = torch.norm(base_pos - cur_goal, dim=1) < self.cfg.goals.next_goal_threshold
        self.reach_goal_timer[reached] += 1.0

        next_goal = self._cur_goal(torch.clamp(self.cur_goal_idx + 1, max=self.num_goals - 1))[:, :2]

        # world-frame relative vectors -> absolute target heading -> base-relative delta (EP)
        self.target_pos_rel = cur_goal - base_pos
        self.next_target_pos_rel = next_goal - base_pos

        tgt = self.target_pos_rel / (torch.norm(self.target_pos_rel, dim=-1, keepdim=True) + 1e-5)
        self.target_yaw = torch.atan2(tgt[:, 1], tgt[:, 0])
        self.delta_yaw = wrap_to_pi(self.target_yaw - base_yaw)

        ntgt = self.next_target_pos_rel / (torch.norm(self.next_target_pos_rel, dim=-1, keepdim=True) + 1e-5)
        self.next_target_yaw = torch.atan2(ntgt[:, 1], ntgt[:, 0])
        self.delta_next_yaw = wrap_to_pi(self.next_target_yaw - base_yaw)

        self._update_feet_at_edge()

    def _update_feet_at_edge(self):
        # EP looks up the mesh converter's x-edge mask at the actual foot xy.
        edge_mask = getattr(self._terrain, "x_edge_mask", None)
        if edge_mask is None:
            self.feet_at_edge.zero_()
            return
        pixels = ((self.foot_positions[:, :, :2] + self._terrain.heightfield_border_size)
                  / self._terrain.heightfield_horizontal_scale).round().long()
        pixels[..., 0].clamp_(0, edge_mask.shape[0] - 1)
        pixels[..., 1].clamp_(0, edge_mask.shape[1] - 1)
        self.feet_at_edge = self.contact_filt & edge_mask[pixels[..., 0], pixels[..., 1]]

    def _get_depth_image(self):
        near, far = self.cfg.depth_near, self.cfg.depth_far
        out = self._depth_camera.data.output
        depth = out.get("distance_to_image_plane", None) if hasattr(out, "get") else out["distance_to_image_plane"]
        if depth is None:
            # camera not rendered yet (e.g. very first observation) -> return far plane
            return torch.ones(self.num_envs, self.cfg.depth_height, self.cfg.depth_width, device=self.device)
        if depth.dim() == 4:
            depth = depth.squeeze(-1)
        depth = torch.nan_to_num(depth, nan=far, posinf=far, neginf=far)
        depth = depth.clamp(near, far)
        depth = (depth - near) / (far - near)   # normalize to [0, 1]
        return depth
