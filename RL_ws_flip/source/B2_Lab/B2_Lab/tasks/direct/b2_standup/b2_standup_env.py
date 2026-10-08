# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# B2 모드 전환 환경: 4점지지(정지) ↔ 일어서기 ↔ 두발 보행.
#
# 알고리즘(친구 RBQ 멀티크리틱에서 가져옴):
#  - 모드 가중 멀티크리틱: critics=[quad_static, recovery, stand_up, biped_loco, safety].
#    자세(투영중력)와 모드 명령(is_standing)으로 per-env 가중치를 계산해 PPO 에 공급한다.
#       alpha = clamp(-g_z, 0, 1)           # 4족-직립 정도 (배가 아래)
#       beta  = clamp(-g_x, 0, 1) * is_standing  # 2족-직립 정도 (앞이 위)
#       recoverability = clamp(1 - alpha - beta, 0, 1)   # 넘어진 정도
#       up = 1 - recoverability
#       w_quad_static = up*(1-s),  w_recovery = recoverability,
#       w_stand_up = up*s,  w_biped_loco = up*s*beta,  w_safety = const
#    → s=0 이면 4족 정지, s=1 이면 일어서서(beta↑) 두발 보행으로 자연 전환.
#  - 자세 어트랙터 잔차 제어:
#       target = scale*a + alpha*(quad_pose - q) + beta*gain*(stand_pose - q) + q
#    quad_pose=default, stand_pose=뒷다리 지지자세+앞다리 옆구리접기.
#  - 넘어져도 리셋 안 함(recovery critic). timeout 만 리셋.
#  - 두발 보행 명령은 서있는 프레임 기준: forward=body z-vel, lateral=body y-vel, yaw=body x-angvel.

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_from_euler_xyz

from .b2_standup_env_cfg import B2StandupEnvCfg

# critic 순서 (agents cfg 의 list_of_critics 와 반드시 동일)
CRITIC_NAMES = ["quad_static", "recovery", "stand_up", "biped_loco", "safety"]
_FOOT_ORDER = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


class B2StandupEnv(DirectRLEnv):
    cfg: B2StandupEnvCfg

    def __init__(self, cfg: B2StandupEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.critic_names = CRITIC_NAMES
        self.num_critics = len(CRITIC_NAMES)

        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.last_actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)

        # 모드 / 명령
        self.alpha = torch.zeros(self.num_envs, device=self.device)
        self.beta = torch.zeros(self.num_envs, device=self.device)
        self.is_standing = torch.zeros(self.num_envs, device=self.device)
        self.commands = torch.zeros(self.num_envs, 3, device=self.device)  # [vx, vy, wyaw] (standing frame)

        self.prev_stand_phi = torch.zeros(self.num_envs, device=self.device)

        print(f"[B2Standup] body names = {self._robot.data.body_names}")
        print(f"[B2Standup] joint names = {self._robot.data.joint_names}")

        self._feet_body_ids, _ = self._robot.find_bodies(_FOOT_ORDER, preserve_order=True)
        self._feet_contact_ids, _ = self._contact_sensor.find_bodies(_FOOT_ORDER, preserve_order=True)
        self._base_contact_ids, _ = self._contact_sensor.find_bodies(self.cfg.base_contact_bodies)
        self._undesired_contact_ids, _ = self._contact_sensor.find_bodies(self.cfg.undesired_contact_bodies)

        self._front_joint_ids, _ = self._robot.find_joints("F[LR]_.*_joint")
        self._front_joint_ids = torch.tensor(self._front_joint_ids, device=self.device, dtype=torch.long)
        self._rear_joint_ids, _ = self._robot.find_joints("R[LR]_.*_joint")
        self._rear_joint_ids = torch.tensor(self._rear_joint_ids, device=self.device, dtype=torch.long)

        self._hip_ids, _ = self._robot.find_joints(".*_hip_joint")
        self._thigh_ids, _ = self._robot.find_joints(".*_thigh_joint")
        self._calf_ids, _ = self._robot.find_joints(".*_calf_joint")

        # 두발 stand 어트랙터 목표자세: 앞다리 옆구리접기 + 뒷다리 지지자세
        names = self._robot.data.joint_names
        self._stand_target_full = self._robot.data.default_joint_pos[0].clone()  # [J]
        hip_set, thigh_set, calf_set = set(self._hip_ids), set(self._thigh_ids), set(self._calf_ids)
        for j in self._front_joint_ids.tolist():
            nm = names[j]
            if j in hip_set:
                sign = 1.0 if nm.startswith("FL") else -1.0
                self._stand_target_full[j] = sign * self.cfg.front_stand_hip
            elif j in thigh_set:
                self._stand_target_full[j] = self.cfg.front_stand_thigh
            elif j in calf_set:
                self._stand_target_full[j] = self.cfg.front_stand_calf
        for j in self._rear_joint_ids.tolist():
            if j in thigh_set:
                self._stand_target_full[j] = self.cfg.rear_stand_thigh
            elif j in calf_set:
                self._stand_target_full[j] = self.cfg.rear_stand_calf
        print(f"[B2Standup] stand target (full) = {[round(x,3) for x in self._stand_target_full.tolist()]}")

        # safety log-barrier 한계
        self._joint_pos_limits = self._robot.data.joint_pos_limits[0].clone()  # [J, 2]
        self._joint_vel_limits = self._robot.data.joint_vel_limits[0].clone()  # [J]
        self._torque_limits = torch.zeros(self.cfg.action_space, device=self.device)
        self._torque_limits[self._hip_ids] = self.cfg.torque_limit_hip
        self._torque_limits[self._thigh_ids] = self.cfg.torque_limit_thigh
        self._torque_limits[self._calf_ids] = self.cfg.torque_limit_calf

        # episode reward 로깅 (고유 term 1회씩)
        self._reward_terms = [
            "quad_orientation", "quad_base_height", "stand_still",
            "stand_orientation", "stand_pbrs", "stand_base_height", "front_pose",
            "lin_vel_track", "yaw_track",
            "dof_torques", "dof_acc", "action_rate",
            "joint_pos_limit", "joint_vel_limit", "joint_torque_limit",
            "undesired_contact", "base_contact",
        ]
        self._episode_sums = {k: torch.zeros(self.num_envs, device=self.device) for k in self._reward_terms}
        for k in ["alpha", "beta", "recoverability", "is_standing_frac"]:
            self._episode_sums[k] = torch.zeros(self.num_envs, device=self.device)

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene._terrain = self._terrain

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ---------------------------------------------------------------- control
    def _compute_mode(self):
        pg = self._robot.data.projected_gravity_b
        self.alpha = (-pg[:, 2]).clamp(0.0, 1.0)
        self.beta = (-pg[:, 0]).clamp(0.0, 1.0) * self.is_standing

    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clone().clamp(-100.0, 100.0)
        self._compute_mode()

        q = self._robot.data.joint_pos
        default = self._robot.data.default_joint_pos

        quad_target = default
        stand_target = default.clone()
        if self.cfg.use_front_stand_attractor:
            stand_target[:] = self._stand_target_full.unsqueeze(0)
        else:
            # 앞다리 자유 + 뒷다리 지지자세만
            stand_target[:, self._rear_joint_ids] = self._stand_target_full[self._rear_joint_ids]
            stand_target[:, self._front_joint_ids] = q[:, self._front_joint_ids]

        self._processed_actions = (
            self.cfg.action_scale * self._actions
            + self.alpha.unsqueeze(-1) * (quad_target - q)
            + self.beta.unsqueeze(-1) * self.cfg.stand_beta_gain * (stand_target - q)
            + q
        )

    def _apply_action(self):
        self._robot.set_joint_position_target(self._processed_actions)

    # ----------------------------------------------------------- observations
    def _get_observations(self) -> dict:
        # step / reset / play 의 직접 호출에서도 현재 자세와 일치시킨다.
        self._compute_mode()
        n = self.cfg
        ang_vel = n.ang_vel_noise_cfg.func(self._robot.data.root_ang_vel_b, n.ang_vel_noise_cfg) * 0.25
        grav = n.projected_gravity_noise_cfg.func(self._robot.data.projected_gravity_b, n.projected_gravity_noise_cfg)
        dof_pos = (n.joint_pos_noise_cfg.func(self._robot.data.joint_pos, n.joint_pos_noise_cfg)
                   - self._robot.data.default_joint_pos)
        dof_vel = n.joint_vel_noise_cfg.func(self._robot.data.joint_vel, n.joint_vel_noise_cfg) * 0.05
        mode = torch.stack([self.alpha, self.beta, self.is_standing], dim=-1)
        cmd = self.commands

        actor_obs = torch.cat([ang_vel, grav, dof_pos, dof_vel, self.last_actions, mode, cmd], dim=-1)

        net_forces = self._contact_sensor.data.net_forces_w_history
        is_contact = (torch.max(torch.norm(net_forces, dim=-1), dim=1)[0] > 1.0).float()
        feet_contact = is_contact[:, self._feet_contact_ids]
        base_h = self._robot.data.root_pos_w[:, 2].unsqueeze(-1)

        critic_obs = torch.cat(
            [
                self._robot.data.root_ang_vel_b * 0.25,
                self._robot.data.projected_gravity_b,
                self._robot.data.joint_pos - self._robot.data.default_joint_pos,
                self._robot.data.joint_vel * 0.05,
                self.last_actions,
                mode,
                cmd,
                self._robot.data.root_lin_vel_b,
                feet_contact,
                base_h,
            ],
            dim=-1,
        )

        actor_obs = torch.nan_to_num(actor_obs, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-100.0, 100.0)
        critic_obs = torch.nan_to_num(critic_obs, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-100.0, 100.0)
        return {"policy": actor_obs, "critic": critic_obs}

    # --------------------------------------------------------------- barriers
    @staticmethod
    def joint_limit_log_barrier(q, q_min, q_max, margin_ratio=0.1, eps=1e-6):
        joint_range = q_max - q_min
        margin = torch.clamp(joint_range * margin_ratio, min=eps)
        x_low = (q - q_min) / margin
        x_high = (q_max - q) / margin
        low = torch.where(x_low < 1.0, -torch.log(torch.clamp(x_low, min=eps)), torch.zeros_like(x_low))
        high = torch.where(x_high < 1.0, -torch.log(torch.clamp(x_high, min=eps)), torch.zeros_like(x_high))
        return low + high

    # ---------------------------------------------------------------- rewards
    def _get_rewards(self) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        dt = self.step_dt
        pg = self._robot.data.projected_gravity_b
        base_h = self._robot.data.root_pos_w[:, 2]
        v_b = self._robot.data.root_lin_vel_b
        w_b = self._robot.data.root_ang_vel_b

        # --- 공통/4족 자세 ---
        quad_err = (-1.0 - pg[:, 2]) ** 2
        quad_orientation = torch.exp(-quad_err / 0.25)
        quad_height_err = (cfg.target_quad_height - base_h).clamp(min=0.0) ** 2
        quad_base_height = 1.0 - torch.exp(-quad_height_err / 0.1)
        stand_still = torch.sum(torch.square(self._robot.data.joint_pos - self._robot.data.default_joint_pos), dim=1) \
            + torch.sum(torch.square(v_b), dim=1)

        # --- 두발 기립 ---
        stand_err = (-1.0 - pg[:, 0]) ** 2
        stand_orientation = torch.exp(-stand_err / 0.25)
        stand_phi = torch.exp(-stand_err / 0.25)
        stand_pbrs = 0.99 * stand_phi - self.prev_stand_phi
        self.prev_stand_phi[:] = stand_phi.detach()
        stand_height_err = (cfg.target_stand_height - base_h) ** 2
        stand_base_height = 1.0 - torch.exp(-stand_height_err / 0.05)
        front_pose_err = torch.sum(
            torch.square(
                self._robot.data.joint_pos[:, self._front_joint_ids]
                - self._stand_target_full[self._front_joint_ids]
            ), dim=1,
        ) * self.beta

        # --- 두발 보행 (서있는 프레임: forward=body z-vel, lateral=body y-vel, yaw=body x-angvel) ---
        lin_vel_err = (self.commands[:, 0] - v_b[:, 2]) ** 2 + (self.commands[:, 1] - v_b[:, 1]) ** 2
        lin_vel_track = torch.exp(-lin_vel_err / 0.05)
        yaw_err = (self.commands[:, 2] - w_b[:, 0]) ** 2
        yaw_track = torch.exp(-yaw_err / 0.25)

        # --- safety ---
        joint_torques = torch.sum(torch.square(self._robot.data.applied_torque), dim=1)
        joint_accel = torch.sum(torch.square(self._robot.data.joint_acc), dim=1)
        action_rate = torch.sum(torch.square(self._actions - self.last_actions), dim=1)
        jpos_barrier = torch.sum(
            self.joint_limit_log_barrier(
                self._robot.data.joint_pos, self._joint_pos_limits[:, 0], self._joint_pos_limits[:, 1],
                margin_ratio=0.1,
            ), dim=1,
        )
        jvel_barrier = torch.sum(
            self.joint_limit_log_barrier(
                self._robot.data.joint_vel,
                -self._joint_vel_limits, self._joint_vel_limits,
                margin_ratio=0.3,
            ), dim=1,
        )
        jtorque_barrier = torch.sum(
            self.joint_limit_log_barrier(
                self._robot.data.computed_torque, -self._torque_limits, self._torque_limits, margin_ratio=0.1,
            ), dim=1,
        )
        net_forces = self._contact_sensor.data.net_forces_w_history
        is_contact = torch.max(torch.norm(net_forces, dim=-1), dim=1)[0] > 1.0
        undesired_contact = torch.sum(is_contact[:, self._undesired_contact_ids].float(), dim=1)
        base_contact = torch.sum(is_contact[:, self._base_contact_ids].float(), dim=1)

        terms = {
            "quad_orientation": quad_orientation * cfg.quad_orientation_scale * dt,
            "quad_base_height": quad_base_height * cfg.quad_base_height_scale * dt,
            "stand_still": stand_still * cfg.stand_still_scale * dt,
            "stand_orientation": stand_orientation * cfg.stand_orientation_scale * dt,
            "stand_pbrs": stand_pbrs * cfg.stand_pbrs_scale * dt,
            "stand_base_height": stand_base_height * cfg.stand_base_height_scale * dt,
            "front_pose": front_pose_err * cfg.front_stand_pose_scale * dt,
            "lin_vel_track": lin_vel_track * cfg.lin_vel_scale * dt,
            "yaw_track": yaw_track * cfg.yaw_rate_scale * dt,
            "dof_torques": joint_torques * cfg.joint_torque_scale * dt,
            "dof_acc": joint_accel * cfg.joint_accel_scale * dt,
            "action_rate": action_rate * cfg.action_rate_scale * dt,
            "joint_pos_limit": jpos_barrier * cfg.joint_pos_limit_scale * dt,
            "joint_vel_limit": jvel_barrier * cfg.joint_vel_limit_scale * dt,
            "joint_torque_limit": jtorque_barrier * cfg.joint_torque_limit_scale * dt,
            "undesired_contact": undesired_contact * cfg.undesired_contact_scale * dt,
            "base_contact": base_contact * cfg.base_contact_scale * dt,
        }
        for k, v in terms.items():
            self._episode_sums[k] += v

        quad_static_reward = terms["quad_orientation"] + terms["quad_base_height"] + terms["stand_still"]
        recovery_reward = terms["quad_orientation"] + terms["quad_base_height"]
        stand_up_reward = (
            terms["stand_orientation"] + terms["stand_pbrs"] + terms["stand_base_height"] + terms["front_pose"]
        )
        biped_loco_reward = terms["lin_vel_track"] + terms["yaw_track"]
        safety_reward = (
            terms["dof_torques"] + terms["dof_acc"] + terms["action_rate"]
            + terms["joint_pos_limit"] + terms["joint_vel_limit"] + terms["joint_torque_limit"]
            + terms["undesired_contact"] + terms["base_contact"]
        )

        return {
            "quad_static": quad_static_reward,
            "recovery": recovery_reward,
            "stand_up": stand_up_reward,
            "biped_loco": biped_loco_reward,
            "safety": safety_reward,
        }

    def _compute_critic_weights(self) -> torch.Tensor:
        recoverability = (1.0 - self.alpha - self.beta).clamp(0.0, 1.0)
        up = (1.0 - recoverability).clamp(0.0, 1.0)
        s = self.is_standing
        w_quad_static = up * (1.0 - s)
        w_recovery = recoverability
        w_stand_up = up * s
        w_biped_loco = up * s * self.beta
        w_safety = torch.full_like(up, self.cfg.safety_weight)
        # CRITIC_NAMES = [quad_static, recovery, stand_up, biped_loco, safety]
        return torch.stack([w_quad_static, w_recovery, w_stand_up, w_biped_loco, w_safety], dim=-1)

    # ------------------------------------------------------------------ dones
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        if self.cfg.reset_on_fall:
            net_forces = self._contact_sensor.data.net_forces_w_history
            died = torch.any(
                torch.max(torch.norm(net_forces[:, :, self._base_contact_ids], dim=-1), dim=1)[0] > 1.0, dim=1
            )
        else:
            died = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return died, time_out

    # --------------------------------------------------------------- commands
    def _sample_commands(self, env_ids):
        n = len(env_ids)
        standing = self.is_standing[env_ids] > 0.5
        vx = torch.empty(n, device=self.device).uniform_(*self.cfg.cmd_lin_vel_x)
        vy = torch.empty(n, device=self.device).uniform_(*self.cfg.cmd_lin_vel_y)
        wz = torch.empty(n, device=self.device).uniform_(*self.cfg.cmd_yaw)
        cmd = torch.stack([vx, vy, wz], dim=-1)
        # 일부는 제자리(명령 0), 4족 모드는 항상 0
        zero_mask = (torch.rand(n, device=self.device) < self.cfg.zero_cmd_prob) | (~standing)
        cmd[zero_mask] = 0.0
        self.commands[env_ids] = cmd

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if len(env_ids) == self.num_envs:
            self.episode_length_buf[:] = torch.randint_like(
                self.episode_length_buf, high=int(self.max_episode_length)
            )

        self._actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.alpha[env_ids] = 0.0
        self.beta[env_ids] = 0.0

        n = len(env_ids)
        self.is_standing[env_ids] = (torch.rand(n, device=self.device) < self.cfg.is_standing_prob).float()
        self._sample_commands(env_ids)

        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self._robot.data.default_joint_vel[env_ids].clone()
        default_root = self._robot.data.default_root_state[env_ids].clone()
        default_root[:, :3] += self._terrain.env_origins[env_ids]

        # 일부 env 는 넘어진 자세로 스폰(복구 학습)
        fall_mask = torch.rand(n, device=self.device) < self.cfg.fall_reset_prob
        roll = torch.zeros(n, device=self.device)
        pitch = torch.zeros(n, device=self.device)
        yaw = torch.zeros(n, device=self.device).uniform_(-3.14, 3.14)
        if int(fall_mask.sum()) > 0:
            roll[fall_mask] = torch.empty(int(fall_mask.sum()), device=self.device).uniform_(-3.14, 3.14)
            pitch[fall_mask] = torch.empty(int(fall_mask.sum()), device=self.device).uniform_(-3.14, 3.14)
        default_root[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        default_root[fall_mask, 2] += 0.4

        self._robot.write_root_pose_to_sim(default_root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        stand_err = (-1.0 - self._robot.data.projected_gravity_b[env_ids, 0]) ** 2
        self.prev_stand_phi[env_ids] = torch.exp(-stand_err / 0.25).detach()

        extras = dict()
        for key in self._episode_sums.keys():
            extras["Episode_Reward/" + key] = torch.mean(
                self._episode_sums[key][env_ids] / self.max_episode_length_s
            )
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)

    # ------------------------------------------------------------------- step
    def step(self, action: torch.Tensor):
        action = action.to(self.device)
        if getattr(self.cfg, "action_noise_model", None):
            action = self._action_noise_model(action)

        self._pre_physics_step(action)
        # PPO 혼합 가중치는 행동을 선택한 상태 s_t 기준으로 보관한다.
        critic_weights = self._compute_critic_weights().detach().clone()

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

        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones()
        # 보상과 다음 관측은 물리 계산 후 상태 s_{t+1} 을 사용한다.
        self._compute_mode()
        self.reward_dict = self._get_rewards()

        self.extras["critic_weights"] = critic_weights

        recoverability = (1.0 - self.alpha - self.beta).clamp(0.0, 1.0)
        self._episode_sums["alpha"] += self.alpha.detach()
        self._episode_sums["beta"] += self.beta.detach()
        self._episode_sums["recoverability"] += recoverability.detach()
        self._episode_sums["is_standing_frac"] += self.is_standing.detach()

        self.reset_buf[:] = self.reset_terminated | self.reset_time_outs
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self._reset_idx(reset_env_ids)
            if self.sim.has_rtx_sensors() and self.cfg.rerender_on_reset:
                self.sim.render()

        if self.cfg.events and "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.last_actions[:] = self._actions.clone().detach()
        self.obs_buf = self._get_observations()

        if getattr(self.cfg, "observation_noise_model", None):
            self.obs_buf["policy"] = self._observation_noise_model(self.obs_buf["policy"])

        rewards = torch.stack([self.reward_dict[name] for name in self.critic_names], dim=-1)
        return self.obs_buf, rewards, self.reset_terminated, self.reset_time_outs, self.extras
