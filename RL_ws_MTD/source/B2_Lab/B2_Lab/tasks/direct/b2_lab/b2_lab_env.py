from __future__ import annotations
import gymnasium as gym
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.envs.common import VecEnvStepReturn
from isaaclab.sensors import ContactSensor, RayCaster
from .b2_lab_env_cfg import B2LabFlatEnvCfg
import numpy as np
from isaaclab.utils.math import quat_apply_inverse, quat_apply, wrap_to_pi, quat_apply_yaw
import omni.usd
from pxr import UsdGeom, Gf, Sdf
import time


def torch_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(shape, device=device) + lower


class B2LabEnv(DirectRLEnv):
    cfg: B2LabFlatEnvCfg

    def __init__(self, cfg: B2LabFlatEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._parse_cfg(self.cfg)
        self._init_buffers()
        self._prepare_reward_function()
        self._prepare_cost_function()
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self.scene.write_data_to_sim()
        self.sim.forward()
        # if self.cfg.debug_viz:
        #     self._init_goal_viz()

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        self._height_scanner = RayCaster(self.cfg.height_scanner)
        self.scene.sensors["height_scanner"] = self._height_scanner
        # 발 순서 [FL, FR, RL, RR] : find_bodies(".*foot.*") 및 gait/obs 인덱싱과 일치
        self._foot_scanner_fl = RayCaster(self.cfg.foot_scanner_FL)
        self.scene.sensors["foot_scanner_fl"] = self._foot_scanner_fl
        self._foot_scanner_fr = RayCaster(self.cfg.foot_scanner_FR)
        self.scene.sensors["foot_scanner_fr"] = self._foot_scanner_fr
        self._foot_scanner_rl = RayCaster(self.cfg.foot_scanner_RL)
        self.scene.sensors["foot_scanner_rl"] = self._foot_scanner_rl
        self._foot_scanner_rr = RayCaster(self.cfg.foot_scanner_RR)
        self.scene.sensors["foot_scanner_rr"] = self._foot_scanner_rr
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # min_init_terrain_level: IsaacLab TerrainImporter 는 초기 레벨을 [0, max_init] 에서만
        # 샘플한다(하한 0 고정). cfg.terrain.min_init_terrain_level 를 주면 생성 직후
        # terrain_levels 를 [min, max] 범위로 다시 샘플하고 env_origins 를 재계산한다.
        # (예: play 에서 min=max=2 로 모든 로봇을 특정 레벨에 고정). curriculum(terrain_levels
        # 존재) 지형에서만 동작하고 plane 지형엔 영향 없음.
        min_init = getattr(self.cfg.terrain, "min_init_terrain_level", None)
        if min_init is not None and getattr(self._terrain, "terrain_levels", None) is not None:
            num_rows = self._terrain.terrain_origins.shape[0]
            max_init = self.cfg.terrain.max_init_terrain_level
            max_init = (num_rows - 1) if max_init is None else min(max_init, num_rows - 1)
            lo = max(0, min(int(min_init), max_init))
            levels = self._terrain.terrain_levels
            levels[:] = torch.randint(lo, max_init + 1, levels.shape, device=levels.device)
            self._terrain.env_origins[:] = self._terrain.terrain_origins[
                levels, self._terrain.terrain_types
            ]
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)

        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clone()
        self.raw_joint_pos_target = self._action_scale * self._actions + self._robot.data.default_joint_pos

        # 실기 backend와 동일하게 이전에 실제 적용한 목표각을 기준으로 slew를 제한한다.
        # raw action은 관측/action-rate reward에 그대로 남겨 정책 출력의 급변도 별도로 억제한다.
        requested_delta = self.raw_joint_pos_target - self.last_joint_pos_target
        self.requested_joint_target_rate = requested_delta.abs() / self.dt
        max_target_delta = self.cfg.target_slew_rate_limit * self.dt
        applied_delta = torch.clamp(requested_delta, min=-max_target_delta, max=max_target_delta)
        self._processed_actions = self.last_joint_pos_target + applied_delta
        self.joint_pos_target = self._processed_actions.clone()

        # World frame에서 발 위치 가져오기 (이름 기반 foot body id, 순서 [FL,FR,RL,RR])
        self.foot_positions = self._robot.data.body_pos_w[:, self._feet_ids, :]
        # Body frame으로 변환
        base_quat = self._robot.data.root_quat_w  # [num_envs, 4]
        base_pos = self._robot.data.root_pos_w    # [num_envs, 3]
        # 발 위치를 body frame으로 변환 (상대 위치)
        foot_pos_relative = self.foot_positions - base_pos.unsqueeze(1)  # [num_envs, 4, 3]
        # 쿼터니언을 발 개수(4) 축으로 확장해 배치 크기를 맞춤
        base_quat_expanded = base_quat.unsqueeze(1).expand(-1, foot_pos_relative.shape[1], -1).contiguous()
        self.foot_pos_b = quat_apply_inverse(base_quat_expanded, foot_pos_relative)  # [num_envs, 4, 3]
        # 평균 발 위치 및 속도 계산
        self.prev_foot_positions_mean = self.foot_positions_mean.clone()
        self.foot_positions_mean = torch.mean(self.foot_positions, dim=1)  # [num_envs, 3]
        self.foot_velocity_mean = (self.foot_positions_mean - self.prev_foot_positions_mean) / self.dt
        # 각 발의 개별 속도 계산 (optional)
        foot_velocities_w = (self.foot_positions - self.prev_foot_positions) / self.dt  # [num_envs, 4, 3]
        self.foot_velocities_b = quat_apply_inverse(base_quat_expanded, foot_velocities_w)  # [num_envs, 4, 3]
        # 베이스 병진속도를 뺀 '몸통 대비 상대 발속도' (body frame).
        # 몸통이 전진할 때 정상 stance/swing 발이 페널티를 받지 않도록,
        # 발이 몸통 진행방향과 다르게 움직이는 성분만 남긴다.
        self.foot_rel_velocities_b = self.foot_velocities_b - self._robot.data.root_lin_vel_b.unsqueeze(1)  # [num_envs, 4, 3]

        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)

    def _update_foot_contacts(self):
        # 물리 계산 후 갱신. history[0]이 최신이고 [-1]은 가장 오래된 샘플이다.
        data = self._contact_sensor.data
        self.foot_force = data.net_forces_w[:, self._feet_ids_contact, :]
        foot_forces_norm = torch.linalg.vector_norm(
            data.net_forces_w_history[:, :, self._feet_ids_contact], dim=-1
        )
        self.foot_contact_state = foot_forces_norm.amax(dim=1) > 1.0
        self.foot_contact_time = torch.where(
            self.foot_contact_state,
            self.foot_contact_time + self.dt,
            torch.zeros_like(self.foot_contact_time),
        )

    def _post_physics_step(self):
        self.last_last_joint_pos_target[:] = self.last_joint_pos_target[:]
        self.last_joint_pos_target[:] = self.joint_pos_target[:]
        self.last_last_actions[:] = self.last_actions[:]
        self.last_actions[:] = self._actions[:]
        self.prev_foot_positions = self.foot_positions.clone()

    def _apply_action(self):
        self._robot.set_joint_position_target(self._processed_actions, env_ids=self._robot._ALL_INDICES)

    def _update_height_measurements(self):
        # 보상 직전에도 호출한다. 관측/history/보행 위상을 진행시키지 않고 높이만 갱신.
        height_data = (
            self._height_scanner.data.pos_w[:, 2].unsqueeze(1)
            - self._height_scanner.data.ray_hits_w[..., 2]
            - 0.5
        ).clip(-1.0, 1.0)
        self.com_height = torch.mean(height_data, dim=-1, keepdim=True) + 0.5
        foot_scanners = {
            "fl": self._foot_scanner_fl,
            "fr": self._foot_scanner_fr,
            "rl": self._foot_scanner_rl,
            "rr": self._foot_scanner_rr,
        }

        self.footscanner_height_data, self.foot_height_vec = self.compute_foot_height_data(
            foot_scanners=foot_scanners,
            max_clearance=0.55,
            clip_range=(-1.0, 1.0),
        )
        return height_data

    def _get_observations(self) -> dict:
        self._step_contact_targets()
        # 리셋 직후 관측도 새 pose와 ray hit로 계산한다.
        height_data = self._update_height_measurements()
        obs = torch.cat(
            [
                self._robot.data.root_ang_vel_b * 0.25,                       # 3
                self._robot.data.projected_gravity_b,                  # 3
                self._commands * self.commands_scale,                                        # 3
                self._robot.data.joint_pos - self._robot.data.default_joint_pos,  # 12
                self._robot.data.joint_vel * 0.05,                             # 12
                self._actions,                                         # 12
                self.clock_inputs,                                     # 4
                self._mode,                                            # 1 (walk-mode command)
            ],
            dim=-1,
        )  # total = 50

        # 센서 노이즈는 history에 push되기 전에 적용 → CENet/actor가 noisy 입력으로 학습.
        # critic_obs와 CENet의 recon/vel target은 clean 유지 (privileged 정보)
        if self.cfg.add_observation_noise:
            noisy_obs = obs + torch.randn_like(obs) * self.obs_noise_std_vec
        else:
            noisy_obs = obs

        self.obs_history_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None],
            torch.stack([noisy_obs] * self.cfg.num_history_len, dim=1),
            torch.cat(
                [self.obs_history_buf[:, 1:], noisy_obs.unsqueeze(1)],
                dim=1,
            ),
        )
        self.flattened_history_obs = self.obs_history_buf.view(self.num_envs, -1)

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

        self.obs_buf = noisy_obs
        self.critic_obs = torch.cat(
            (
                obs,  # critic은 clean obs 사용
                self._robot.data.root_lin_vel_b * 2.0,
                self.privileged_obs_buf,
                self.foot_height_vec * 5.0,
            ),
            dim=-1,
        )
        # height_data = torch.zeros(self.num_envs, 289, device=self.device)
        # height_data = torch.zeros(self.num_envs, 441, device=self.device)
        observations = {
            "policy": self.actor_obs,
            "critic_obs": self.critic_obs,
            "prop_obs": self.obs_buf,
            "prop_obs_clean": obs,  # CENet recon target용 (denoising 학습)
            "prop_obs_history": self.flattened_history_obs,
            "height_obs": height_data,
            "velocity_estimator_obs": self.flattened_history_obs,
            # critic의 lin_vel 스케일(x2.0)과 통일 — CENet v_hat도 같은 space가 됨
            "velocity_estimator_target": self._robot.data.root_lin_vel_b * 2.0,
            "priv_obs": self.flattened_history_obs,
            "priv_obs_target": self.privileged_obs_buf,
        }

        return observations

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self._max_episode_length - 1
        # base_link+thigh 접촉이 delay(초) 넘게 지속되면 종료 (즉시 종료 X).
        # delay 동안 c6 제약이 위반으로 cost를 누적 → 죽음이 '제약 위반 이후'에 오게 되어
        # constraint가 자살 경로를 벌함(+ ppo_cnet의 death cost bootstrap과 상보).
        body_contact_time = self._contact_sensor.data.current_contact_time[:, self._body_contact_ids]  # [N, nbody]
        died = (body_contact_time > self._body_contact_term_delay).any(dim=1)
        return died, time_out

    def _update_terrain_levels(self, env_ids: torch.Tensor):
        """지령 추종 '품질' 기반으로 terrain level을 올리거나 내린다.

        (구) IsaacLab ``mdp.terrain_levels_vel`` 은 '스폰 원점에서 멀어진 직선 거리'로
        승급/강등을 판정했다. 그러나 이 환경은 저속 지령(lin_vel_x ±0.5)·10s 리샘플 부호반전·
        yaw 지령(±0.5 → 제자리에서 원 그리기) 때문에 '완벽히 추종해도' 원점에서 size/2(=4m)
        만큼 멀어지질 못한다. 그 결과 승급이 거의 안 뜨고 강등만 매 에피소드 발동해서, 추종
        성능과 무관하게 terrain level이 바닥에 핀 고정됐다(velocity tracking은 max인데 level 평균 1).

        대신 '이번 에피소드에서 선속도 지령을 얼마나 잘 따라갔는가'를 competence 지표로 쓴다:
        valid-command(cmd_mag>0.1) step들의 tracking_lin_vel 보상 평균 track_q ∈ [0,1].
        부호반전·yaw 회전과 무관하게 '잘 따라가면 승급'이 되므로 변위 기반의 decoupling이 사라진다.
          - track_q > up_threshold   → 승급 (이 난이도를 충분히 소화 → 더 어렵게)
          - track_q < down_threshold → 강등 (못 따라감/서버림 → 더 쉽게)
          - zero-command만으로 끝난 에피소드(count==0)는 정보가 없어 레벨 유지.
        주의: _reset_idx에서 _ep_track_sum/_ep_track_count가 리셋되기 전에 호출해야 한다."""
        count = self._ep_track_count[env_ids]
        has_cmd = count > 0
        # count==0인 env는 0으로 두되(아래 has_cmd로 막힘) 0-division만 방어.
        track_q = self._ep_track_sum[env_ids] / count.clamp(min=1.0)
        up_thr = getattr(self.cfg, "terrain_curriculum_up_threshold", 0.8)
        down_thr = getattr(self.cfg, "terrain_curriculum_down_threshold", 0.5)
        move_up = has_cmd & (track_q > up_thr)
        move_down = has_cmd & (track_q < down_thr)
        move_down &= ~move_up
        if not self.cfg.terrain_curriculum_randomize_at_max_level:
            # Prevent overflow into Isaac Lab's random-level reassignment.
            # Failed episodes can still move down from the highest level.
            move_up &= self._terrain.terrain_levels[env_ids] < self._terrain.max_terrain_level - 1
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
        self.last_last_actions[env_ids] = 0.
        self.gait_indices[env_ids] = 0
        self.foot_contact_state[env_ids] = False
        self.swing_clearance_hold_steps[env_ids] = 0
        self.swing_clearance_stumbled[env_ids] = False
        self.reward_container.com_shift_guide.reset(env_ids)
        self.reward_container.foot_residual_orientation.reset(env_ids)
        self.reward_container.step_up_guide.reset(env_ids)
        self.prev_foot_positions_mean[env_ids] = 0.0
        self.foot_velocity_mean[env_ids] = 0.0
        self.gait_types[env_ids] = torch.randint(0, 1, (len(env_ids),), device=self.device)
        self.zero_hold_state[env_ids] = False
        # 증류/통합 학습: env 별 walk-mode 무작위. teacher 학습(randomize_mode=False)은 고정 유지.
        if getattr(self.cfg, "randomize_mode", False):
            self._mode[env_ids, 0] = torch.randint(0, 2, (len(env_ids),), device=self.device).float()
        self._resample_commands(env_ids)
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        # 첫 policy step의 기준을 default pose로 맞춰 reset 직후 가짜 slew 위반을 방지한다.
        self.raw_joint_pos_target[env_ids] = joint_pos
        self.requested_joint_target_rate[env_ids] = 0.0
        self._processed_actions[env_ids] = joint_pos
        self.joint_pos_target[env_ids] = joint_pos
        self.last_joint_pos_target[env_ids] = joint_pos
        self.last_last_joint_pos_target[env_ids] = joint_pos
        default_root_state = self._robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # 보상 로깅
        reward_extras = dict()
        reward_extras["Episode_Reward"] = {}
        for key in self.episode_sums.keys():
            reward_extras["Episode_Reward"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.

        # 종료 로깅
        termination_extras = dict()
        n_died = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        n_timeout = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        n_reset = max(env_ids.numel(), 1)
        termination_extras["Episode_Termination/base_contact"] = n_died
        termination_extras["Episode_Termination/time_out"] = n_timeout
        # early-terminate 되는 정도: 이번 리셋 배치에서 (넘어짐 종료 / 전체 종료) 비율 ∈ [0,1].
        # 1에 가까울수록 timeout 못 채우고 일찍 죽는 것(치팅/실패), 0에 가까울수록 오래 버팀.
        termination_extras["Episode_Termination/early_term_rate"] = n_died / n_reset

        # self.extras에 통합
        self.extras["log"] = dict()
        self.extras["log"].update(reward_extras)
        self.extras["log"].update(termination_extras)

        # terrain curriculum 진행도 로깅 (평균 terrain level). plane 지형엔 terrain_levels 없음(방어).
        if getattr(self.cfg, "terrain_curriculum", False) and getattr(self._terrain, "terrain_levels", None) is not None:
            self.extras["log"]["Curriculum/terrain_level"] = torch.mean(self._terrain.terrain_levels.float())

        self._ep_track_sum[env_ids] = 0.0
        self._ep_track_count[env_ids] = 0.0

    def _step_contact_targets(self):
        # gait_prev = self.gait_indices.clone()
        self.gait_indices = torch.remainder(self.gait_indices + self.dt * self.cfg.gait_frequency_hz, 1.0)
        durations = torch.full((self.num_envs, 1), self.cfg.gait_stance_fraction, device=self.device)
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
        self.last_clock_inputs = self.clock_inputs.clone()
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

        # zero_command으로 래치된 발은 index=0(stance 경계, 목표접촉 0.5)이라
        # c5 gait_pattern 비용이 접촉 여부와 무관한 상수(0.5)가 되어 제약이 무력화됨.
        # 정지 시엔 4발 stance를 강제해야 하므로 래치된 발의 목표접촉을 1.0으로 덮어씀.
        self.desired_contact_states = torch.where(
            self.zero_hold_state,
            torch.ones_like(self.desired_contact_states),
            self.desired_contact_states,
        )

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        action = action.to(self.device)
        if self.cfg.action_noise_model:
            action = self._action_noise_model(action)

        self._pre_physics_step(action)
        self.swing_clearance_stumbled.zero_()
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)

            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()

            self.scene.update(dt=self.physics_dt)
            # history 길이(3)보다 decimation(4)이 길어도 첫 서브스텝 충돌을 놓치지 않는다.
            self.reward_container.accumulate_swing_clearance_contact()
            self.reward_container.accumulate_step_up_contact()

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones()
        self.reset_buf = self.reset_terminated | self.reset_time_outs

        self._update_foot_contacts()
        self._update_height_measurements()
        self.compute_reward()
        self.compute_cost()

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

        # observation noise는 _get_observations 내부에서 history push 전에 적용됨
        self.obs_buf = self._get_observations()

        # RSL-RL extras
        if "observations" not in self.extras:
            self.extras.update(self.obs_buf)

        self._post_physics_step()
        return self.obs_buf, self.rew_buf, self.cost_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _parse_cfg(self, cfg):
        # control dt = sim dt × decimation (200Hz × 4 = 50Hz). 하드코딩 대신 유도해
        # sim/decimation 바뀌어도 reward scale(*=dt)·gait·episode length가 자동 정합.
        self.dt = self.cfg.sim.dt * self.cfg.decimation
        # walk_mode=0 → 평지(이쁜) 리워드셋 / 그 외 → 험지 리워드셋.
        # 증류(randomize_mode)에서는 reward 자체를 쓰지 않으므로 어느 쪽이든 무방하다.
        _scales_cls = (self.cfg.rewards.scales_flat
                       if int(getattr(self.cfg, "walk_mode", 1)) == 0
                       else self.cfg.rewards.scales)
        self.reward_scales = self.class_to_dict(_scales_cls)
        self.cost_scales = self.class_to_dict(self.cfg.costs.scales)
        self.command_ranges = self.class_to_dict(self.cfg.commands.ranges)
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
        self._thigh_pitch_joint_ids, _ = self._robot.find_joints(".*_thigh_joint")
        self._calf_knee_joint_ids, _ = self._robot.find_joints(".*_calf_joint")
        self._action_scale = torch.full((self.num_actions,), self.cfg.action_scale, device=self.device)
        self._action_scale[self._hip_roll_joint_ids] *= self.cfg.hip_roll_action_scale_factor

        # 배열 순서를 가정하지 않고 joint name으로 역할별 안전 속도 한계를 구성한다.
        self._dof_vel_safety_limits = torch.full((self.num_actions,), float("nan"), device=self.device)
        self._dof_vel_safety_limits[self._hip_roll_joint_ids] = self.cfg.hip_joint_vel_limit
        self._dof_vel_safety_limits[self._thigh_pitch_joint_ids] = self.cfg.thigh_joint_vel_limit
        self._dof_vel_safety_limits[self._calf_knee_joint_ids] = self.cfg.calf_joint_vel_limit
        if not torch.isfinite(self._dof_vel_safety_limits).all():
            raise RuntimeError("Every action joint must match hip, thigh, or calf for velocity limits.")
        # data.soft_joint_vel_limits는 actuator 모델이 처음 돌기 전(init 시점)엔 전부 0이므로
        # 검증은 actuator 설정값으로 직접 조립한다 (runtime cost는 동일 값이 채워진 data 버퍼 사용).
        nominal_vel_limits = torch.zeros(self.num_actions, device=self.device)
        for actuator in self._robot.actuators.values():
            nominal_vel_limits[actuator.joint_indices] = actuator.velocity_limit[0]
        if torch.any(nominal_vel_limits <= self._dof_vel_safety_limits):
            raise ValueError(
                "Each nominal joint velocity limit must exceed its configured safety limit: "
                f"nominal={nominal_vel_limits.tolist()}, safety={self._dof_vel_safety_limits.tolist()}"
            )

        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        # walk-mode command bit (0=flat/pretty, 1=rough). proprio obs 맨 뒤 1칸.
        # teacher 학습·단일모드 재생: cfg.walk_mode 로 고정. 증류/통합: randomize_mode 로 env별 0/1.
        self._mode = torch.full(
            (self.num_envs, 1), float(int(getattr(self.cfg, "walk_mode", 1))), device=self.device
        )
        self._heading_cmd = torch.zeros(self.num_envs, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self.gait_indices = torch.zeros(self.num_envs, device=self.device)
        self.gait_types = torch.randint(0, 1, (self.num_envs,), device=self.device)
        self.clock_inputs = torch.ones(self.num_envs, 4, device=self.device)
        self.desired_contact_states = torch.ones(self.num_envs, 4, device=self.device)
        self.foot_contact_state = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.bool)  # 발 접촉 상태
        # articulation 과 contact sensor 의 body 순서가 다르므로 인덱스를 분리하고
        # 발 순서를 [FL,FR,RL,RR] 로 명시 고정한다(preserve_order).
        _FOOT_ORDER = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        self._feet_ids, _ = self._robot.find_bodies(_FOOT_ORDER, preserve_order=True)                 # articulation 데이터용(body_pos/vel)
        self._feet_ids_contact, _ = self._contact_sensor.find_bodies(_FOOT_ORDER, preserve_order=True)  # contact 데이터용(net_forces)
        self._base_id, _ = self._contact_sensor.find_bodies("base_link")

        # calf 접촉 → constraint(cost), base_link+thigh 접촉 → termination.
        # find_bodies는 (name_keys, preserve_order) 시그니처라 반드시 '리스트'로 넘겨야 두 패턴이 다 매칭됨
        # (기존 find_bodies("base_link", ".*thigh.*")는 ".*thigh.*"가 preserve_order로 먹혀 base_link만 잡히는 버그였음)
        self._undesired_contact_body_ids, _ = self._contact_sensor.find_bodies([".*calf.*"])
        self._body_contact_ids, _ = self._contact_sensor.find_bodies(["base_link", ".*thigh.*"])

        # calf(undesired_contact) 제약 임계 — 발 대신 닿는 건 허용하되 두 조건 중 하나라도 위반 시 제약:
        #  (1) 순간 힘 상한: 고무 완충이 없으므로 강한 지면반력 생성 금지("걸어두는 정도"만 허용). 튜닝 포인트.
        #      → 정상 보행 시 발 peak GRF보다 낮게 설정(로그의 foot_force 참고해 조정).
        #  (2) 연속 접촉시간 상한: 발처럼 매 보행주기 떼야 함. 1 보행주기(≈1/1.4=0.71s) 넘게 딛으면
        #      작은 힘이라도 제약 → 뒤로 앉아 calf로 받치는 치팅 차단. (termination은 별개로 닿으면 즉시 종료)
        self._calf_impact_force_th = 150.0   # [N] calf 순간(history peak) 힘 상한
        self._calf_contact_time_th = 0.7     # [s] calf 연속 접촉 허용 시간 (≈1 보행주기)

        # base_link+thigh 접촉 = 넘어짐. 닿는 순간 c6 제약 위반(cost)이 되고,
        # 즉시 종료하지 않고 delay(초)만큼 지속되면 종료 → 그 사이 위반 cost가 실제로 쌓여
        # "죽음이 제약 위반 이후에 오도록" 만들어 constraint가 자살 경로를 벌하게 함.
        self._body_contact_force_th = 1.0    # [N] base+thigh 접촉 판정 힘 임계 (c6 위반 트리거)
        self._body_contact_term_delay = 0.1  # [s] 이 시간 이상 지속 접촉하면 종료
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

        # observation noise: 물리 단위 std에 obs scale을 곱해 scaled space 벡터로 변환.
        # cmd(6:9)/actions(33:45)/clock(45:49)은 내부 생성값이라 노이즈 0
        self.obs_noise_std_vec = torch.zeros(self.cfg.num_proprio, device=self.device)
        self.obs_noise_std_vec[0:3] = self.cfg.noise_std.ang_vel * 0.25
        self.obs_noise_std_vec[3:6] = self.cfg.noise_std.gravity
        self.obs_noise_std_vec[9:21] = self.cfg.noise_std.joint_pos
        self.obs_noise_std_vec[21:33] = self.cfg.noise_std.joint_vel * 0.05
        self.rew_buf = torch.zeros(self.num_envs, device=self.device)
        self.rew_buf_pos = torch.zeros(self.num_envs, device=self.device)
        self.rew_buf_neg = torch.zeros(self.num_envs, device=self.device)
        self.cost_buf = torch.zeros(self.num_envs, device=self.device)
        self.obs_buf = {}  # observation 딕셔너리 초기화
        self.com_height = torch.zeros(self.num_envs, 1, device=self.device)

        # 주의: actor_obs는 항상 0 텐서. 값은 안 쓰이지만 obs dict "policy" 키의 shape을
        # runner가 num_actor_obs(=prop+v+z 차원) 결정에 사용하므로 지우면 안 됨.
        # 실제 actor 입력은 runner/alg에서 prop_obs + CENet(v_hat, z_hat)로 직접 조립됨.
        self.actor_obs = torch.zeros(self.num_envs, self.cfg.num_actor_obs, dtype=torch.float, device=self.device, requires_grad=False)
        self.critic_obs = torch.zeros(self.num_envs, self.cfg.num_critic_obs, dtype=torch.float, device=self.device, requires_grad=False)
        self.privileged_obs_buf = torch.zeros(self.num_envs, self.cfg.num_privileged_obs, device=self.device, dtype=torch.float)
        self.obs_history_buf = torch.zeros(self.num_envs, self.cfg.num_history_len, self.cfg.num_proprio, device=self.device, dtype=torch.float)
        self.flattened_history_obs = torch.zeros(self.num_envs, self.cfg.num_history_len * self.cfg.num_proprio, device=self.device, dtype=torch.float)

        self.foot_positions = torch.zeros(self.num_envs, 4, 3, device=self.device)
        self.prev_foot_positions = torch.zeros(self.num_envs, 4, 3, device=self.device)
        self.foot_positions_mean = torch.zeros(self.num_envs, 3, device=self.device)
        self.prev_foot_positions_mean = torch.zeros(self.num_envs, 3, device=self.device)
        self.foot_velocity_mean = torch.zeros(self.num_envs, 3, device=self.device)
        self.foot_pos_b = torch.zeros(self.num_envs, 4, 3, device=self.device) 
        self.foot_velocities_b = torch.zeros(self.num_envs, 4, 3, device=self.device)
        self.foot_rel_velocities_b = torch.zeros(self.num_envs, 4, 3, device=self.device)
        self.raw_joint_pos_target = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.requested_joint_target_rate = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.joint_pos_target = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_joint_pos_target = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_last_joint_pos_target = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)

        self.foot_force = torch.zeros(self.num_envs, 4, 3, device=self.device)
        # 발별이 아닌 로봇별 걸림 기억. 하나의 발이 걸리면 네 발에 공통 적용.
        self.swing_clearance_hold_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.swing_clearance_stumbled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.foot_contact_time = torch.zeros((self.num_envs, 4), device=self.device)
        self.zero_command = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # 제로 커맨드 래치: 발별로 스윙 종료(stance 진입) 이후 1로 고정
        self.zero_hold_state = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)
        # episode tracking accumulators
        self._ep_track_sum = torch.zeros(self.num_envs, device=self.device)      # 누적 점수
        self._ep_track_count = torch.zeros(self.num_envs, device=self.device)    # 누적 스텝 수
        self.footscanner_height_data = torch.zeros(self.num_envs, 4, device=self.device)
        self.foot_height_vec = torch.zeros(self.num_envs, 4 * 25, device=self.device)
        self.commands_scale = torch.tensor([2.0, 2.0, 0.25], device=self.device, requires_grad=False,)

    def class_to_dict(self, obj) -> dict:
        if not hasattr(obj, "__dict__"):
            return obj
        result = {}
        for key in dir(obj):
            if key.startswith("_"):
                continue
            try:
                val = getattr(obj, key)
                if callable(val):
                    continue
                if isinstance(val, list):
                    element = []
                    for item in val:
                        element.append(self.class_to_dict(item))
                elif hasattr(val, "__dict__"):
                    element = self.class_to_dict(val)
                else:
                    element = val
                result[key] = element
            except (AttributeError, TypeError):
                continue
        return result

    def _prepare_reward_function(self):
        from .b2quad_reward import B2quadReward
        reward_containers = {"B2quadReward": B2quadReward}
        container_name = getattr(self.cfg, 'reward_container_name', 'B2quadReward')
        if hasattr(self.cfg, 'rewards') and hasattr(self.cfg.rewards, 'reward_container_name'):
            container_name = self.cfg.rewards.reward_container_name
        self.reward_container = reward_containers[container_name](self)
        self.reward_container.initialize_terrain_posture()

        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            if not hasattr(self.reward_container, '_reward_' + name):
                print(f"Warning: reward {'_reward_' + name} has nonzero coefficient but was not found!")
            else:
                self.reward_names.append(name)
                self.reward_functions.append(getattr(self.reward_container, '_reward_' + name))
        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}
        self.episode_sums["total"] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device,
                                                 requires_grad=False)
        self.episode_sums_eval = {
            name: -1 * torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for name in self.reward_scales.keys()}
        self.episode_sums_eval["total"] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device,
                                                      requires_grad=False)

    def _prepare_cost_function(self):
        from .b2quad_cost import B2quadCost
        cost_containers = {"B2quadCost": B2quadCost}
        self.cost_container = cost_containers[self.cfg.costs.cost_container_name](self)

        for key in list(self.cost_scales.keys()):
            scale = self.cost_scales[key]
            if scale == 0:
                self.cost_scales.pop(key)
        # prepare list of functions
        self.cost_functions = []
        self.cost_names = []
        for name, scale in self.cost_scales.items():
            if not hasattr(self.cost_container, '_cost_' + name):
                print(f"Warning: cost {'_cost_' + name} has nonzero coefficient but was not found!")
            else:
                self.cost_names.append(name)
                self.cost_functions.append(getattr(self.cost_container, '_cost_' + name))
        # cost episode sums
        self.cost_dict = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for name in self.cost_scales.keys()
        }

    def compute_reward(self):
        self.reward_container.update_swing_clearance_hold()
        self.reward_container.update_terrain_posture()
        self.rew_buf[:] = 0.
        self.rew_buf_pos[:] = 0.
        self.rew_buf_neg[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            term = self.reward_functions[i]()
            if name == "tracking_lin_vel":
                cmd_mag = torch.norm(self._commands[:, 0:2], dim=1)
                valid = cmd_mag > 0.1
                self._ep_track_sum += term * valid.float()
                self._ep_track_count += valid.float()
            rew = term * self.reward_scales[name]
            self.rew_buf += rew
            if torch.sum(rew) >= 0:
                self.rew_buf_pos += rew
            elif torch.sum(rew) <= 0:
                self.rew_buf_neg += rew
            self.episode_sums[name] += rew
        self.episode_sums["total"] += self.rew_buf
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self.reward_container._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
        
    def compute_cost(self):
        costs = []
        for i in range(len(self.cost_functions)):
            name = self.cost_names[i]
            cost = self.cost_functions[i]() * self.cost_scales[name]
            self.cost_dict[name] = cost
            costs.append(cost)
        self.cost_buf = torch.stack(costs, dim=-1)

    def _resample_commands(self, env_ids):
        stop_probability = self.cfg.commands.zero_command_probability
        turn_probability = self.cfg.commands.in_place_turn_probability
        if not (stop_probability >= 0.0 and turn_probability >= 0.0 and stop_probability + turn_probability <= 1.0):
            raise ValueError("Stop and in-place turn probabilities must be nonnegative and sum to at most one")
        self._commands[env_ids, 0] = torch_rand_float(
            self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1],(len(env_ids), 1), device=self.device).squeeze(1)

        self._commands[env_ids, 1] = torch_rand_float(
            self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1],(len(env_ids), 1), device=self.device).squeeze(1)

        if self.cfg.commands.heading_command:
            self._heading_cmd[env_ids] = torch_rand_float(
                self.command_ranges["heading"][0], self.command_ranges["heading"][1],(len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self._commands[env_ids, 2] = torch_rand_float(
                self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1],(len(env_ids), 1), device=self.device).squeeze(1)

        # Disjoint categories: 5% stop, 20% in-place yaw, 75% original sampling.
        category = torch.rand(len(env_ids), device=self.device)
        zero_command_mask = category < stop_probability
        if not self.cfg.commands.heading_command and turn_probability > 0.0:
            turn_mask = (category >= stop_probability) & (category < stop_probability + turn_probability)
            turn_ids = env_ids[turn_mask]
            # Uniform over the existing yaw range, excluding the zero-command
            # deadband. Handle one-sided ranges without inventing a direction.
            yaw_min, yaw_max = self.command_ranges["ang_vel_yaw"]
            threshold = self.cfg.commands.zero_command_threshold
            negative_span = max(min(yaw_max, -threshold) - yaw_min, 0.0)
            positive_start = max(yaw_min, threshold)
            positive_span = max(yaw_max - positive_start, 0.0)
            if negative_span + positive_span <= 0.0:
                raise ValueError("In-place turns require a yaw range outside the zero-command deadband")
            sample = torch.rand(len(turn_ids), device=self.device) * (negative_span + positive_span)
            self._commands[turn_ids, :2] = 0.0
            self._commands[turn_ids, 2] = torch.where(
                sample < negative_span, yaw_min + sample, positive_start + (sample - negative_span),
            )

        # 정지 mask 밖에서 우연히 세 command가 모두 threshold 안에 들어오는 경우는
        # x command를 경계값으로 밀어 zero-command 판정에서 제외한다.
        accidental_zero_mask = (~zero_command_mask) & (
            self._commands[env_ids, :3].abs() < self.cfg.commands.zero_command_threshold
        ).all(dim=1)
        accidental_zero_env_ids = env_ids[accidental_zero_mask]
        if len(accidental_zero_env_ids) > 0:
            x_commands = self._commands[accidental_zero_env_ids, 0]
            x_signs = torch.where(x_commands >= 0.0, 1.0, -1.0)
            self._commands[accidental_zero_env_ids, 0] = (
                x_signs * self.cfg.commands.zero_command_threshold
            )

        self._commands[env_ids[zero_command_mask], :3] = 0.0

    def compute_foot_height_data(
        self,
        foot_scanners,          # dict: {"hr","hl","fr","fl"}
        max_clearance=0.45,
        clip_range=(-1.0, 1.0),
    ):
        foot_clearance_list = []     # [N] × 4 (RAW meters)
        foot_height_vec_list = []    # [N, num_rays] × 4 (NORMALIZED)

        for foot_idx, key in enumerate(["fl", "fr", "rl", "rr"]):
            scanner = foot_scanners[key]

            ray_hits_z = scanner.data.ray_hits_w[..., 2]          # [N, num_rays]
            # RayCaster origin은 발보다 0.30 m 위에 있으므로 sensor pos가 아니라
            # articulation의 실제 foot body 중심을 clearance 기준으로 사용한다.
            foot_z = self._robot.data.body_pos_w[
                :, self._feet_ids[foot_idx], 2
            ].unsqueeze(1)                                         # [N, 1]

            valid = torch.isfinite(ray_hits_z)                    # [N, num_rays]

            # ---------- foot_height_vec (normalized) ----------
            # invalid는 "매우 멀다"로 취급해서 clamp(=1) 되게 유지 (기존 로직 유지)
            ground_z = torch.where(valid, ray_hits_z, torch.full_like(ray_hits_z, -1e6))
            clearance_vec = foot_z - ground_z - self.cfg.foot_radius
            clearance_vec_norm = torch.clamp(
                clearance_vec / max_clearance, clip_range[0], clip_range[1]
            )
            foot_height_vec_list.append(clearance_vec_norm)

            # ---------- foot_clearance (raw meters) ----------
            # max를 구할 때 invalid는 -inf로 빼고, 전부 invalid면 0으로 처리(원하시면 max_clearance로 변경 가능)
            ground_z_for_max = ray_hits_z.masked_fill(~valid, -torch.inf)
            ground_z_max = ground_z_for_max.max(dim=1).values     # [N]
            valid_any = valid.any(dim=1)                          # [N]

            clearance_raw = foot_z[:, 0] - ground_z_max - self.cfg.foot_radius
            clearance_raw = torch.where(valid_any, clearance_raw, torch.zeros_like(clearance_raw))
            foot_clearance_list.append(clearance_raw)

        foot_clearance = torch.stack(foot_clearance_list, dim=1)  # [N, 4] raw meters
        foot_height_vec = torch.cat(foot_height_vec_list, dim=1)  # [N, 4*num_rays] normalized

        return foot_clearance, foot_height_vec
