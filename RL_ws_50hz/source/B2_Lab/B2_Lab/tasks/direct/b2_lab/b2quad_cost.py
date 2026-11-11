import torch
import torch.nn.functional as F


class B2quadCost:
    def __init__(self, env):
        self.env = env

    def load_env(self, env):
        self.env = env

    # def _cost_c1com_height(self):
    #     com_height = self.env.com_height.squeeze(-1)  # (num_envs,)
    #     min_height = 0.2
    #     max_height = 0.42
    #     cost = torch.logical_or(com_height < min_height, com_height > max_height)
    #     return cost

    def _cost_c1com_height(self):
        # 발 XY 작업공간 제한 비활성: 계단에서 발 회수/뻗기를 제한하지 않는다.
        # foot workspace (base frame), 순서 [FL, FR, RL, RR]
        # x_min = torch.tensor([0.10, 0.10, -0.60, -0.60], device=self.env.device).view(1, 4)
        # x_max = torch.tensor([0.60, 0.60, -0.10, -0.10], device=self.env.device).view(1, 4)
        # y_min = torch.tensor([0.05, -0.50, 0.05, -0.50], device=self.env.device).view(1, 4)
        # y_max = torch.tensor([0.50, -0.05, 0.50, -0.05], device=self.env.device).view(1, 4)
        # p = self.env.foot_pos_b  # [N, 4, 3] (body frame)
        # violation_xy = (
        #     (p[..., 0] < x_min) | (p[..., 0] > x_max) | (p[..., 1] < y_min) | (p[..., 1] > y_max))
        # feet_violate = violation_xy.any(dim=1)  # [N] bool

        # 2) CoM height constraint (B2 standing ~0.55)
        com_height = self.env.com_height.squeeze(-1)  # [N]
        min_height = 0.35
        max_height = 0.65
        com_violate = (com_height < min_height) | (com_height > max_height)  # [N] bool

        # w_feet = 1.0
        w_com = 0.0
        # cost = w_feet * feet_violate.float() + w_com * com_violate.float()
        cost = w_com * com_violate.float()  # [N] float: 몸통 높이 제한만 유지

        return cost

    def _cost_c2dof_pos(self):
        joint_pos_limits = self.env._robot.data.joint_pos_limits
        scaled_upper_limits = joint_pos_limits[:, :, 1] * 0.98
        scaled_lower_limits = joint_pos_limits[:, :, 0] * 0.98
        upper_violation = (self.env._robot.data.joint_pos > scaled_upper_limits).clip(min=0.0)
        lower_violation = (self.env._robot.data.joint_pos < scaled_lower_limits).clip(min=0.0)

        # dynamic_violation = torch.norm(self.env._commands[:, :3], dim=1) * 0.5  # [num_envs]
        # dynamic_violation = dynamic_violation.unsqueeze(1)  # [num_envs, 1] - broadcasting을 위해
        # # 특정 DOF에 대해서만 동적 기준 적용
        # dof_ids = [4, 5, 6, 7]
        # upper_violation[:, dof_ids] = ((self.env._robot.data.joint_pos[:, dof_ids] > 0.05 ).float().clamp(min=0.))
        # lower_violation[:, dof_ids] = ((self.env._robot.data.joint_pos[:, dof_ids] < -0.05 ).float().clamp(min=0.))

        violations = torch.logical_or(lower_violation, upper_violation)
        violation_count = violations.sum(dim=1)
        cost = violation_count
        return cost

    def _cost_c3dof_vel(self):
        # 역할별 안전 한계 hip/thigh/calf=10/17/10 rad/s부터 연속 비용을 부과한다.
        # actuator nominal limit에서 관절당 cost=1이 되도록 남은 물리 여유폭으로 정규화한다.
        safety_limit = self.env._dof_vel_safety_limits.unsqueeze(0)
        nominal_limit = self.env._robot.data.soft_joint_vel_limits
        normalized_excess = F.relu(
            (self.env._robot.data.joint_vel.abs() - safety_limit) / (nominal_limit - safety_limit)
        )
        return normalized_excess.mean(dim=1)

    def _cost_c4target_slew(self):
        # 50 rad/s hard limit의 90%(45 rad/s)부터 raw 요청 변화율에 연속 비용을 부과한다.
        # 45→0, 50→1(관절당)이 되며 50을 넘은 raw spike도 크기에 비례해 계속 증가한다.
        hard_limit = self.env.cfg.target_slew_rate_limit
        cost_start = hard_limit * self.env.cfg.target_slew_cost_ratio
        normalized_excess = F.relu(
            (self.env.requested_joint_target_rate - cost_start) / (hard_limit - cost_start)
        )
        return normalized_excess.mean(dim=1)

    def _cost_c4foot_clearance(self):
        # clearance 제약은 contact보다 보수적으로: c5/clock이 만드는 스윙(r>0.5)의
        # '중간 0.75 기준 ±35%(=중앙 70%)' 구간에서만 최소높이를 요구한다.
        # 스윙 가장자리(이지·착지)는 발이 낮게 있어야 하므로 최소·stance캡 둘 다 미적용.
        r = self.env.foot_indices                      # [N,4], 0~1
        stance_dur = 0.5                               # c5/clock durations 와 동일 (스윙 = r > 0.5)

        swing_mid = (stance_dur + 1.0) / 2.0           # 0.75  스윙 중간
        swing_half = (1.0 - stance_dur) / 2.0          # 0.25  스윙 반폭
        active_half = 0.70 * swing_half                # 중앙 70% → ±0.175 → [0.575, 0.925]

        dist = (r - swing_mid).abs()
        active_mask = dist <= active_half              # 중앙 70%에서만 최소높이 요구
        phases = torch.clamp(1.0 - dist / active_half, min=0.0)  # 0.75에서 1, 창 경계에서 0

        foot_swing_target = 0.10  # 스윙 중간 최소 clearance(하한). B2 평지 보행 기준 ~0.08~0.12m
        target_clearance = foot_swing_target * phases

        max_clearance_swing = 0.45
        max_clearance_stance = 0.03
        clearance = self.env.footscanner_height_data

        stance_mask = r < stance_dur                   # 진짜 stance만 (스윙 가장자리 제외)
        low_swing_mask = active_mask & (clearance < target_clearance)
        high_swing_mask = active_mask & (clearance > max_clearance_swing)
        high_stance_mask = stance_mask & (clearance > max_clearance_stance)
        clearance_violation_mask = low_swing_mask | high_swing_mask | high_stance_mask
        cost = clearance_violation_mask.float().sum(dim=1)
        return cost

    def _cost_c5gait_pattern(self):
        # desired_contact_states는 이미 smooth([0,1])하게 0.5를 통과함(_step_contact_targets).
        desired = self.env.desired_contact_states  # [num_envs, 4]
        # 월드 +z 지지력만 착지로 인정한다. 수평 라이저 접촉이나 아래로 누르는
        # 힘은 제외하며, 기존 접촉 판정과 같이 센서 이력의 최대값을 사용한다.
        forces_w = self.env._contact_sensor.data.net_forces_w_history
        foot_force_z = forces_w[:, :, self.env._feet_ids_contact, 2].amax(dim=1)
        actual = (foot_force_z > self.env.cfg.costs.gait_contact_force_z_threshold).float()

        # --- [대안] relu deadband 버전 ---
        # 전환 경계(desired≈0.5)에서 penalty=0(deadband). swing↔stance 경계의 애매한 접촉엔 벌 안 줌.
        # 장점: 경계 토글 완화. 단점: 전환 구간 gait 정밀도가 느슨해져 뒤뚱거림 유발 가능.
        # ×2로 per-foot cost를 [0,1] 정규화(desired=0&접촉 또는 desired=1&미접촉에서 1.0).
        # foot_contact_cost = (
        #     actual * torch.relu(0.5 - desired) * 2.0
        #     + (1.0 - actual) * torch.relu(desired - 0.5) * 2.0
        # )
        # cost = foot_contact_cost.sum(dim=1) / 4.0
        # return cost

        # --- [현재] linear blend 버전 ---
        # deadband 없이 desired에 선형 비례. 전환 구간에서도 항상 벌점(desired=0.5면 상수 0.5)이라
        # gait 타이밍을 더 빡세게 강제 → 뒤뚱거림 적을 수 있음(대신 경계 토글엔 취약).
        cost = (desired * (1.0 - actual) + (1.0 - desired) * actual).sum(dim=1) / 4.0
        return cost

    def _cost_c5gait_pattern_foot_residual(self):
        # Reward posture state is refreshed before compute_cost each policy step.
        height_difference = self.env.reward_container.foot_residual_orientation.height_difference
        d = (height_difference - self.env.cfg.rewards.foot_residual_orientation_deadband).clamp_min(0.0)
        attenuation = torch.exp(-(d / self.env.cfg.costs.gait_foot_residual_sigma).square())
        return self._cost_c5gait_pattern() * attenuation

    def _cost_torque_limit(self):
        torque_limit = 90.0

        applied_torques = self.env._robot.data.applied_torque  # [num_envs, num_joints]

        lower_violation = applied_torques < -torque_limit
        upper_violation = applied_torques > torque_limit
        violations = torch.logical_or(lower_violation, upper_violation)
        violation_count = violations.sum(dim=1)
        cost = violation_count / self.env.num_actions  # 16은 joint 개수
        return cost

    def _cost_c6undesired_contact(self):
        # (A) calf(정강이): 발 대신 닿아도 되지만 아래 둘 중 하나면 위반
        #     - impact  : 순간 힘이 상한 초과 → 강한 지면반력(고무 완충 없어 충격/파손). "걸어두는 정도"만 허용.
        #     - too_long: 작은 힘이라도 1 보행주기 넘게 연속 접촉 → 발처럼 안 떼고 받치는 치팅.
        # (B) base_link+thigh: 넘어짐 → 닿는 순간(힘>임계) 즉시 위반.
        #     종료는 delay 후에 오므로, 그 사이 이 위반 cost가 쌓여 죽음이 '제약 위반 이후'가 됨
        #     → constraint가 자살(early terminate)을 벌하게 함.
        net_contact_forces = self.env._contact_sensor.data.net_forces_w_history

        calf_force = torch.max(torch.norm(net_contact_forces[:, :, self.env._undesired_contact_body_ids], dim=-1), dim=1)[0]  # [N, nbody]
        calf_time = self.env._contact_sensor.data.current_contact_time[:, self.env._undesired_contact_body_ids]               # [N, nbody]
        calf_violation = ((calf_force > self.env._calf_impact_force_th) | (calf_time > self.env._calf_contact_time_th)).any(dim=1)

        body_force = torch.max(torch.norm(net_contact_forces[:, :, self.env._body_contact_ids], dim=-1), dim=1)[0]            # [N, nbody]
        body_violation = (body_force > self.env._body_contact_force_th).any(dim=1)

        cost = (calf_violation | body_violation).float()  # [N]
        return cost
