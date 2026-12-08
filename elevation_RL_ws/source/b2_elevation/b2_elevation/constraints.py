"""Per-control-step joint and gait costs for the constrained PPO runner."""

from math import exp

import torch


class Constraints:
    def __init__(self, env):
        self.env = env
        cfg = env.cfg.constraints
        robot = env._robot
        self.speed_start = torch.full_like(robot.data.default_joint_vel[0], torch.nan)
        for pattern, start in cfg.speed_start.items():
            self.speed_start[robot.find_joints(pattern)[0]] = start
        self.speed_limit = torch.full_like(self.speed_start, torch.nan)
        for actuator in robot.actuators.values():
            self.speed_limit[actuator.joint_indices] = actuator.velocity_limit[0]
        if not (self.speed_limit > self.speed_start).all():
            raise ValueError("Every joint needs a speed threshold below its nominal limit")
        self.height_difference = torch.zeros(env.num_envs, device=env.device)
        self.recovery = exp(-env.dt / cfg.support_recovery_tau)
        self.functions = [getattr(self, name) for name in cfg.budgets]

    def compute(self):
        return torch.stack([fn() for fn in self.functions], dim=1)

    def joint_position(self):
        data = self.env._robot.data
        lower, upper = data.joint_pos_limits.unbind(-1)
        # Shrink about the interval midpoint, including for all-negative knee ranges.
        margin = 0.01 * (upper - lower)
        return ((data.joint_pos < lower + margin) | (data.joint_pos > upper - margin)).sum(1)

    def joint_velocity(self):
        excess = (self.env._robot.data.joint_vel.abs() - self.speed_start).clamp_min(0)
        return (excess / (self.speed_limit - self.speed_start)).mean(1)

    def clearance(self):
        env = self.env
        cfg = env.cfg.gait
        phase = env.foot_phase
        mid = 0.5 * (1 + cfg.stance_fraction)
        width = 0.35 * (1 - cfg.stance_fraction)
        distance = (phase - mid).abs()
        target = cfg.swing_height * (1 - distance / width)
        pos = env._robot.data.body_pos_w[:, env._feet_ids]
        height = pos[..., 2] - cfg.foot_radius - env._terrain_map.cell_height(pos[..., :2])
        swing_violation = (distance <= width) & ((height < target) | (height > 0.45))
        stance_violation = (phase < cfg.stance_fraction) & (height > 0.03)
        return (swing_violation | stance_violation).sum(1)

    def gait_pattern(self):
        env = self.env
        cfg = env.cfg.constraints
        z = env._robot.data.body_pos_w[:, env._feet_ids, 2]
        support = (env.foot_force[..., 2] > cfg.contact_force_z) & z.isfinite()
        high = torch.where(support, z, -torch.inf).amax(1)
        low = torch.where(support, z, torch.inf).amin(1)
        self.height_difference = torch.where(support.sum(1) >= 2, high - low,
                                             self.height_difference * self.recovery)
        residual = (self.height_difference - cfg.support_deadband).clamp_min(0)
        history = env._contact_sensor.data.net_forces_w_history
        actual = history[:, :, env._feet_ids_contact, 2].amax(1) > cfg.contact_force_z
        mismatch = torch.where(actual, 1 - env.desired_contact_states, env.desired_contact_states)
        return mismatch.mean(1) * torch.exp(-(residual / cfg.support_sigma).square())
