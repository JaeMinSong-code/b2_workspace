"""Reward terms. Each `_reward_<name>` is weighted by `cfg.rewards.scales.<name>`."""

import torch


class Rewards:
    def __init__(self, env):
        self.env = env

    # ---- command tracking ---------------------------------------------------
    def _reward_tracking_lin_vel(self):
        error = torch.sum(
            torch.square(self.env._commands[:, :2] - self.env._robot.data.root_lin_vel_b[:, :2]), dim=1
        )
        return torch.exp(-error / self.env.cfg.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        error = torch.square(self.env._commands[:, 2] - self.env._robot.data.root_ang_vel_b[:, 2])
        return torch.exp(-error / self.env.cfg.rewards.tracking_sigma)

    # ---- base regularization ------------------------------------------------
    def _reward_lin_vel_z(self):
        # Halved off the flat tiles, where vertical motion is part of the task.
        reward = torch.square(self.env._robot.data.root_lin_vel_b[:, 2])
        return torch.where(self.env.on_flat, reward, 0.5 * reward)

    def _reward_base_height(self):
        # Squared error of the body height above the ground it stands over: base z minus the
        # mean of the clean height scan (1.6 x 1.0 m under the body), never a world height.
        scanner = self.env._height_scanner.data
        ground = scanner.ray_hits_w[..., 2]
        height = (scanner.pos_w[:, 2].unsqueeze(1) - ground).clip(-0.5, 1.5).mean(dim=1)
        return torch.square(height - self.env.cfg.rewards.base_height_target)

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.env._robot.data.root_ang_vel_b[:, :2]), dim=1)

    def _reward_orientation(self):
        # Flat tiles only: the body is allowed to pitch on stairs.
        reward = torch.sum(torch.square(self.env._robot.data.projected_gravity_b[:, :2]), dim=1)
        return reward * self.env.on_flat

    # ---- joint / actuation regularization -----------------------------------
    def _reward_dof_acc(self):
        velocity_delta = (self.env.last_dof_vel - self.env._robot.data.joint_vel) / self.env.dt
        return torch.sum(torch.square(velocity_delta), dim=1)

    def _reward_torques(self):
        return torch.sum(torch.square(self.env._robot.data.applied_torque), dim=1)

    def _reward_dof_vel(self):
        return torch.sum(torch.square(self.env._robot.data.joint_vel), dim=1)


    def _reward_action_rate(self):
        return torch.sum(torch.square(self.env.last_actions - self.env._actions), dim=1)

    def _reward_action_smoothness_1(self):
        # First difference of the joint position targets; skipped on the first step of an episode.
        diff = torch.square(self.env._processed_actions - self.env.last_joint_targets)
        return torch.sum(diff, dim=1) * (self.env.episode_length_buf > 1)

    def _reward_action_smoothness_2(self):
        # Second difference of the joint position targets; skipped on the first two steps.
        diff = torch.square(self.env._processed_actions - 2.0 * self.env.last_joint_targets
                            + self.env.last_last_joint_targets)
        return torch.sum(diff, dim=1) * (self.env.episode_length_buf > 2)

    def _reward_hip_pos(self):
        hip_ids = self.env._hip_roll_joint_ids
        cur = self.env._robot.data.joint_pos[:, hip_ids]
        default = self.env._robot.data.default_joint_pos[:, hip_ids]
        return torch.sum(torch.square(cur - default), dim=1)

    def _reward_dof_error(self):
        cur = self.env._robot.data.joint_pos
        default = self.env._robot.data.default_joint_pos
        return torch.sum(torch.square(cur - default), dim=1)

    # ---- contact penalties --------------------------------------------------
    def _reward_collision(self):
        # Thigh/calf contacts; torso contact terminates the episode instead.
        forces = self.env._contact_sensor.data.net_forces_w[:, self.env._penalised_contact_ids]
        return torch.sum((torch.norm(forces, dim=-1) > 0.1).float(), dim=1)

    def _reward_feet_slip(self):
        # Horizontal foot speed (squared) while the foot is in contact.
        speed = torch.norm(self.env._robot.data.body_lin_vel_w[:, self.env._feet_ids, :2], dim=-1)
        return torch.sum(self.env.foot_contact_state * speed.square(), dim=1)

    # Foot velocity close to the ground, in world axes (RL_ws_50hz `contact_vel`, as two terms).
    def _foot_ground_state(self):
        """Sole clearance above the highest ground around each foot [N, 4] and foot velocity [N, 4, 3]."""
        data, feet = self.env._robot.data, self.env._feet_ids
        pos = data.body_pos_w[:, feet]
        ground = self.env._terrain_map.foot_patch_height(pos[..., :2])
        clearance = (pos[..., 2] - self.env.cfg.gait.foot_radius - ground).clamp_min(0.0)
        return clearance, data.body_lin_vel_w[:, feet]

    def _reward_low_foot_xy_speed(self):
        # Lift-off: a foot that is rising must gain height before it moves sideways, or it runs
        # into the riser. Not applied to a descending foot; with both directions penalised the
        # policy bought time for the horizontal travel by slamming the foot down.
        clearance, velocity = self._foot_ground_state()
        weight = torch.exp(-(clearance / self.env.cfg.rewards.low_foot_xy_sigma).square())
        cost = weight * torch.linalg.vector_norm(velocity[..., :2], dim=-1) * (velocity[..., 2] > 0.0)
        return cost.mean(dim=1) + 0.5 * cost.amax(dim=1)

    def _reward_low_foot_down_speed(self):
        # Touchdown: squared downward foot speed just above the ground [m^2/s^2]. Rising speed is free.
        # Squared on purpose: weight x speed integrates over one touchdown to the same value
        # (the integral of the weight over height) however fast the foot comes down, so a
        # linear cost cannot be reduced by landing softly. Squared, it scales with landing speed.
        clearance, velocity = self._foot_ground_state()
        weight = torch.exp(-(clearance / self.env.cfg.rewards.low_foot_down_sigma).square())
        cost = weight * torch.relu(-velocity[..., 2]).square()
        valid = (self.env.episode_length_buf > 1) & ~self.env.reset_buf.bool()
        return (cost.mean(dim=1) + 0.5 * cost.amax(dim=1)) * valid


    def _reward_tread_landing(self):
        if self.env._landing is None:
            return torch.zeros_like(self.env.rew_buf)
        # Reward scales are multiplied by dt; a touchdown is a discrete event.
        return self.env._landing.bonus.sum(dim=1) * (~self.env.reset_buf.bool()) / self.env.dt

    def _reward_feet_edge(self):
        # Feet standing within cfg.rewards.feet_edge_width of a step edge. The map places
        # edges several centimetres off, so footholds must keep clear of them.
        foot_xy = self.env._robot.data.body_pos_w[:, self.env._feet_ids, :2]
        at_edge = self.env._terrain_map.at_edge(foot_xy) & self.env.foot_contact_state
        return torch.sum(at_edge.float(), dim=1)
