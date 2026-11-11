"""Extreme Parkour reward equations with Isaac Lab state access for B2.

Reference: chengxuxin/extreme-parkour, commit d2ffe27ba59a3229fad22a9fc94c38010bb1f519,
legged_gym/legged_gym/envs/base/legged_robot.py. Terrain class 17 denotes flat
courses; the environment maps terrain names to the upstream class identifiers.
"""

import torch


class B2Reward:
    def __init__(self, env):
        self.env = env

    # ---- task rewards ------------------------------------------------------
    def _reward_tracking_goal_vel(self):
        # EP: world-frame velocity projected onto the (normalized) direction to the current
        # goal, capped at the commanded speed. target_pos_rel zig-zags laterally, so this
        # couples with heading rather than just rewarding forward speed.
        target_pos_rel = self.env.target_pos_rel                            # [N,2] world
        norm = torch.norm(target_pos_rel, dim=-1, keepdim=True)
        target_vec = target_pos_rel / (norm + 1e-5)
        cur_vel = self.env._robot.data.root_lin_vel_w[:, :2]               # [N,2] world
        cmd_vel = self.env.cmd_vel                                          # [N]
        proj = torch.sum(target_vec * cur_vel, dim=-1)                     # [N]
        return torch.minimum(proj, cmd_vel) / (cmd_vel + 1e-5)

    def _reward_tracking_yaw(self):
        # Encourage the base heading to track the direction to the current goal.
        return torch.exp(-torch.abs(self.env.target_yaw - self.env.yaw))

    # ---- base regularization ----------------------------------------------
    def _reward_lin_vel_z(self):
        reward = torch.square(self.env._robot.data.root_lin_vel_b[:, 2])
        reward[self.env.env_class != 17] *= 0.5
        return reward

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.env._robot.data.root_ang_vel_b[:, :2]), dim=1)

    def _reward_orientation(self):
        reward = torch.sum(torch.square(self.env._robot.data.projected_gravity_b[:, :2]), dim=1)
        reward[self.env.env_class != 17] = 0.0
        return reward

    # ---- joint / actuation regularization ---------------------------------
    def _reward_dof_acc(self):
        velocity_delta = (self.env.last_dof_vel - self.env._robot.data.joint_vel) / self.env.dt
        return torch.sum(torch.square(velocity_delta), dim=1)

    def _reward_torques(self):
        return torch.sum(torch.square(self.env._robot.data.applied_torque), dim=1)

    def _reward_delta_torques(self):
        torques = self.env._robot.data.applied_torque
        return torch.sum(torch.square(torques - self.env.last_torques), dim=1)

    def _reward_action_rate(self):
        # EP uses an L2 norm (not sum-of-squares) of the action delta.
        return torch.norm(self.env.last_actions - self.env._actions, dim=1)

    def _reward_hip_pos(self):
        hip_ids = self.env._hip_roll_joint_ids
        cur = self.env._robot.data.joint_pos[:, hip_ids]
        default = self.env._robot.data.default_joint_pos[:, hip_ids]
        return torch.sum(torch.square(cur - default), dim=1)

    def _reward_dof_error(self):
        cur = self.env._robot.data.joint_pos
        default = self.env._robot.data.default_joint_pos
        return torch.sum(torch.square(cur - default), dim=1)

    # ---- contact-based penalties ------------------------------------------
    def _reward_collision(self):
        # EP penalizes thighs/calves; base contact is handled by termination.
        ids = self.env._penalised_contact_ids
        net_forces = self.env._contact_sensor.data.net_forces_w             # [N, B, 3]
        contact = torch.norm(net_forces[:, ids], dim=-1) > 0.1              # [N, len(ids)]
        return torch.sum(contact.float(), dim=1)

    def _reward_feet_stumble(self):
        # Penalize large horizontal foot contact force relative to vertical.
        foot_force = self.env.foot_force                                    # [N, 4, 3]
        horiz = torch.norm(foot_force[:, :, :2], dim=-1)                   # [N, 4]
        vert = torch.abs(foot_force[:, :, 2])                             # [N, 4]
        stumble = torch.any(horiz > 4.0 * vert, dim=1)
        return stumble.float()

    def _reward_feet_edge(self):
        levels = getattr(self.env._terrain, "terrain_levels", None)
        if levels is None:  # A plane has no terrain edges or curriculum levels.
            return torch.zeros(self.env.num_envs, device=self.env.device)
        return (levels > 3) * torch.sum(self.env.feet_at_edge, dim=-1)

    def _reward_termination(self):
        # Terminal penalty for non-timeout resets (falls / bad contacts).
        return self.env.reset_terminated.float() * (~self.env.reset_time_outs.bool()).float()
