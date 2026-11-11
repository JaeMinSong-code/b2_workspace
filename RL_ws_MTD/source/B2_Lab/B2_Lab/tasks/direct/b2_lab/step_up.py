"""Contact-triggered clearance targets; no terrain scans or simulator imports."""

import torch


class StepUpGuide:
    """A blocked swing gives the next different swinging foot a higher lift target.

    Track at physics rate so contacts, lift peaks and transitions share samples.
    Heights are relative to each swing's starting world z. Progress bonuses
    telescope to at most one per target, even if two feet start together.
    """

    def __init__(self, num_envs, device, cfg):
        if not (cfg.step_up_block_force > 0 and cfg.step_up_block_speed >= 0
                and cfg.step_up_block_time > 0 and cfg.stumble_ratio > 0
                and cfg.step_up_max_height >= cfg.step_up_height_margin > 0
                and cfg.step_up_timeout > 0):
            raise ValueError("Invalid step-up force, time, speed or height settings")
        self.cfg = cfg
        self.was_swing = torch.zeros(num_envs, 4, device=device, dtype=torch.bool)
        self.blocked_once = torch.zeros_like(self.was_swing)
        self.sources = torch.zeros_like(self.was_swing)
        self.start_z = torch.zeros(num_envs, 4, device=device)
        self.peak = torch.zeros_like(self.start_z)
        self.blocked_time = torch.zeros_like(self.start_z)
        self.target = torch.zeros_like(self.start_z)
        self.reference = torch.zeros_like(self.start_z)
        self.progress = torch.zeros_like(self.start_z)
        self.share = torch.zeros_like(self.start_z)
        self.target_time = torch.zeros_like(self.start_z)
        self.pending_time = torch.zeros(num_envs, device=device)
        self.bonus = torch.zeros_like(self.pending_time)
        self.direction = torch.zeros(num_envs, 2, device=device)

    def reset(self, env_ids):
        for buffer in (self.was_swing, self.blocked_once, self.sources, self.start_z,
                       self.peak, self.blocked_time, self.target, self.reference, self.progress,
                       self.share, self.target_time, self.pending_time, self.bonus,
                       self.direction):
            buffer[env_ids] = 0

    def accumulate(self, foot_pos_w, foot_vel_w, forces_w, command_xy_w,
                   swing, valid_step, dt, zero_command_threshold):
        cfg = self.cfg
        speed = torch.linalg.vector_norm(command_xy_w, dim=1)
        direction = command_xy_w / speed.clamp_min(1e-6)[:, None]
        finite = (torch.isfinite(foot_pos_w).all(dim=(1, 2))
                  & torch.isfinite(foot_vel_w).all(dim=(1, 2))
                  & torch.isfinite(forces_w).all(dim=(1, 2))
                  & torch.isfinite(command_xy_w).all(dim=1))
        moving = valid_step & finite & (speed > max(.1, zero_command_threshold))
        changed = ((self.direction * direction).sum(dim=1) < .5) & (self.direction.square().sum(1) > .5)
        self.reset(~moving | changed)
        self.direction.copy_(torch.where(moving[:, None], direction, 0.0))
        swing = swing & moving[:, None]
        started = swing & ~self.was_swing
        self.start_z.copy_(torch.where(started, foot_pos_w[..., 2], self.start_z))
        rise = (foot_pos_w[..., 2] - self.start_z).clamp_min(0.0)
        self.peak.copy_(torch.where(started, rise, torch.where(swing, torch.maximum(self.peak, rise), self.peak)))

        self.pending_time.sub_(dt).clamp_min_(0.0)
        self.target_time.sub_(dt).clamp_min_(0.0)
        # Only a new swing after the block can consume the target. Neither the
        # source foot nor a partner already in swing can collect it immediately.
        height = torch.where(self.sources, self.peak, 0.0).amax(dim=1)
        candidates = (started & ~self.sources & (self.pending_time > 0)[:, None]
                      & (height < cfg.step_up_max_height)[:, None])
        next_height = (height + cfg.step_up_height_margin).clamp_max(cfg.step_up_max_height)
        self.target.copy_(torch.where(candidates, next_height[:, None], self.target))
        self.reference.copy_(torch.where(candidates, height[:, None], self.reference))
        self.target_time.copy_(torch.where(candidates, cfg.step_up_timeout, self.target_time))
        self.share.copy_(torch.where(candidates, 1.0 / candidates.sum(1).clamp_min(1)[:, None], self.share))
        self.progress.copy_(torch.where(started, 0.0, self.progress))
        consumed = candidates.any(dim=1)
        self.pending_time.masked_fill_(consumed, 0.0)
        self.sources &= ~consumed[:, None]

        active = swing & (self.target_time > 0) & (self.target > 0)
        support = forces_w[..., 2] > 1.0
        airborne = ~support & support.any(dim=1)[:, None]
        # Pay only for lifting higher than the failed foot, rather than paying
        # again for the ordinary part of a low, unsuccessful swing.
        coverage = ((rise - self.reference)
                    / (self.target - self.reference).clamp_min(1e-6)).clamp(0.0, 1.0)
        coverage = torch.where(active & airborne, coverage, self.progress)
        progress = torch.maximum(self.progress, coverage)
        self.bonus.add_(((progress - self.progress) * self.share).sum(dim=1))
        self.progress.copy_(progress)
        self.target.masked_fill_(~active, 0.0)

        horizontal = torch.linalg.vector_norm(forces_w[..., :2], dim=-1)
        opposition = -(forces_w[..., :2] * direction[:, None]).sum(dim=-1)
        forward_speed = (foot_vel_w[..., :2] * direction[:, None]).sum(dim=-1)
        blocked = (swing & (opposition >= cfg.step_up_block_force)
                   & (horizontal > cfg.stumble_ratio * forces_w[..., 2].abs())
                   & (forward_speed < cfg.step_up_block_speed))
        self.blocked_time.copy_(torch.where(blocked, self.blocked_time + dt, 0.0))
        triggered = blocked & (self.blocked_time + 1e-6 >= cfg.step_up_block_time) & ~self.blocked_once
        self.blocked_once.copy_((self.blocked_once | triggered) & swing)
        event = triggered.any(dim=1)
        self.sources.copy_(torch.where(event[:, None], triggered, self.sources))
        self.pending_time.copy_(torch.where(event, cfg.step_up_timeout, self.pending_time))
        self.was_swing.copy_(swing)

    def consume_bonus(self, valid_step):
        result = torch.where(valid_step, self.bonus, 0.0)
        self.bonus.zero_()
        return result
