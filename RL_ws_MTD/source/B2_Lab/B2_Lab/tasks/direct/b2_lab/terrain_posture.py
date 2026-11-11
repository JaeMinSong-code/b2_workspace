"""Foot posture rewards, terrain labels and CoM guidance (no simulator imports)."""

from math import exp

import numpy as np
import torch


FLAT, OTHER, STAIRS = 0, 1, 2


def terrain_kind_grid(generator, *, by_row=False):
    """Match IsaacLab curriculum columns or PLAY's declared row ordering.

    Labels describe the assigned tile, including its platform, not the local
    slope. A mixed random generator has no recoverable tile labels here.
    """
    names = list(generator.sub_terrains)
    kinds = np.array([
        FLAT if name == "flat" else STAIRS if name in ("pyramid_stairs", "pyramid_stairs_inv") else OTHER
        for name in names
    ], dtype=np.int64)
    rows, cols = generator.num_rows, generator.num_cols
    if by_row:
        if rows != len(names):
            raise ValueError("PLAY terrain rows must match sub_terrains for posture rewards")
        return np.broadcast_to(kinds[:, None], (rows, cols)).copy()
    if generator.curriculum:
        proportions = np.array([cfg.proportion for cfg in generator.sub_terrains.values()], dtype=float)
        cumulative = np.cumsum(proportions / proportions.sum())
        # Use exactly the generator's strict comparison and 0.001 offset.
        indices = [np.flatnonzero(i / cols + 0.001 < cumulative)[0] for i in range(cols)]
        return np.broadcast_to(kinds[indices][None, :], (rows, cols)).copy()
    if np.all(kinds == kinds[0]):
        return np.full((rows, cols), kinds[0], dtype=np.int64)
    raise ValueError("Terrain posture rewards need curriculum columns or PLAY rows for mixed terrains")


class FootResidualOrientation:
    """Shared support-height state and weights for posture and contact rewards."""

    def __init__(self, num_envs, device, dt, cfg):
        if not (cfg.foot_residual_orientation_deadband >= 0
                and cfg.foot_residual_orientation_roll_sigma > 0
                and cfg.foot_residual_orientation_pitch_sigma > 0
                and 0 <= cfg.foot_residual_orientation_min_roll_weight <= 1
                and 0 <= cfg.foot_residual_orientation_min_pitch_weight <= 1
                and cfg.foot_residual_orientation_recovery_tau > 0):
            raise ValueError("Invalid foot residual orientation settings")
        self.cfg = cfg
        self.recovery = exp(-dt / cfg.foot_residual_orientation_recovery_tau)
        self.height_difference = torch.zeros(num_envs, device=device)

    def reset(self, env_ids):
        self.height_difference[env_ids] = 0.0

    def update(self, foot_z_w, support):
        support = support & torch.isfinite(foot_z_w)
        high = torch.where(support, foot_z_w, -torch.inf).amax(dim=1)
        low = torch.where(support, foot_z_w, torch.inf).amin(dim=1)
        # With fewer than two supports, smoothly restore the flat-ground penalty.
        self.height_difference.copy_(torch.where(
            support.sum(dim=1) >= 2, high - low, self.height_difference * self.recovery,
        ))

    def attenuation(self, sigma):
        """Flat-ground weight, smoothly released by unequal support heights."""
        if sigma <= 0:
            raise ValueError("Foot residual attenuation sigma must be positive")
        d = (self.height_difference - self.cfg.foot_residual_orientation_deadband).clamp_min(0.0)
        return torch.exp(-(d / sigma).square())

    def roll_pitch_weights(self):
        cfg = self.cfg
        d = (self.height_difference - cfg.foot_residual_orientation_deadband).clamp_min(0.0)
        roll_attenuation = torch.exp(-(d / cfg.foot_residual_orientation_roll_sigma).square())
        pitch_attenuation = torch.exp(-(d / cfg.foot_residual_orientation_pitch_sigma).square())
        roll_min = cfg.foot_residual_orientation_min_roll_weight
        pitch_min = cfg.foot_residual_orientation_min_pitch_weight
        roll_weight = roll_min + (1.0 - roll_min) * roll_attenuation
        pitch_weight = pitch_min + (1.0 - pitch_min) * pitch_attenuation
        return roll_weight, pitch_weight

    def cost(self, gravity_b):
        roll_weight, pitch_weight = self.roll_pitch_weights()
        return roll_weight * gravity_b[:, 1].square() + pitch_weight * gravity_b[:, 0].square()

    def angular_velocity_cost(self, ang_vel_b):
        roll_weight, pitch_weight = self.roll_pitch_weights()
        # Body angular velocity: x is roll, y is pitch (unlike gravity components).
        return roll_weight * ang_vel_b[:, 0].square() + pitch_weight * ang_vel_b[:, 1].square()


def terrain_orientation_cost(gravity_b, flat, nonflat_roll_weight):
    roll = gravity_b[:, 1].square()
    pitch = gravity_b[:, 0].square()
    return torch.where(flat, roll + pitch, nonflat_roll_weight * roll)


class ScanRoughnessGate:
    """Hard flat/rough switch from local world-z range, with hysteresis.

    Include slope as well as steps (do not subtract a fitted plane). Invalid
    scans release pitch; the first valid scan after reset uses the enter
    threshold. This is a scan-based gate, not a contact-triggered gate.
    """

    def __init__(self, num_envs, device, *, radius, enter, exit):
        if not (radius > 0 and 0 <= exit < enter):
            raise ValueError("Scan gate requires radius > 0 and 0 <= exit < enter")
        self.radius = radius
        self.enter = enter
        self.exit = exit
        self.flat = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.initialized = torch.zeros_like(self.flat)
        self.roughness = torch.zeros(num_envs, device=device)

    def reset(self, env_ids):
        self.flat[env_ids] = False
        self.initialized[env_ids] = False
        self.roughness[env_ids] = 0.0

    def update(self, hits_w, base_pos_w):
        local = (hits_w[..., :2] - base_pos_w[:, None, :2]).square().sum(-1)
        finite = torch.isfinite(hits_w).all(-1) & (local <= self.radius**2 + 1e-6)
        z = hits_w[..., 2]
        high = torch.where(finite, z, -torch.inf).amax(1)
        low = torch.where(finite, z, torch.inf).amin(1)
        valid = finite.sum(1) >= 3
        roughness = torch.where(valid, high - low, 0.0)
        was_flat = self.flat | ~self.initialized
        flat = torch.where(was_flat, roughness < self.enter, roughness <= self.exit)
        self.flat.copy_(valid & flat)
        self.initialized.copy_(valid)
        self.roughness.copy_(roughness)


def fit_terrain_gradient(hits):
    """Fit z = a*x + b*y + c using finite rays and centered coordinates."""
    finite = torch.isfinite(hits).all(dim=-1)
    points = torch.where(finite[..., None], hits, 0.0)
    count = finite.sum(dim=1)
    mean = points.sum(dim=1) / count.clamp_min(1)[:, None]
    centered = torch.where(finite[..., None], points - mean[:, None], 0.0)
    x, y, z = centered.unbind(dim=-1)
    xx, yy, xy = (x*x).sum(1), (y*y).sum(1), (x*y).sum(1)
    xz, yz = (x*z).sum(1), (y*z).sum(1)
    det = xx*yy - xy.square()
    valid = (count >= 3) & (det > 1e-8)
    denom = torch.where(valid, det, 1.0)
    gradient = torch.stack(((xz*yy - yz*xy)/denom, (yz*xx - xz*xy)/denom), dim=1)
    return torch.where(valid[:, None], gradient, 0.0), valid


class ComShiftGuide:
    """Guide CoM using the signed height difference of support feet along the command."""

    def __init__(self, masses, dt, cfg):
        if (not torch.isfinite(masses).all() or (masses < 0).any()
                or (masses.sum(dim=1) <= 0).any()):
            raise ValueError("CoM guide requires finite nonnegative link masses and positive total mass")
        if not (cfg.com_shift_sigma > 0 and cfg.com_shift_filter_tau >= 0
                and cfg.com_shift_height_full > cfg.com_shift_height_min >= 0
                and cfg.com_shift_min_support_span > 0
                and cfg.com_shift_max_distance >= 0 and cfg.com_shift_deadband >= 0
                and cfg.com_shift_contact_force_z >= 0):
            raise ValueError("Invalid CoM shift distance, foot height, support span, or filter settings")
        self.cfg = cfg
        self.mass_weights = masses / masses.sum(dim=1, keepdim=True)
        self.alpha = 1.0 if cfg.com_shift_filter_tau == 0 else 1.0 - exp(-dt / cfg.com_shift_filter_tau)
        self.support_center = masses.new_zeros((masses.shape[0], 2))
        self.initialized = torch.zeros(masses.shape[0], dtype=torch.bool, device=masses.device)
        self.cost = masses.new_zeros(masses.shape[0])
        self.target_offset = torch.zeros_like(self.cost)

    def reset(self, env_ids):
        self.support_center[env_ids] = 0.0
        self.initialized[env_ids] = False
        self.cost[env_ids] = 0.0
        self.target_offset[env_ids] = 0.0

    def update(self, body_com_w, foot_pos_w, forces_w, command_xy_w,
               valid_step, zero_command_threshold):
        cfg = self.cfg
        speed = torch.linalg.vector_norm(command_xy_w, dim=1)
        direction = command_xy_w / speed.clamp_min(1e-6)[:, None]
        support = ((forces_w[..., 2] > cfg.com_shift_contact_force_z)
                   & torch.isfinite(foot_pos_w).all(dim=-1))
        count = support.sum(dim=1)
        feet = torch.where(support[..., None], foot_pos_w, 0.0)
        center = feet[..., :2].sum(dim=1) / count.clamp_min(1)[:, None]
        # Split actual supports by position along the command, rather than leg
        # names. This also handles reverse/sideways travel and diagonal support.
        along = ((feet[..., :2] - center[:, None]) * direction[:, None]).sum(dim=-1)
        front = support & (along > 1e-6)
        rear = support & (along < -1e-6)
        front_count, rear_count = front.sum(dim=1), rear.sum(dim=1)
        front_z = (feet[..., 2] * front).sum(dim=1) / front_count.clamp_min(1)
        rear_z = (feet[..., 2] * rear).sum(dim=1) / rear_count.clamp_min(1)
        span = ((along * front).sum(dim=1) / front_count.clamp_min(1)
                - (along * rear).sum(dim=1) / rear_count.clamp_min(1))
        height_difference = front_z - rear_z
        valid = (valid_step & (count >= 2) & (front_count > 0) & (rear_count > 0)
                 & (span >= cfg.com_shift_min_support_span)
                 & (speed > zero_command_threshold))

        filtered = torch.lerp(self.support_center, center, self.alpha)
        center = torch.where(self.initialized[:, None], filtered, center)
        self.support_center.copy_(torch.where(valid[:, None], center, 0.0))
        self.initialized.copy_(valid)

        fraction = ((height_difference.abs() - cfg.com_shift_height_min)
                    / (cfg.com_shift_height_full - cfg.com_shift_height_min)).clamp(0.0, 1.0)
        target = cfg.com_shift_max_distance * fraction * height_difference.sign()
        com_xy = (body_com_w[..., :2] * self.mass_weights[..., None]).sum(dim=1)
        offset = ((com_xy - self.support_center) * direction).sum(dim=1)
        error = (torch.abs(offset - target) - cfg.com_shift_deadband).clamp_min(0.0)
        active = valid & (height_difference.abs() > cfg.com_shift_height_min)
        self.target_offset.copy_(torch.where(active, target, 0.0))
        self.cost.copy_(torch.where(active, -torch.expm1(-(error / cfg.com_shift_sigma).square()), 0.0))
