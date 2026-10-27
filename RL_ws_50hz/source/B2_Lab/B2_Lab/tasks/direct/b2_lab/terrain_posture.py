"""Terrain labels and a weak support-relative CoM guide (no simulator imports)."""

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


def terrain_orientation_cost(gravity_b, flat, nonflat_roll_weight):
    roll = gravity_b[:, 1].square()
    pitch = gravity_b[:, 0].square()
    return torch.where(flat, roll + pitch, nonflat_roll_weight * roll)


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
    """State updated once per policy step, with independent partial resets."""

    def __init__(self, masses, dt, cfg):
        if (not torch.isfinite(masses).all() or (masses < 0).any()
                or (masses.sum(dim=1) <= 0).any()):
            raise ValueError("CoM guide requires finite nonnegative link masses and positive total mass")
        if not (cfg.com_shift_sigma > 0 and cfg.com_shift_filter_tau >= 0
                and cfg.com_shift_slope_full > cfg.com_shift_slope_min >= 0
                and cfg.com_shift_max_distance >= 0 and cfg.com_shift_deadband >= 0
                and cfg.com_shift_contact_force_z >= 0):
            raise ValueError("Invalid CoM shift distance, slope, filter, or error settings")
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

    def update(self, body_com_w, foot_pos_w, forces_w, hits_w, command_xy_w,
               stairs, valid_step, zero_command_threshold):
        cfg = self.cfg
        gradient, scan_valid = fit_terrain_gradient(hits_w)
        speed = torch.linalg.vector_norm(command_xy_w, dim=1)
        direction = command_xy_w / speed.clamp_min(1e-6)[:, None]
        slope = (gradient * direction).sum(dim=1)
        support = forces_w[..., 2] > cfg.com_shift_contact_force_z
        count = support.sum(dim=1)
        center = (foot_pos_w[..., :2] * support[..., None]).sum(dim=1) / count.clamp_min(1)[:, None]
        valid = (valid_step & stairs & scan_valid & (count >= 2)
                 & (speed > zero_command_threshold))

        filtered = torch.lerp(self.support_center, center, self.alpha)
        center = torch.where(self.initialized[:, None], filtered, center)
        self.support_center.copy_(torch.where(valid[:, None], center, 0.0))
        self.initialized.copy_(valid)

        fraction = ((slope.abs() - cfg.com_shift_slope_min)
                    / (cfg.com_shift_slope_full - cfg.com_shift_slope_min)).clamp(0.0, 1.0)
        target = cfg.com_shift_max_distance * fraction * slope.sign()
        com_xy = (body_com_w[..., :2] * self.mass_weights[..., None]).sum(dim=1)
        offset = ((com_xy - self.support_center) * direction).sum(dim=1)
        error = (torch.abs(offset - target) - cfg.com_shift_deadband).clamp_min(0.0)
        active = valid & (slope.abs() > cfg.com_shift_slope_min)
        self.target_offset.copy_(torch.where(active, target, 0.0))
        self.cost.copy_(torch.where(active, -torch.expm1(-(error / cfg.com_shift_sigma).square()), 0.0))
