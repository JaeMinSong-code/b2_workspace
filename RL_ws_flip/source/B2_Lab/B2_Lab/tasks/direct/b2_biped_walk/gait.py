"""Simulator-independent Cassie-style clocks and foot-height shaping.

Height reference: Wu et al., arXiv:2204.04157, Eq. (4).
Phase-conditioned force/velocity shaping: Siekmann et al., arXiv:2011.01387.
Reward coefficients and force normalization below are B2 choices, not Cassie gains.
"""
import math

import torch


GAIT_REWARD_KEYS = ("gait_height", "gait_contact", "gait_swing_force",
                    "gait_stance_velocity", "gait_flight")


def motion_requested(commands, threshold):
    # Pure yaw must activate the clock too.
    return (commands[:, :2].norm(dim=-1) > threshold) | (commands[:, 2].abs() > threshold)


def reference(phase, active, height=0.12, bias_ratio=0.2, smoothing=0.1):
    """phase in cycles; rear-left then rear-right. Never schedules two swings."""
    sine = torch.sin(2.0 * math.pi * phase)
    waves = torch.stack((sine, -sine), dim=-1)
    # height is the actual peak clearance, NOT the unclipped sine amplitude.
    amplitude = height / (1.0 - bias_ratio)
    target = (amplitude * (waves - bias_ratio)).clamp_min(0.0) * active[:, None]
    t = ((waves - bias_ratio) / smoothing).clamp(0.0, 1.0)
    swing = t.square() * (3.0 - 2.0 * t) * active[:, None]
    return target, swing


def height_error(clearance, target, mode="tracking"):
    """Minimum mode relaxes swing overshoot only; stance feet must stay low."""
    error = clearance - target
    if mode == "minimum":
        return torch.where(target > 0, error.clamp_max(0), error)
    if mode != "tracking":
        raise ValueError(f"Unknown gait height mode: {mode}")
    return error


def scores(clearance, contact, force, velocity_xy, body_weight, target, swing,
           active, sigma=0.05, baseline=0.4, height_mode="tracking"):
    """Unscaled scores; phase errors are paired with the post-physics state."""
    raw_height = torch.exp(-height_error(clearance, target, height_mode).square().sum(-1) / sigma**2)
    stance = 1.0 - swing
    speed_sq = velocity_xy.square().sum(-1)
    return {
        "gait_height": (raw_height - baseline) / (1.0 - baseline) * active,
        "gait_contact": -(swing * contact + stance * ~contact).mean(-1) * active,
        "gait_swing_force": ((force / body_weight[:, None]).clamp(0.0, 1.0) * swing).sum(-1) * active,
        "gait_stance_velocity": (speed_sq * stance).sum(-1) * active,
        "gait_flight": (~contact.any(-1)).float() * active,
    }
