"""Simulator-independent readiness and recovery accounting primitives."""
import torch

FALL_CLASSES = ("left", "right", "prone", "upside_down")


def ready_mask(gravity, height, feet, forbidden, linear_speed, angular_speed, cfg):
    return (
        (-gravity[:, 2] > cfg.recovery_ready_upright)
        & ((height - cfg.quad_height).abs() < cfg.recovery_height_tolerance)
        & feet.all(-1) & ~forbidden
        & (linear_speed < cfg.recovery_linear_speed)
        & (angular_speed < cfg.recovery_angular_speed)
    )


def classify_falls(gravity, height):
    """Actual settled orientation, not the orientation requested before dropping."""
    labels = torch.full_like(height, -1, dtype=torch.long)
    labels[gravity[:, 1] > 0.65] = 0
    labels[gravity[:, 1] < -0.65] = 1
    labels[(gravity[:, 2] < -0.8) & (height < 0.38)] = 2
    labels[gravity[:, 2] > 0.65] = 3
    return labels


def recovery_events(ready, ready_steps, achieved, hold_steps, hold_pending, required_ready, required_hold):
    """One-shot success and first uninterrupted post-recovery hold trial."""
    ready_steps = torch.where(ready, ready_steps + 1, 0)
    success = (ready_steps >= required_ready) & ~achieved
    checking = hold_pending & ~success
    hold_steps = torch.where(checking & ready, hold_steps + 1, hold_steps)
    passed = checking & (hold_steps >= required_hold)
    lost = checking & ~ready
    return ready_steps, achieved | success, hold_steps, (hold_pending | success) & ~(passed | lost), success, passed, lost
