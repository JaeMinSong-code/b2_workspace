"""Soft rear-hip alignment shaping; no simulator dependency."""


def hip_alignment_reward_rate(joint_pos, upright, height, *, target, tolerance, scale,
                              upright_range, height_range):
    """Per-second reward, leaving a dead band for balancing around the reference."""
    def smooth_gate(value, bounds):
        t = ((value - bounds[0]) / (bounds[1] - bounds[0])).clamp(0.0, 1.0)
        return t.square() * (3.0 - 2.0 * t)

    excess = ((joint_pos - target).abs() - tolerance).clamp_min(0.0)
    gate = smooth_gate(upright, upright_range) * smooth_gate(height, height_range)
    return scale * excess.square().sum(-1) * gate
