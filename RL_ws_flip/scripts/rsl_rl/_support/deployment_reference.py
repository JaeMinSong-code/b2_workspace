"""NumPy observation/action adapter for 52/54-input modes policies.

No robot I/O or automatic mode state machine. Supply the ACTIVE mode, rather
than the requested mode; mode-2 readiness rules are recorded in params/env.yaml.
This file is copied into the export bundle and does not import Isaac or Torch.
"""
import numpy as np


def pose_blend(gravity_body, mode, start=0.2, end=0.9):
    u = np.clip(-np.asarray(gravity_body)[..., 0], 0., 1.)
    t = np.clip((u - start) / (end - start), 0., 1.)
    return np.where(np.asarray(mode) == 2, 1., t * t * (3. - 2. * t)).astype(np.float32)


def build_observation(angular_velocity_body, gravity_body, joint_position,
                      joint_velocity, previous_clipped_action, mode, command,
                      upright_reference, command_limits, blend_start=0.2, blend_end=0.9,
                      *, gait_phase=None, gait_command_threshold=0.01):
    """Batched [N,*] inputs; gravity is a unit vector in the body frame.

    Angles are radians, angular velocity rad/s, commands [m/s,m/s,rad/s].
    Hardware measurements receive NO training observation noise here.
    For 54 inputs supply the current gait_phase in cycles [0,1), plus the saved
    threshold. Reading observations does not advance the clock. Omitting phase
    selects the legacy 52-input contract.
    """
    q = np.asarray(joint_position, dtype=np.float32)
    if q.ndim != 2 or q.shape[1] != 12:
        raise ValueError('joint_position must have shape [N,12]')
    modes = np.broadcast_to(np.asarray(mode), (len(q),))
    if not np.isin(modes, [1, 2, 3]).all():
        raise ValueError('active mode must be 1, 2 or 3')
    gravity = np.broadcast_to(np.asarray(gravity_body, dtype=np.float32), (len(q), 3))
    limits = np.asarray(command_limits, dtype=np.float32)
    cmd = np.broadcast_to(np.asarray(command, dtype=np.float32), (len(q), 3)).copy()
    cmd = np.clip(cmd, limits[:, 0], limits[:, 1]) * (modes == 2)[:, None]
    standing = (modes != 3).astype(np.float32)
    signals = np.stack((np.clip(-gravity[:, 2], 0., 1.),
                        np.clip(-gravity[:, 0], 0., 1.) * standing, standing), -1)
    blend = pose_blend(gravity, modes, blend_start, blend_end)
    values = (
        np.broadcast_to(angular_velocity_body, (len(q), 3)) * .25, gravity,
        q - np.asarray(upright_reference, dtype=np.float32),
        np.broadcast_to(joint_velocity, q.shape) * .05,
        np.broadcast_to(previous_clipped_action, q.shape), signals, cmd,
        np.eye(3, dtype=np.float32)[modes.astype(np.int64) - 1], blend[:, None],
    )
    obs = np.concatenate(values, -1).astype(np.float32)
    obs = np.clip(np.nan_to_num(obs, nan=0., posinf=10., neginf=-10.), -100., 100.)
    if gait_phase is not None:
        phase = np.broadcast_to(np.asarray(gait_phase, dtype=np.float32), (len(q),))
        if not np.isfinite(phase).all() or ((phase < 0) | (phase >= 1)).any():
            raise ValueError('gait_phase must be finite cycles in [0,1)')
        angle = np.float32(2 * np.pi) * phase
        clock = np.stack((np.sin(angle), np.cos(angle)), -1)
        clock *= gait_active(modes, cmd, gait_command_threshold)[:, None]
        obs = np.concatenate((obs, clock), -1)
    return obs.astype(np.float32)


def gait_active(mode, effective_command, threshold=.01):
    """Commands must already be clipped; only active walk mode enables the clock."""
    command = np.asarray(effective_command, dtype=np.float32)
    return (np.asarray(mode) == 2) & ((np.linalg.norm(command[..., :2], axis=-1) > threshold)
                                    | (np.abs(command[..., 2]) > threshold))


def advance_gait_phase(phase, mode, effective_command, policy_dt, period, threshold=.01):
    """Call once AFTER actor inference, before the next observation.

    On reset or active-mode entry, separately set phase to 0 or 0.5 (as in
    training). A stopped command resets phase to zero on this update. Never
    advance on observation reads or command edits alone.
    """
    if not np.isfinite([policy_dt, period, threshold]).all() or policy_dt <= 0 or period <= 0 or threshold < 0:
        raise ValueError('Invalid gait timing/threshold')
    phase = np.asarray(phase, dtype=np.float32)
    return np.where(gait_active(mode, effective_command, threshold),
                    (phase + np.float32(policy_dt / period)) % np.float32(1.), 0.).astype(np.float32)


def joint_targets(raw_actions, gravity_body, mode, quad_reference, upright_reference,
                  action_scale=.25, clip_actions=100., blend_start=.2, blend_end=.9):
    """Return (joint targets in radians, clipped action for NEXT observation).

    This is the training target transformation. PD, actuator limits, sensing,
    mode transitions and hardware control are external to the ONNX actor.
    """
    action = np.clip(np.asarray(raw_actions, dtype=np.float32), -clip_actions, clip_actions)
    blend = pose_blend(gravity_body, mode, blend_start, blend_end)[..., None]
    quad = np.asarray(quad_reference, dtype=np.float32)
    upright = np.asarray(upright_reference, dtype=np.float32)
    return (quad + blend * (upright - quad) + action_scale * action).astype(np.float32), action
