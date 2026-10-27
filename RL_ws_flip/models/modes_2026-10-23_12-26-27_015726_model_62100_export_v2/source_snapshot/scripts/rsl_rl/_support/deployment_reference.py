"""NumPy observation/action adapter for a 52-input modes policy.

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
                      upright_reference, command_limits, blend_start=0.2, blend_end=0.9):
    """Batched [N,*] inputs; gravity is a unit vector in the body frame.

    Angles are radians, angular velocity rad/s, commands [m/s,m/s,rad/s].
    Hardware measurements receive NO training observation noise here.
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
    return np.clip(np.nan_to_num(obs, nan=0., posinf=10., neginf=-10.), -100., 100.)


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
