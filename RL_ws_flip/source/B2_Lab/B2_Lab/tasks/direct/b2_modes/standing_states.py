"""Portable reset states from a frozen stand_hold policy."""
from pathlib import Path
import torch

FIELDS = {'root_state': 13, 'joint_pos': 12, 'joint_vel': 12, 'actions': 12, 'joint_target': 12}


def load_standing_states(path, joint_names=None, step_dt=None):
    if not path or not Path(path).is_file():
        raise FileNotFoundError(f'Standing state bank missing: {path}. Collect it with --stand_checkpoint first.')
    bank = torch.load(path, map_location='cpu', weights_only=False)
    if bank.get('version') != 1 or bank.get('source_profile') != 'stand_hold':
        raise ValueError('Unsupported standing state bank format/profile')
    n = len(bank['root_state'])
    if n < 256:
        raise ValueError(f'Need at least 256 valid standing states, found {n}')
    for field, width in FIELDS.items():
        value = bank[field]
        if not isinstance(value, torch.Tensor) or value.shape != (n, width) or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f'Invalid bank tensor {field}')
    if not torch.allclose(bank['root_state'][:, 3:7].norm(dim=-1), torch.ones(n), atol=1e-4):
        raise ValueError('Invalid bank root quaternion')
    if joint_names is not None and list(joint_names) != bank['joint_names']:
        raise ValueError('Standing bank joint order differs from robot')
    if step_dt is not None and abs(step_dt-bank['step_dt']) > 1e-9:
        raise ValueError('Standing bank policy timestep differs from task')
    return bank


def seed_delayed_targets(actuator, env_ids, targets):
    """Partial seed without appending/advancing unaffected robots' delay history.

    IsaacLab has no public partial seed API; contain its buffer internals here.
    """
    for name, value in (('positions_delay_buffer', targets),
                        ('velocities_delay_buffer', torch.zeros_like(targets)),
                        ('efforts_delay_buffer', torch.zeros_like(targets))):
        delay = getattr(actuator, name, None)
        if delay is None:
            continue
        circular = delay._circular_buffer
        if circular._buffer is None:
            circular._buffer = targets.new_zeros(circular.max_length, circular.batch_size, targets.shape[-1])
            circular._pointer = 0
        circular._buffer[:, env_ids] = value.unsqueeze(0)
        circular._num_pushes[env_ids] = circular.max_length
