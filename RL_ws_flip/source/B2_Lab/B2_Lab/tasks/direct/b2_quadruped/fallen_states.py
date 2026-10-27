"""Validated, portable fallen states; delayed target seeding shares the existing helper."""
from pathlib import Path
import torch
from .logic import FALL_CLASSES

FIELDS = {"root_state": 13, "joint_pos": 12, "joint_vel": 12, "actions": 12, "joint_target": 12}


def load_fallen_states(path, joint_names=None, step_dt=None, quad_reference=None, action_scale=None):
    if not path or not Path(path).is_file():
        raise FileNotFoundError(f"Fallen-state bank missing: {path}")
    bank = torch.load(path, map_location="cpu", weights_only=False)
    if bank.get("version") != 1 or bank.get("source_profile") != "fall_recovery":
        raise ValueError("Unsupported fallen-state bank")
    n = len(bank["root_state"])
    for key, width in FIELDS.items():
        value = bank[key]
        if value.shape != (n, width) or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"Invalid fallen bank tensor: {key}")
    if not torch.allclose(bank["root_state"][:, 3:7].norm(dim=-1), torch.ones(n), atol=1e-4):
        raise ValueError("Invalid fallen bank quaternions")
    labels = bank["labels"]
    if labels.shape != (n,) or labels.dtype != torch.long or not ((labels >= 0) & (labels < 4)).all():
        raise ValueError("Invalid fallen bank classes")
    if any((labels == k).sum() < 64 for k in range(len(FALL_CLASSES))):
        raise ValueError("Need at least 64 physically settled states in each fall class")
    if joint_names is not None and list(joint_names) != bank["joint_names"]:
        raise ValueError("Fallen bank joint order mismatch")
    if step_dt is not None and abs(step_dt - bank["step_dt"]) > 1e-9:
        raise ValueError("Fallen bank policy timestep mismatch")
    if quad_reference is not None and not torch.allclose(bank["quad_reference"], quad_reference.cpu(), atol=1e-6):
        raise ValueError("Fallen bank quadruped action reference mismatch")
    if action_scale is not None and abs(bank["action_scale"] - action_scale) > 1e-9:
        raise ValueError("Fallen bank action scale mismatch")
    if not torch.allclose(bank["quad_reference"] + bank["action_scale"] * bank["actions"], bank["joint_target"], atol=1e-5):
        raise ValueError("Fallen bank actions do not reproduce its delayed targets")
    return bank
