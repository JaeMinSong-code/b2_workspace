"""Restore gait/observation contracts without silently changing old policies."""
from pathlib import Path


def gait_settings(config):
    settings = {key: value for key, value in config.items() if key.startswith("gait_")}
    # Saved Cassie teachers predating minimum clearance used a symmetric error.
    settings.setdefault("gait_height_mode", "tracking")
    return settings


def apply_gait(cfg, settings, modes=False):
    settings = {"gait_height_mode": "tracking", **settings}
    for key, value in settings.items():
        if not key.startswith("gait_") or not hasattr(cfg, key):
            raise ValueError(f"Unknown gait setting: {key}")
        setattr(cfg, key, value)
    enabled = settings.get("gait_enabled", False)
    cfg.gait_enabled = enabled
    cfg.observation_space = (52 if modes else 48) + 2 * int(enabled)
    cfg.state_space = cfg.observation_space + 8


def restore_gait(cfg, checkpoint, profile):
    """Old checkpoints keep their original width; new ones require saved clock settings."""
    import torch
    from .teachers import read_config
    if profile not in ("biped", "modes", "stand_hold", "quad_return"):
        return
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    width = saved["model_state_dict"]["actor.0.weight"].shape[1]
    base = 48 if profile == "biped" else 52
    if width not in (base, base + 2):
        raise ValueError(f"{profile}: expected {base} or {base + 2} inputs, got {width}")
    settings = {"gait_enabled": False}
    if width == base + 2:
        path = Path(checkpoint).parent / "params/env.yaml"
        if path.is_file():
            settings = gait_settings(read_config(path))
        else:
            settings = saved.get("integration", {}).get("manifest", {}).get("gait", {})
        required = ("gait_enabled", "gait_period", "gait_height", "gait_bias_ratio", "gait_command_threshold")
        if not settings.get("gait_enabled") or any(key not in settings for key in required):
            raise ValueError("Phase-aware checkpoint needs its saved params/env.yaml or integration gait manifest")
    apply_gait(cfg, settings, modes=profile != "biped")
