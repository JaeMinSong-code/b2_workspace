"""Commands and optional actor initialization for the three-mode policy."""

from pathlib import Path

from .biped import BipedController


def log_root(profile="modes"):
    experiment = "b2_stand_hold_multi_critic" if profile == "stand_hold" else "b2_modes_multi_critic"
    return Path(__file__).resolve().parents[1] / "logs/rsl_rl" / experiment


def configure_profile(cfg, agent, profile):
    if profile not in ("modes", "stand_hold"):
        raise ValueError(f"Unknown training profile: {profile}")
    cfg.training_profile = profile
    agent.experiment_name = log_root(profile).name
    if profile == "stand_hold":
        cfg.automatic_mode_cycle = False
        cfg.command_resampling = False


def initialize_biped_actor(policy, path):
    """Keep shared features, map an optional clock, zero the extra mode weights.

    Critics, optimizer and iteration remain fresh for the new task.
    """
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    source = checkpoint["model_state_dict"]
    target = policy.state_dict()
    incoming_width, target_width = source["actor.0.weight"].shape[1], target["actor.0.weight"].shape[1]
    if incoming_width not in (48, 50) or target_width not in (52, 54):
        raise ValueError("--init_biped requires a 48/50-input biped and a 52/54-input modes actor")
    for key, value in target.items():
        if not (key.startswith("actor.") or key in ("std", "log_std")):
            continue
        incoming = source[key]
        if key == "actor.0.weight":
            value.zero_()
            value[:, :48].copy_(incoming[:, :48])
            if incoming_width == 50 and target_width == 54:
                value[:, 52:54].copy_(incoming[:, 48:50])
            # stand_hold has no walking clock; dropped clock inputs equal zero.
        else:
            if value.shape != incoming.shape:
                raise ValueError(f"Biped actor architecture mismatch: {key}")
            value.copy_(incoming)
    policy.load_state_dict(target)


class ModesController(BipedController):
    def __init__(self, cfg, mode=3, vx=0.0, vy=0.0, wz=0.0):
        super().__init__(cfg, vx, vy, wz)
        self.mode = mode
        self.mode_dirty = True
        self.stand_only = cfg.training_profile in ("stand_hold", "quad_return")
        self.fixed_mode = 3 if cfg.training_profile == "quad_return" else 1

    def on_key(self, event):
        import carb
        if (self.stand_only and event.type in (carb.input.KeyboardEventType.KEY_PRESS, carb.input.KeyboardEventType.KEY_REPEAT)
                and event.input.name in {"W", "S", "A", "D", "Q", "E"}):
            print("[INFO] This stationary profile keeps velocity commands at zero.")
            return True
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            modes = {"KEY_1": 1, "KEY_2": 2, "KEY_3": 3, "NUMPAD_1": 1, "NUMPAD_2": 2, "NUMPAD_3": 3}
            if event.input.name in modes:
                if self.stand_only and modes[event.input.name] != self.fixed_mode:
                    print(f"[INFO] This profile keeps mode {self.fixed_mode}.")
                    return True
                self.mode = modes[event.input.name]
                self.mode_dirty = True
                print(f"[MODE REQUEST] {self.mode}: 1=rise/hold, 2=biped walk, 3=return/hold")
                return True
        return super().on_key(event)
