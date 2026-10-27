"""Checkpoint and command handling shared by biped train/play tools."""

from pathlib import Path


def log_root():
    return Path(__file__).resolve().parents[1] / "logs/rsl_rl/b2_biped_walk_multi_critic"


def latest_checkpoint(root=None):
    root = Path(root) if root else log_root()
    runs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True) if root.is_dir() else []
    for run in runs:
        models = [p for p in run.glob("model_*.pt") if p.stem[6:].isdigit()]
        if models:
            return max(models, key=lambda p: int(p.stem[6:]))
    raise FileNotFoundError(f"No checkpoints in {root}. Train the selected profile with train_modes.py first.")


class BipedController:
    def __init__(self, cfg, vx=0.0, vy=0.0, wz=0.0):
        self.bounds = (cfg.cmd_lin_vel_x, cfg.cmd_lin_vel_y, cfg.cmd_yaw)
        self.command = [vx, vy, wz]
        self.clamp()

    def clamp(self):
        self.command = [max(lo, min(hi, v)) for v, (lo, hi) in zip(self.command, self.bounds)]

    def on_key(self, event):
        import carb
        if event.type not in (carb.input.KeyboardEventType.KEY_PRESS, carb.input.KeyboardEventType.KEY_REPEAT):
            return True
        key = event.input.name
        if key == "X":
            self.command = [0.0, 0.0, 0.0]
        elif key in {"W", "S", "A", "D", "Q", "E"}:
            axis, sign = {"W": (0, 1), "S": (0, -1), "A": (1, 1), "D": (1, -1), "Q": (2, 1), "E": (2, -1)}[key]
            self.command[axis] += sign * 0.05
        else:
            return True
        self.clamp()
        print(f"[COMMAND] vx={self.command[0]:+.2f}, vy={self.command[1]:+.2f}, yaw={self.command[2]:+.2f}")
        return True
