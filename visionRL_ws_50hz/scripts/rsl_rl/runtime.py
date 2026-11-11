"""Shared paths and configuration for the B2 parkour scripts."""

from datetime import datetime
from pathlib import Path
import re
import sys

WORKSPACE = Path(__file__).resolve().parents[2]
LOG_ROOT = WORKSPACE / "logs" / "rsl_rl"
TASK = "B2-Parkour"

# All entry points use the same local environment and PPO implementation.
sys.path.insert(0, str(WORKSPACE / "source" / "B2_Lab"))
sys.path.insert(0, str(WORKSPACE / "source" / "rsl_rl_2.3.3"))


def new_run_dir(experiment, run_name=None):
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    if run_name:
        if Path(run_name).name != run_name or run_name in (".", ".."):
            raise ValueError("run_name must be a single directory name")
        name += f"_{run_name}"
    return LOG_ROOT / experiment / name


def resolve_checkpoint(checkpoint=None, experiment="b2_parkour", load_run=".*", load_checkpoint="model_.*.pt"):
    if checkpoint:
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    root = LOG_ROOT / experiment
    runs = sorted(p for p in root.glob("*") if p.is_dir() and re.fullmatch(load_run, p.name))
    for run in reversed(runs):
        candidates = [p for p in run.glob("model_*.pt") if p.is_file() and re.fullmatch(load_checkpoint, p.name)]
        candidates = [p for p in candidates if re.fullmatch(r"model_\d+\.pt", p.name)]
        if candidates:
            return max(candidates, key=lambda p: int(p.stem.split("_")[-1]))
    raise FileNotFoundError(f"No matching model checkpoint under {root}; pass --checkpoint explicitly")


def configure_env(env_cfg, args, *, depth=False):
    from B2_Lab.tasks.direct.b2_lab.b2_lab_env_cfg import B2LabTerrainEnvCfg

    if args.terrain:
        terrain_cfg = B2LabTerrainEnvCfg()
        env_cfg.terrain = terrain_cfg.terrain
        env_cfg.terrain_curriculum = True
    env_cfg.enable_depth = depth
    env_cfg.scene.num_envs = args.num_envs
    if args.device is not None:
        env_cfg.sim.device = args.device
    if getattr(args, "seed", None) is not None:
        env_cfg.seed = args.seed
    return env_cfg


def save_run_config(log_dir, env_cfg, agent_cfg, args):
    from isaaclab.utils.io import dump_yaml

    params = Path(log_dir) / "params"
    params.mkdir(parents=True, exist_ok=True)
    dump_yaml(str(params / "env.yaml"), env_cfg)
    dump_yaml(str(params / "agent.yaml"), agent_cfg)
    dump_yaml(str(params / "args.yaml"), vars(args))
