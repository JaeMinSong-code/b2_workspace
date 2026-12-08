"""Shared paths, command-line options and configuration for the B2 elevation scripts."""

import argparse
from datetime import datetime
from pathlib import Path
import re
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
LOG_ROOT = WORKSPACE / "logs"
TASK = "B2-Elevation"
EXPERIMENT = "b2_elevation"

# Always use this workspace's environment and PPO sources, whatever is installed.
sys.path.insert(0, str(WORKSPACE / "source" / "b2_elevation"))
sys.path.insert(0, str(WORKSPACE / "source" / "rsl_rl_constraints"))


def add_run_args(parser, *, training=False):
    group = parser.add_argument_group("run selection")
    group.add_argument("--experiment_name", default=EXPERIMENT, help="Experiment folder under logs/.")
    if training:
        group.add_argument("--run_name", default=None, help="Suffix for a new training run.")
        group.add_argument("--resume", action="store_true", help="Resume PPO training from a checkpoint.")
        group.add_argument("--log_interval", type=int, default=10, help="Console output interval; TensorBoard keeps every iteration.")
    group.add_argument("--load_run", default=".*", help="Run name or regular expression for checkpoint selection.")
    group.add_argument("--checkpoint", default=None, help="Explicit model_*.pt path (default: latest run).")


def update_agent_cfg(agent_cfg, args):
    agent_cfg.experiment_name = args.experiment_name
    agent_cfg.load_run = args.load_run
    agent_cfg.resume = getattr(args, "resume", False)
    for name in ("seed", "device", "max_iterations"):
        if getattr(args, name, None) is not None:
            setattr(agent_cfg, name, getattr(args, name))
    if hasattr(args, "log_interval"):
        if args.log_interval < 1:
            raise ValueError("log_interval must be positive")
        agent_cfg.log_interval = args.log_interval
    return agent_cfg


def new_run_dir(experiment, run_name=None):
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    if run_name:
        if Path(run_name).name != run_name or run_name in (".", ".."):
            raise ValueError("run_name must be a single directory name")
        name += f"_{run_name}"
    return LOG_ROOT / experiment / name


def resolve_checkpoint(checkpoint=None, experiment=EXPERIMENT, load_run=".*"):
    if checkpoint:
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    root = LOG_ROOT / experiment
    runs = sorted(p for p in root.glob("*") if p.is_dir() and re.fullmatch(load_run, p.name))
    for run in reversed(runs):
        candidates = [p for p in run.glob("model_*.pt") if p.is_file() and re.fullmatch(r"model_\d+\.pt", p.name)]
        if candidates:
            return max(candidates, key=lambda p: int(p.stem.split("_")[-1]))
    raise FileNotFoundError(f"No matching model checkpoint under {root}; pass --checkpoint explicitly")


def add_env_args(parser):
    parser.add_argument("--terrain", action=argparse.BooleanOptionalAction, default=True,
                        help="Curriculum terrain: flat / stairs / inverted stairs / boxes (default). "
                             "--no-terrain uses a plain plane.")
    parser.add_argument("--noise", action=argparse.BooleanOptionalAction, default=True,
                        help="Sim2real proprioception noise (B2ElevationEnvCfg.noise). On by default; "
                             "--no-noise turns it off.")
    parser.add_argument("--scan-noise", action=argparse.BooleanOptionalAction, default=True,
                        help="Feed the policy the height scan as the real elevation map would deliver it "
                             "(B2ElevationEnvCfg.scan, docs/height_scan_model.md). On by default; "
                             "--no-scan-noise gives the clean ray-cast scan.")


def configure_env(env_cfg, args):
    if not args.terrain:
        env_cfg.terrain.terrain_type = "plane"
        env_cfg.terrain.terrain_generator = None
        env_cfg.terrain_curriculum = False
    env_cfg.noise.enabled = bool(args.noise)
    env_cfg.scan.enabled = bool(args.scan_noise)
    env_cfg.scene.num_envs = args.num_envs
    if args.device is not None:
        env_cfg.sim.device = args.device
    if getattr(args, "seed", None) is not None:
        env_cfg.seed = args.seed
    return env_cfg


def terrain_type_count(env_cfg):
    return len(env_cfg.terrain.terrain_generator.sub_terrains)


def spread_over_terrain(env, only=None, level=None, levels_per_type=None):
    """Assign envs evenly to terrain columns (and levels) so every type is on screen / in the statistics.

    With `levels_per_type`, only one column per terrain type is used and the envs are
    spread over that many levels between the easiest and the hardest.
    """
    terrain, names = env._terrain, env.terrain_column_names
    columns = [c for c, name in enumerate(names) if not only or name in only]
    if not columns:
        raise ValueError(f"No terrain matches {only}; available: {sorted(set(names))}")
    import torch
    index = torch.arange(env.num_envs, device=env.device)
    # First column of every terrain type first, so a few envs already cover all types.
    first = [next(c for c in columns if names[c] == name) for name in dict.fromkeys(names[c] for c in columns)]
    by_type = first if levels_per_type else first + [c for c in columns if c not in first]
    terrain.terrain_types[:] = torch.tensor(by_type, device=env.device)[index % len(by_type)]
    num_levels = terrain.terrain_origins.shape[0]
    row = torch.div(index, len(by_type), rounding_mode="floor")
    if level is not None:
        terrain.terrain_levels[:] = level
    elif levels_per_type:
        shown = torch.linspace(0, num_levels - 1, levels_per_type, device=env.device).round().long()
        terrain.terrain_levels[:] = shown[row % levels_per_type]
    else:
        terrain.terrain_levels[:] = row % num_levels
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    env.on_flat[:] = torch.tensor([names[c] == "flat" for c in range(len(names))], device=env.device)[terrain.terrain_types]
    env._reset_idx(index)
    env.episode_length_buf[:] = 0
    env.scene.write_data_to_sim()
    env.sim.forward()


def save_run_config(log_dir, env_cfg, agent_cfg, args):
    from isaaclab.utils.dict import class_to_dict
    from isaaclab.utils.io import dump_yaml

    def plain(section):
        return {name: plain(value) if isinstance(value, type) else value
                for name, value in vars(section).items() if not name.startswith("_")}

    params = Path(log_dir) / "params"
    params.mkdir(parents=True, exist_ok=True)
    env = class_to_dict(env_cfg)
    # Plain nested classes are skipped by class_to_dict; record them explicitly.
    for name in ("commands", "gait", "constraints", "rewards", "noise", "scan"):
        env[name] = plain(getattr(type(env_cfg), name))
    dump_yaml(str(params / "env.yaml"), env)
    dump_yaml(str(params / "agent.yaml"), agent_cfg)
    dump_yaml(str(params / "args.yaml"), vars(args))
