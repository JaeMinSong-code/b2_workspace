"""Headless per-terrain evaluation of a checkpoint.

Reports, for each terrain type, how many episodes ended in a fall and the mean
velocity-tracking error, for the two latent paths of the same network:
  history     proprio-history encoder (what is exported and deployed)
  privileged  privileged encoder (what PPO rollouts use during training)

Example:
  python scripts/evaluate.py --headless --only pyramid_stairs --level 9
"""

import argparse

import common
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--modes", nargs="+", default=None, choices=["history", "privileged"])
parser.add_argument("--num_envs", type=int, default=200)
parser.add_argument("--seconds", type=float, default=60.0, help="Simulated time per mode.")
parser.add_argument("--only", nargs="*", default=None, help="Terrain type names to evaluate (default: all).")
parser.add_argument("--level", type=int, choices=range(10), default=None,
                    help="Pin every terrain to this level (default: spread 0..9).")
parser.add_argument("--seed", type=int, default=1)
common.add_run_args(parser)
common.add_env_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if not args_cli.terrain:
    parser.error("evaluate.py reports per-terrain results and needs --terrain")
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
from b2_elevation.agent_cfg import B2ElevationPPORunnerCfg
from b2_elevation.env_cfg import B2ElevationEnvCfg
from b2_elevation.vecenv_wrapper import RslRlVecEnvWrapper
from policy_io import ConstraintInference, load_policy


def evaluate(env, policy, hist_encoding, steps):
    """Return {terrain: dict(envs, episodes, falls, lin_error, yaw_error)}."""
    base = env.unwrapped
    names = base.terrain_column_names
    column = base._terrain.terrain_types
    num_columns = len(names)
    episodes = torch.zeros(num_columns, device=base.device)
    falls = torch.zeros_like(episodes)
    lin_error = torch.zeros(base.num_envs, device=base.device)
    yaw_error = torch.zeros_like(lin_error)
    obs, _ = env.get_observations()
    for _ in range(steps):
        obs, _, dones, _ = env.step(policy.act_inference(obs, hist_encoding=hist_encoding))
        done = dones.bool()
        episodes.index_add_(0, column[done], torch.ones_like(column[done], dtype=torch.float))
        fell = done & base.reset_terminated
        falls.index_add_(0, column[fell], torch.ones_like(column[fell], dtype=torch.float))
        robot = base._robot.data
        lin_error += torch.norm(base._commands[:, :2] - robot.root_lin_vel_b[:, :2], dim=1)
        yaw_error += (base._commands[:, 2] - robot.root_ang_vel_b[:, 2]).abs()
    result = {}
    for name in dict.fromkeys(names):
        columns = torch.tensor([c for c, n in enumerate(names) if n == name], device=base.device)
        envs = torch.isin(column, columns)
        if envs.any():
            result[name] = dict(envs=int(envs.sum()), episodes=int(episodes[columns].sum()),
                                falls=int(falls[columns].sum()),
                                lin_error=float(lin_error[envs].mean() / steps),
                                yaw_error=float(yaw_error[envs].mean() / steps))
    return result


def main():
    agent_cfg = B2ElevationPPORunnerCfg()
    env_cfg = common.configure_env(B2ElevationEnvCfg(), args_cli)
    env_cfg.terrain_curriculum = False
    checkpoint = common.resolve_checkpoint(args_cli.checkpoint, args_cli.experiment_name, args_cli.load_run)
    policy = load_policy(checkpoint, env_cfg.sim.device)
    modes = args_cli.modes or (["history"] if isinstance(policy, ConstraintInference) else ["history", "privileged"])
    env = RslRlVecEnvWrapper(gym.make(common.TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    steps = round(args_cli.seconds / env.unwrapped.step_dt)
    try:
        report = {}
        for mode in modes:
            # Whole loop in inference mode: env buffers touched by step() become inference tensors.
            with torch.inference_mode():
                common.spread_over_terrain(env.unwrapped, args_cli.only, args_cli.level)
                report[mode] = evaluate(env, policy, mode == "history", steps)
            print(f"[INFO] finished mode {mode}", flush=True)
        print("\n" + "=" * 96)
        print(checkpoint)
        print(f"{args_cli.seconds:.0f} s per mode, {env.num_envs} envs, level={args_cli.level}, noise={args_cli.noise}, scan_noise={args_cli.scan_noise}")
        for mode, result in report.items():
            print(f"\n[{mode}]")
            for name, r in result.items():
                print(f"  {name:20s} envs={r['envs']:4d} episodes={r['episodes']:4d} falls={r['falls']:4d} "
                      f"|v_err|={r['lin_error']:.3f} m/s  |wz_err|={r['yaw_error']:.3f} rad/s")
        print("=" * 96, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()  # Kit shutdown can otherwise hide the failure
        raise
    finally:
        simulation_app.close()
