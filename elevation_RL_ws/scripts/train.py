"""Train the B2 elevation-map locomotion policy with PPO."""

import argparse

import common
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=50000)
common.add_run_args(parser, training=True)
common.add_env_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.checkpoint and not args_cli.resume:
    parser.error("--checkpoint requires --resume when training")
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
from b2_elevation.agent_cfg import B2ElevationPPORunnerCfg
from b2_elevation.env_cfg import B2ElevationEnvCfg
from b2_elevation.vecenv_wrapper import ConstraintTrainingWrapper


def main():
    agent_cfg = common.update_agent_cfg(B2ElevationPPORunnerCfg(), args_cli)
    env_cfg = common.configure_env(B2ElevationEnvCfg(), args_cli)
    checkpoint = None
    if args_cli.resume:
        checkpoint = common.resolve_checkpoint(args_cli.checkpoint, agent_cfg.experiment_name, agent_cfg.load_run)
    log_dir = common.new_run_dir(agent_cfg.experiment_name, args_cli.run_name)
    common.save_run_config(log_dir, env_cfg, agent_cfg, args_cli)
    print(f"[INFO] Training output: {log_dir}", flush=True)
    env = ConstraintTrainingWrapper(gym.make(common.TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
    try:
        if checkpoint is not None:
            print(f"[INFO] Resuming from: {checkpoint}", flush=True)
            runner.load(str(checkpoint))
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    finally:
        if runner.writer is not None:
            runner.writer.close()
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
