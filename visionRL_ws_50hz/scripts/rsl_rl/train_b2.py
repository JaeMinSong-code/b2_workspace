"""Train the B2 parkour teacher with PPO."""

import argparse

import runtime
from isaaclab.app import AppLauncher
import cli_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=50000)
parser.add_argument("--terrain", action=argparse.BooleanOptionalAction, default=True,
                    help="Curriculum obstacle terrain (default). Use --no-terrain for a plain plane.")
cli_args.add_rsl_rl_args(parser, training=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
from B2_Lab.tasks.direct.b2_lab.agents.rsl_rl_ppo_cfg import B2LabPPORunnerCfg
from B2_Lab.tasks.direct.b2_lab.b2_lab_env_cfg import B2LabEnvCfg
from B2_Lab.tasks.direct.b2_lab.agents.vecenv_wrapper import RslRlVecEnvWrapper
import B2_Lab.tasks  # noqa: F401


def main():
    agent_cfg = cli_args.update_rsl_rl_cfg(B2LabPPORunnerCfg(), args_cli)
    env_cfg = runtime.configure_env(B2LabEnvCfg(), args_cli)
    checkpoint = None
    if args_cli.resume:
        checkpoint = runtime.resolve_checkpoint(args_cli.checkpoint, agent_cfg.experiment_name, agent_cfg.load_run)
    elif args_cli.checkpoint:
        parser.error("--checkpoint requires --resume when training")
    log_dir = runtime.new_run_dir(agent_cfg.experiment_name, args_cli.run_name)
    runtime.save_run_config(log_dir, env_cfg, agent_cfg, args_cli)
    print(f"[INFO] Training output: {log_dir}")
    env = RslRlVecEnvWrapper(gym.make(runtime.TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = None
    try:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
        if checkpoint is not None:
            runner.load(str(checkpoint))
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    finally:
        if runner is not None:
            runner.close()
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
