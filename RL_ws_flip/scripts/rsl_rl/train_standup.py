"""B2 두발서기 + 넘어짐 복구 (멀티크리틱 PPO) 학습 스크립트.

사용 예:
  python scripts/rsl_rl/train_standup.py --num_envs 4096 --headless
  python scripts/rsl_rl/train_standup.py --num_envs 64            # 스모크 테스트(디버그)
"""

import argparse
import os
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train B2 standup (multi-critic PPO).")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments.")
parser.add_argument("--task", type=str, default="B2-Standup-MultiCritic", help="Task name.")
parser.add_argument("--seed", type=int, default=42, help="Environment seed.")
parser.add_argument("--max_iterations", type=int, default=50000, help="Training iterations.")
parser.add_argument("--resume_path", type=str, default=None, help="Checkpoint(.pt) to resume from.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym

# 멀티크리틱 rsl_rl 라이브러리를 'rsl_rl' 로 사용
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../source/rsl_rl_multi_critic"))
print("[INFO] Using rsl_rl_multi_critic library")

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import B2_Lab.tasks  # noqa: F401, E402  (gym 등록 트리거)
from B2_Lab.tasks.direct.b2_standup.agents.rsl_rl_ppo_cfg import B2StandupPPORunnerCfg  # noqa: E402
from B2_Lab.tasks.direct.b2_standup.b2_standup_env_cfg import B2StandupEnvCfg  # noqa: E402
from B2_Lab.tasks.direct.b2_standup.agents.vecenv_wrapper import RslRlMultiCriticVecEnvWrapper  # noqa: E402


def main():
    agent_cfg = B2StandupPPORunnerCfg()
    agent_cfg.max_iterations = args_cli.max_iterations

    env_cfg = B2StandupEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlMultiCriticVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    log_dir = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(log_dir, exist_ok=True)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device="cuda:0")
    if args_cli.resume_path is not None:
        print(f"[INFO] Resuming from {args_cli.resume_path}")
        runner.load(args_cli.resume_path)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
