import argparse
import os
from datetime import datetime

from isaaclab.app import AppLauncher
import cli_args  # isort: skip
from policy_architecture import configure_policy_architecture

# add argparse arguments
parser = argparse.ArgumentParser(description="Train B2 Lab with RSL-RL.")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="B2", help="Name of the task.")
parser.add_argument("--seed", type=int, default=42, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=50000, help="RL Policy training iterations.")
parser.add_argument("--history_encoder", action="store_true",
                    help="history encoder + scan reconstruction 사용. 기본은 CENet.")
parser.add_argument("--rsl_rl_type", type=str, default="constraints", choices=["original", "constraints"],
                    help="Choose RSL-RL library: 'original' for rsl_rl, 'constraints' for rsl_rl_constraints")
parser.add_argument("--walk_mode", type=int, default=1, choices=[0, 1],
                    help="MTD teacher mode: 0=flat(이쁜 보행) reward set, 1=rough(험지) reward set. "
                         "proprio obs 맨 뒤 mode 비트도 이 값으로 고정된다.")
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.history_encoder and args_cli.rsl_rl_type != "constraints":
    parser.error("--history_encoder requires --rsl_rl_type constraints")
if not hasattr(args_cli, "task") or args_cli.task is None:
    args_cli.task = "B2"
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import sys

# 동적으로 RSL-RL 라이브러리 선택
if args_cli.rsl_rl_type == "constraints":
    # 원본 rsl_rl 사용
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../source/rsl_rl_constraints"))
    print("[INFO] Using rsl_rl_constraints rsl_rl library")
else:
    # rsl_rl_constraints 사용 (기본값)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../source/rsl_rl_2.3.3"))
    print("[INFO] Using rsl_rl_2.3.3 library")

from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_tasks.utils import get_checkpoint_path
from B2_Lab.tasks.direct.b2_lab.agents.rsl_rl_ppo_cfg import B2LabFlatPPORunnerCfg
from B2_Lab.tasks.direct.b2_lab.b2_lab_env_cfg import B2LabFlatEnvCfg
from B2_Lab.tasks.direct.b2_lab.agents.vecenv_wrapper import RslRlVecEnvWrapper
import B2_Lab.tasks  # noqa: F401


def main():
    # task가 정의되지 않았으면 'B2'로 설정
    if not hasattr(args_cli, "task") or args_cli.task is None:
        args_cli.task = "B2"
    # create configuration
    agent_cfg = B2LabFlatPPORunnerCfg()
    agent_cfg.seed = args_cli.seed
    agent_cfg.max_iterations = args_cli.max_iterations
    history_encoder = args_cli.history_encoder
    agent_cfg.experiment_name = f"b2_{args_cli.rsl_rl_type}"
    if history_encoder:
        agent_cfg.experiment_name += "_histencoder"

    # create environment configuration
    env_cfg = B2LabFlatEnvCfg()
    # MTD: teacher 모드 선택(0=평지/이쁜, 1=험지). 로그도 모드별로 분리한다.
    env_cfg.walk_mode = args_cli.walk_mode
    env_cfg.randomize_mode = False  # teacher 학습은 단일 모드 고정
    agent_cfg.experiment_name += "_flat" if args_cli.walk_mode == 0 else "_rough"
    print(f"[INFO] MTD walk_mode={args_cli.walk_mode} "
          f"({'flat/pretty' if args_cli.walk_mode == 0 else 'rough'}) reward set")
    if args_cli.rsl_rl_type == "constraints":
        configure_policy_architecture(env_cfg, agent_cfg, history_encoder=history_encoder)
        print(f"[INFO] Policy architecture: {agent_cfg.policy_architecture} (actor input: {env_cfg.num_actor_obs})")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Save and resume within the selected network's experiment directory.
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Experiment log directory: {log_root_path}")

    # --resume 시 이어서 학습할 checkpoint 경로를 새 log_dir 생성 전에 먼저 확정한다.
    # (새 run 폴더를 먼저 만들면 그 빈 폴더가 '최신 run'으로 잡혀 검색이 실패함)
    resume_path = None
    # MTD Phase 2: 험지 teacher는 지정 없으면 '가장 최신 평지 teacher'에서 자동 이어서 학습.
    if args_cli.walk_mode == 1 and not args_cli.resume and not args_cli.checkpoint:
        flat_root = os.path.abspath(os.path.join(
            "logs", "rsl_rl", agent_cfg.experiment_name.replace("_rough", "_flat")))
        try:
            resume_path = get_checkpoint_path(flat_root, ".*", "model_.*.pt")
            print(f"[INFO] MTD Phase2: 최신 평지 teacher에서 자동 resume → {resume_path}")
        except Exception as e:
            print(f"[WARN] 평지 teacher 체크포인트 없음({flat_root}) → 처음부터 학습. ({e})")
    elif args_cli.resume:
        if args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            # 지정 없으면 가장 최신 run 폴더의 최신 checkpoint를 사용
            load_run = args_cli.load_run if args_cli.load_run is not None else ".*"
            resume_path = get_checkpoint_path(log_root_path, load_run, "model_.*.pt")
        print(f"[INFO] Resuming training from checkpoint: {resume_path}")

    log_dir = os.path.join(log_root_path, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(log_dir, exist_ok=True)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device="cuda:0")

    if resume_path is not None:
        runner.load(resume_path)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
