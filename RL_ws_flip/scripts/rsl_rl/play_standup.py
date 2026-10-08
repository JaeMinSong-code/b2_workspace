"""B2 모드전환(4족정지↔두발보행) 멀티크리틱 정책 재생.

사용 예:
  # 최신 체크포인트 자동 선택, 두발 모드로 전진 보행 테스트
  python scripts/rsl_rl/play_standup.py --num_envs 4 --mode biped --vx 0.4
  # 4족 정지 모드
  python scripts/rsl_rl/play_standup.py --num_envs 4 --mode quad

키보드(창 포커스 시): 1=4족모드, 2=두발모드, W/S=전후, A/D=좌우, Q/E=회전, X=명령정지
"""

import argparse
import glob
import os
import re
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play B2 standup/mode-switch (multi-critic PPO).")
parser.add_argument("--num_envs", type=int, default=4, help="Number of environments.")
parser.add_argument("--task", type=str, default="B2-Standup-MultiCritic", help="Task name.")
parser.add_argument("--checkpoint", type=str, default=None, help="체크포인트(.pt). 생략 시 최신 자동 선택.")
parser.add_argument("--log_root", type=str, default=None, help="체크포인트 탐색 루트.")
parser.add_argument("--mode", type=str, default="biped", choices=["quad", "biped"], help="초기 모드.")
parser.add_argument("--vx", type=float, default=0.0, help="전후 속도 명령 [m/s] (두발).")
parser.add_argument("--vy", type=float, default=0.0, help="좌우 속도 명령 [m/s] (두발).")
parser.add_argument("--wz", type=float, default=0.0, help="회전 속도 명령 [rad/s] (두발).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import gymnasium as gym

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../source/rsl_rl_multi_critic"))

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import B2_Lab.tasks  # noqa: F401, E402
from B2_Lab.tasks.direct.b2_standup.agents.rsl_rl_ppo_cfg import B2StandupPPORunnerCfg  # noqa: E402
from B2_Lab.tasks.direct.b2_standup.b2_standup_env_cfg import B2StandupEnvCfg  # noqa: E402
from B2_Lab.tasks.direct.b2_standup.agents.vecenv_wrapper import RslRlMultiCriticVecEnvWrapper  # noqa: E402


def _model_iter(path: str) -> int:
    m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
    return int(m.group(1)) if m else -1


def find_latest_checkpoint(experiment_name: str, log_root: str | None) -> str:
    if log_root is not None:
        candidates = [log_root]
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join("logs", "rsl_rl", experiment_name),
            os.path.join(here, "logs", "rsl_rl", experiment_name),
        ]
    root = next((c for c in candidates if os.path.isdir(c)), None)
    if root is None:
        raise FileNotFoundError(f"체크포인트 루트를 찾지 못함. 시도: {candidates}. --checkpoint 로 지정하세요.")
    run_dirs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not run_dirs:
        raise FileNotFoundError(f"'{root}' 아래 런 디렉토리 없음.")
    latest_run = max(run_dirs, key=os.path.getmtime)
    models = glob.glob(os.path.join(latest_run, "model_*.pt"))
    if not models:
        raise FileNotFoundError(f"'{latest_run}' 에 model_*.pt 없음.")
    return max(models, key=_model_iter)


class Controller:
    """런타임 모드/명령 상태. 키보드 콜백이 갱신한다."""

    def __init__(self, mode, vx, vy, wz):
        self.is_standing = 1.0 if mode == "biped" else 0.0
        self.cmd = [vx, vy, wz]

    def on_key(self, event):
        import carb
        if event.type != carb.input.KeyboardEventType.KEY_PRESS and event.type != carb.input.KeyboardEventType.KEY_REPEAT:
            return True
        k = event.input.name
        step = 0.2
        if k == "KEY_1":
            self.is_standing = 0.0
        elif k == "KEY_2":
            self.is_standing = 1.0
        elif k == "W":
            self.cmd[0] += step
        elif k == "S":
            self.cmd[0] -= step
        elif k == "A":
            self.cmd[1] += step
        elif k == "D":
            self.cmd[1] -= step
        elif k == "Q":
            self.cmd[2] += step
        elif k == "E":
            self.cmd[2] -= step
        elif k == "X":
            self.cmd = [0.0, 0.0, 0.0]
        return True


def main():
    agent_cfg = B2StandupPPORunnerCfg()
    checkpoint = args_cli.checkpoint or find_latest_checkpoint(agent_cfg.experiment_name, args_cli.log_root)
    print(f"[INFO] Loading checkpoint: {os.path.abspath(checkpoint)}")

    env_cfg = B2StandupEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.events = None  # 재생 시 DR 비활성화

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlMultiCriticVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device="cuda:0")

    ctrl = Controller(args_cli.mode, args_cli.vx, args_cli.vy, args_cli.wz)
    # 키보드 구독(가능하면). 실패해도 CLI 고정값으로 동작.
    try:
        import carb
        import omni.appwindow
        appwindow = omni.appwindow.get_default_app_window()
        kb = appwindow.get_keyboard()
        iface = carb.input.acquire_input_interface()
        iface.subscribe_to_keyboard_events(kb, ctrl.on_key)
        print("[INFO] 키보드 제어 활성: 1=4족 2=두발 W/S=전후 A/D=좌우 Q/E=회전 X=정지")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] 키보드 구독 실패({e}). CLI 고정값 사용.")

    unwrapped = env.unwrapped
    obs, _ = env.get_observations()
    while simulation_app.is_running():
        with torch.inference_mode():
            # 런타임 모드/명령 주입 (리셋 샘플링 덮어쓰기)
            unwrapped.is_standing[:] = ctrl.is_standing
            unwrapped.commands[:, 0] = ctrl.cmd[0]
            unwrapped.commands[:, 1] = ctrl.cmd[1]
            unwrapped.commands[:, 2] = ctrl.cmd[2]

            actions = policy(obs)
            obs_dict, _, _, _ = env.step(actions)
            obs = obs_dict["observations"]["policy"]

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
