# B2 50 Hz: train · play · deploy

**항상 실행 파일이 있는 `RL_ws_50hz/scripts/rsl_rl` 폴더에서 실행한다.**
새 터미널에서는 맨 아래 [공통 환경 설정](#공통-환경-설정)을 한 번 실행한 뒤 아래 명령을 사용한다.
`RUN`과 `model_5000.pt`는 실제 학습 폴더명과 체크포인트 파일명으로 바꾼다.

## 자주 쓰는 명령

| 작업 | 명령 |
| --- | --- |
| 새 학습 | `python train_b2.py --headless` |
| 최신 체크포인트에서 추가 학습 | `python train_b2.py --headless --resume --max_iterations 5000` |
| History encoder 최신 모델 재생 | `python play_b2.py --history_encoder` |
| History encoder 재생 + ONNX 내보내기 | `python play_b2.py --history_encoder --convert_onnx` |
| CENet 최신 모델 재생 | `python play_b2.py` |
| CENet 배포 묶음 내보내기 | `python deploy.py` |

**현재 학습 코드는 history encoder 설정이다.** CENet 재생·deploy 명령은 소스의 네트워크 설정도 CENet 체크포인트와 맞아야 한다. `--history_encoder`는 play 옵션이며, 학습 네트워크를 전환하는 옵션이 아니다. 아래 [네트워크 선택](#네트워크-선택)을 참고한다.

## Train

기본 task는 `B2`, RSL-RL 구현은 `constraints`, 환경 수는 4096개, 학습량은 50,000 iterations다.

```bash
# 새 학습: 현재 선택된 네트워크로 시작
python train_b2.py --headless --num_envs 4096 --max_iterations 50000

# 해당 네트워크의 최신 run / 최신 checkpoint에서 5,000 iterations 추가
python train_b2.py --headless --resume --max_iterations 5000

# 특정 history encoder checkpoint에서 이어서 학습
python train_b2.py --headless --resume \
  --checkpoint logs/rsl_rl/b2_constraints_histencoder/RUN/model_5000.pt \
  --max_iterations 5000
```

이어 학습 결과는 새 날짜·시간의 run 폴더에 저장된다. `--checkpoint`로 이어 학습하려면 `--resume`도 함께 지정한다.
특정 run의 최신 모델을 선택할 때는 `--resume --load_run RUN`을 사용한다.

자주 조절하는 옵션은 `--num_envs`, `--max_iterations`, `--seed`다. 화면이 필요하면 `--headless`를 뺀다.
평지/험지는 CLI 옵션이 아니라 [b2_lab_env_cfg.py](../../source/B2_Lab/B2_Lab/tasks/direct/b2_lab/b2_lab_env_cfg.py)의 terrain 설정으로 결정된다.

## Play

기본 환경 수는 1개다. `--checkpoint`를 생략하면 선택된 실험 폴더에서 최신 run의 최신 체크포인트를 찾는다.

```bash
# History encoder 최신 모델
python play_b2.py --history_encoder

# 여러 환경에서 재생
python play_b2.py --history_encoder --num_envs 16

# 특정 모델 재생
python play_b2.py --history_encoder \
  --checkpoint logs/rsl_rl/b2_constraints_histencoder/RUN/model_5000.pt

# 재생하면서 ONNX 내보내기
python play_b2.py --history_encoder --convert_onnx
```

- 특정 run의 최신 모델: `python play_b2.py --history_encoder --load_run RUN`
- CENet: CENet용 소스 설정에서 `--history_encoder`를 빼고 실행한다.
- `--checkpoint`로 경로를 주면 자동 최신 검색보다 우선한다.
- `--convert_onnx` 출력: `logs/rsl_rl/1exported/RUN/policy.onnx`
- 재생 플롯: 선택한 체크포인트의 run 폴더 아래 `play_plots/`

CENet actor 입력은 68차원, 현재 history encoder actor 입력은 84차원이다.
`actor.0.weight`에서 `68 ↔ 84` 불일치가 나오면 체크포인트와 네트워크 설정/옵션이 서로 다른 것이다. `--history_encoder`가 기존 CENet 모델을 변환해 주지는 않는다.

## Deploy — 배포 파일 내보내기

`deploy.py`는 ONNX·TorchScript·설정을 묶어 내보내는 스크립트다. 로봇을 구동하거나 파일을 로봇으로 전송하지 않는다. 항상 headless로 실행된다.

**현재 `deploy.py`는 CENet 전용이며 `--history_encoder`를 지원하지 않는다.** CENet용 소스 설정과 체크포인트가 필요하다. History encoder의 ONNX 파일만 필요하면 위의 `play_b2.py --history_encoder --convert_onnx`를 사용한다. 이 명령은 deploy의 전체 배포 묶음을 만들지는 않는다.

```bash
# b2_constraints의 최신 CENet checkpoint를 배포 묶음으로 내보내기
python deploy.py

# 특정 CENet checkpoint 지정
python deploy.py \
  --checkpoint logs/rsl_rl/b2_constraints/RUN/model_5000.pt

# 출력 폴더까지 지정
python deploy.py \
  --checkpoint logs/rsl_rl/b2_constraints/RUN/model_5000.pt \
  --output-dir ./exported/b2_cenet
```

기본 출력 폴더는 체크포인트 옆의 `RUN_export/`다.

```text
logs/rsl_rl/b2_constraints/RUN/RUN_export/
├── policy.onnx
├── policy.pt
├── obs_mean.txt
├── obs_std.txt
└── params/
    ├── env.yaml
    ├── env.pkl
    ├── agent.yaml
    └── agent.pkl
```

다른 실험 폴더의 CENet 모델을 자동 검색하려면 `--experiment_name 폴더명`을 사용한다.
Deploy에서 특정 run을 지정할 때는 `--checkpoint`를 사용한다. 현재 deploy의 최신 검색은 `--load_run`을 사용하지 않는다.

## 로그 경로와 최신 모델 선택

이 문서의 실행 위치 기준으로 모든 상대 경로의 시작점은 다음과 같다.

```text
/home/js/b2_workspace/RL_ws_50hz/scripts/rsl_rl/
└── logs/rsl_rl/
    ├── b2_constraints/               # CENet 학습 및 기본 play/deploy 검색
    ├── b2_constraints_histencoder/   # History encoder 학습 및 play --history_encoder 검색
    └── 1exported/                    # play --convert_onnx 출력
```

| 명령 | 기본 저장/검색 위치 |
| --- | --- |
| Train: CENet | `./logs/rsl_rl/b2_constraints/` |
| Train: history encoder | `./logs/rsl_rl/b2_constraints_histencoder/` |
| Train `--resume` | 현재 학습 네트워크의 실험 폴더 |
| Play | `./logs/rsl_rl/b2_constraints/` |
| Play `--history_encoder` | `./logs/rsl_rl/b2_constraints_histencoder/` |
| Deploy | `deploy.py` 옆의 `logs/rsl_rl/b2_constraints/` |

Train과 play는 **현재 작업 폴더(CWD)** 기준이다. 다른 폴더에서 실행하면 다른 `logs/`를 사용한다.
Deploy의 기본 검색은 **스크립트 위치** 기준이라 CWD가 달라도 위 위치를 사용한다. 상대 `--output-dir`은 CWD 기준이다.
따라서 항상 이 폴더로 이동해서 실행하면 저장/검색 위치가 일치한다.

예전에 `RL_ws_50hz` 루트에서 학습한 모델은 `RL_ws_50hz/logs/`에 있을 수 있다. 이 폴더의 최신 검색에는 포함되지 않으므로, 필요하면 그 체크포인트의 절대 경로를 `--checkpoint`로 지정한다. 기존 모델은 자동 이동하지 않는다.

## 네트워크 선택

Train에는 `--history_encoder` 옵션이 없다. 실제 import된 PPO를 보고 저장 폴더를 자동 선택한다.

| 설정 파일 | History encoder | CENet |
| --- | --- | --- |
| [algorithms/__init__.py](../../source/rsl_rl_constraints/rsl_rl/algorithms/__init__.py) | `from .ppo_historyencoder import PPO` | `from .ppo_cnet import PPO` |
| [b2_lab_env_cfg.py](../../source/B2_Lab/B2_Lab/tasks/direct/b2_lab/b2_lab_env_cfg.py) | `num_actor_obs = num_proprio + num_vel_latent + num_priv_encoder_latent` (84) | `num_actor_obs = num_proprio + num_vel_latent + num_cenet_latent` (68) |
| [auxiliary_networks.py](../../source/rsl_rl_constraints/rsl_rl/modules/auxiliary_networks.py) | History용 생성부와 `infer_velocity`, `infer_priv_latent` 활성화 | CENet 생성부와 `cenet_infer`, `cenet_forward_train` 활성화 |

Import만 바꾸면 전환이 끝나는 구조가 아니다. 보조 네트워크 생성부도 체크포인트와 맞춰야 한다. 현재 history 구성에는 `height_encoder`도 생성되어 체크포인트에 포함된다. 네트워크가 달라지면 기존 체크포인트를 그대로 resume할 수 없다.

## 공통 환경 설정

현재 머신에서 새 터미널을 열었을 때 한 번 실행한다. 이후에는 위의 짧은 명령만 사용한다.

```bash
source /home/js/miniforge3/etc/profile.d/conda.sh
conda activate env_isaaclab_50gpu
cd /home/js/b2_workspace/RL_ws_50hz/scripts/rsl_rl

# 다른 워크스페이스의 B2_Lab 대신 이 프로젝트를 우선 사용
export PYTHONPATH="/home/js/b2_workspace/RL_ws_50hz/source/B2_Lab${PYTHONPATH:+:$PYTHONPATH}"
```

Isaac Lab이 설치된 기존 conda 환경을 사용하는 기준이다. RSL-RL 소스 경로는 실행 스크립트가 직접 선택하므로 별도의 `PYTHONPATH` 추가가 필요 없다.
현재 train/play/deploy는 `RL_ws_50hz/.env`를 자동으로 읽지 않는다.
