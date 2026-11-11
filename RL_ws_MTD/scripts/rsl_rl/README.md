# B2 50 Hz: train · play · deploy

**항상 실행 파일이 있는 `RL_ws_50hz/scripts/rsl_rl` 폴더에서 실행한다.**
새 터미널에서는 맨 아래 [공통 환경 설정](#공통-환경-설정)을 한 번 실행한 뒤 아래 명령을 사용한다.
`RUN`과 `model_5000.pt`는 실제 학습 폴더명과 체크포인트 파일명으로 바꾼다.

## 자주 쓰는 명령

| 작업 | 명령 |
| --- | --- |
| CENet 새 학습 | `python train_b2.py --headless` |
| History encoder 새 학습 | `python train_b2.py --history_encoder --headless` |
| 최신 체크포인트에서 추가 학습 | `python train_b2.py --headless --resume --max_iterations 5000` |
| History encoder 최신 모델 재생 | `python play_b2.py --history_encoder` |
| History encoder 재생 + ONNX 내보내기 | `python play_b2.py --history_encoder --convert_onnx` |
| History encoder 배포 묶음 내보내기 | `python deploy.py --history_encoder` |
| CENet 최신 모델 재생 | `python play_b2.py` |
| CENet 배포 묶음 내보내기 | `python deploy.py` |

**Train/play/deploy 모두 기본값은 CENet이고, `--history_encoder`를 주면 history encoder를 선택한다.** 소스의 import나 주석을 바꿀 필요가 없다. 이 옵션은 네트워크·PPO 선택과 actor 입력 차원을 바꾸며 reward/cost/지형 설정은 동일하다.

## Train

기본 task는 `B2`, RSL-RL 구현은 `constraints`, 환경 수는 4096개, 학습량은 50,000 iterations다.

```bash
# CENet 새 학습
python train_b2.py --headless --num_envs 4096 --max_iterations 50000

# History encoder 새 학습
python train_b2.py --history_encoder --headless --num_envs 4096 --max_iterations 50000

# CENet 최신 run / 최신 checkpoint에서 5,000 iterations 추가
python train_b2.py --headless --resume --max_iterations 5000

# 특정 history encoder checkpoint에서 이어서 학습
python train_b2.py --history_encoder --headless --resume \
  --checkpoint logs/rsl_rl/b2_constraints_histencoder/RUN/model_5000.pt \
  --max_iterations 5000
```

이어 학습 결과는 새 날짜·시간의 run 폴더에 저장된다. `--checkpoint`로 이어 학습하려면 `--resume`도 함께 지정한다.
특정 run의 최신 모델을 선택할 때는 `--resume --load_run RUN`을 사용한다.

자주 조절하는 옵션은 `--num_envs`, `--max_iterations`, `--seed`다. 화면이 필요하면 `--headless`를 뺀다.
평지/험지는 CLI 옵션이 아니라 [b2_lab_env_cfg.py](../../source/B2_Lab/B2_Lab/tasks/direct/b2_lab/b2_lab_env_cfg.py)의 terrain 설정으로 결정된다.

### History encoder + scan 보조 학습

`--history_encoder`에서는 `history(490) → latent(32) → actor`에 height decoder
`32 → 64 → 128 → 121`을 붙여 `PPO actor loss + 0.5 × height MSE`로 함께 학습한다.
타깃은 같은 시점의 clean `height_obs` (센서 높이 − 지면 높이 − 0.5m, [-1, 1] clip)다.
Decoder는 학습에만 사용하며 actor 입력은 기존 84차원, 추론 입력은 proprio/history 그대로다.
TensorBoard의 `Loss/height_reconstruction`은 계수를 곱하기 전 MSE다.
CENet은 기존 velocity + next-observation reconstruction + KL 학습을 사용하며 height 보조 loss를 적용하지 않는다.

- [agents/rsl_rl_ppo_cfg.py](../../source/B2_Lab/B2_Lab/tasks/direct/b2_lab/agents/rsl_rl_ppo_cfg.py)의
  `HistoryEncoderPPOCfg.height_loss_coef`: 기본 `0.5`, `0`이면 PPO-only.
- [b2_lab_env_cfg.py](../../source/B2_Lab/B2_Lab/tasks/direct/b2_lab/b2_lab_env_cfg.py)의
  `rewards.terrain_orientation_use_scan_gate`: 기본 `True`, `False`이면 기존 타일 라벨 게이트.
- `terrain_orientation_scan_radius=0.6`: 몸 중심 수평 반경 [m]. 이 안의 유효 ray world-z
  최댓값−최솟값을 사용하므로 경사도 포함된다. 평면 피팅으로 경사를 제거하지 않는다.
- 높이차가 `terrain_orientation_rough_enter=0.04` 이상이면 pitch 벌점을 풀고,
  `terrain_orientation_rough_exit=0.03` 이하이면 roll/pitch 수평 벌점을 복구한다.
  사이 구간은 직전 상태를 유지한다. Reset 후 첫 유효 scan은 enter 기준으로 판정한다.
  유효 ray가 3개 미만이면 pitch 벌점을 풀고, 다음 유효 scan에서 다시 판정한다.

평지 orientation 가중치는 roll/pitch 각각 -50, 험지에서는 roll -10, pitch 0이다.
다른 보상(예: 각속도)은 계속 적용된다. Scan 게이트는 접촉 전에 전환될 수 있으며,
blind history로 아직 밟지 않은 지형을 정확히 복원하거나 접촉 순간 전환을 보장하지 않는다.
기본 반경·임계값·loss 계수는 학습 결과를 보고 조절할 실험 시작값이다.

기존 **history encoder** 체크포인트는 동일한 `--resume` 명령으로 이어받는다.
Decoder 전체가 없는 경우만 새로 초기화하며 기존 actor/encoder의 Adam 상태와 학습률은 보존한다.
일부 가중치만 누락됐거나 CENet 등 구조가 다른 체크포인트는 허용하지 않는다.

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
- CENet: `--history_encoder`를 빼고 실행한다.
- `--checkpoint`로 경로를 주면 자동 최신 검색보다 우선한다.
- `--convert_onnx` 출력: `logs/rsl_rl/1exported/RUN/policy.onnx`
- 재생 플롯: 선택한 체크포인트의 run 폴더 아래 `play_plots/`

CENet actor 입력은 68차원, 현재 history encoder actor 입력은 84차원이다.
`actor.0.weight`에서 `68 ↔ 84` 불일치가 나오면 체크포인트와 네트워크 설정/옵션이 서로 다른 것이다. `--history_encoder`가 기존 CENet 모델을 변환해 주지는 않는다.

## Deploy — 배포 파일 내보내기

`deploy.py`는 ONNX·TorchScript·설정을 묶어 내보내는 스크립트다. 로봇을 구동하거나 파일을 로봇으로 전송하지 않는다. 항상 headless로 실행된다.

`python deploy`도 `python deploy.py`와 동일하게 실행되며, 모든 CLI 옵션을 그대로 전달한다.

현재 history encoder 모델은 `--history_encoder`로 내보낸다. 기본 검색 폴더는
`logs/rsl_rl/b2_constraints_histencoder/`이며 최신 run의 가장 높은 iteration을 선택한다.
이 옵션은 CLI 실행 인자이므로 별도 셸 환경 변수 설정은 필요 없다.
옵션을 생략하면 CENet 네트워크와 체크포인트 경로를 선택한다.

History 배포 모델은 `history → velocity estimator + history encoder → actor`를 포함한다.
입력은 `[batch, 490]` (49차원 × 10프레임, 오래된 순서부터), 출력은 `[batch, 12]`다.
학습용 height decoder는 배포 모델에 포함하지 않으며, decoder가 없는 이전 history 체크포인트도 지원한다.
`params/env.yaml`의 `deployment.model.architecture`에 선택한 구조를 기록한다.

```bash
# 최신 history encoder checkpoint를 배포 묶음으로 내보내기
python deploy.py --history_encoder

# 특정 history encoder checkpoint와 출력 폴더 지정
python deploy.py --history_encoder \
  --checkpoint logs/rsl_rl/b2_constraints_histencoder/RUN/model_5000.pt \
  --output-dir ./exported/b2_history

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

다른 실험 폴더의 모델을 자동 검색하려면 `--experiment_name 폴더명`을 사용한다.
Deploy에서 특정 run을 지정할 때는 `--checkpoint`를 사용한다. 현재 deploy의 최신 검색은 `--load_run`을 사용하지 않는다.

## 로그 경로와 최신 모델 선택

이 문서의 실행 위치 기준으로 모든 상대 경로의 시작점은 다음과 같다.

```text
/home/js/b2_workspace/RL_ws_50hz/scripts/rsl_rl/
└── logs/rsl_rl/
    ├── b2_constraints/               # CENet 학습 및 기본 play/deploy 검색
    ├── b2_constraints_histencoder/   # History encoder 학습 및 play/deploy --history_encoder 검색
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
| Deploy `--history_encoder` | `deploy.py` 옆의 `logs/rsl_rl/b2_constraints_histencoder/` |

Train과 play는 **현재 작업 폴더(CWD)** 기준이다. 다른 폴더에서 실행하면 다른 `logs/`를 사용한다.
Deploy의 기본 검색은 **스크립트 위치** 기준이라 CWD가 달라도 위 위치를 사용한다. 상대 `--output-dir`은 CWD 기준이다.
따라서 항상 이 폴더로 이동해서 실행하면 저장/검색 위치가 일치한다.

예전에 `RL_ws_50hz` 루트에서 학습한 모델은 `RL_ws_50hz/logs/`에 있을 수 있다. 이 폴더의 최신 검색에는 포함되지 않으므로, 필요하면 그 체크포인트의 절대 경로를 `--checkpoint`로 지정한다. 기존 모델은 자동 이동하지 않는다.

## 네트워크 선택

`train_b2.py`, `play_b2.py`, `deploy.py`가 동일한 아키텍처 선택 함수를 사용한다.
Runner는 `policy_architecture`에 따라 PPO와 보조 네트워크를 생성한다.

| 항목 | 기본 CENet | `--history_encoder` |
| --- | --- | --- |
| PPO | `ppo_cnet.PPO` | `ppo_historyencoder.PPO` |
| Actor 입력 | 49 + 3 + 16 = 68 | 49 + 3 + 32 = 84 |
| 보조 학습 | 속도 + 다음 관측 복원 + KL | 속도 + scan 복원, encoder에 PPO gradient |
| 로그 폴더 | `b2_constraints` | `b2_constraints_histencoder` |

CENet 생성부는 기존 커밋의 모듈 이름·차원·파라미터 순서를 유지한다.
동일 아키텍처의 checkpoint로 resume하며, CENet과 history encoder 사이의 checkpoint 전환은 지원하지 않는다.
현재 history encoder의 height 보조 loss와 두 아키텍처에 공통 적용되는 reward/cost 설정은 그대로 유지된다.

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
