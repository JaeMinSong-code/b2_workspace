# B2 Elevation RL

Isaac Lab에서 Unitree B2의 험지 보행 정책을 학습합니다.
정책은 속도 명령 `[vx, vy, wz]`을 추종하며, 몸통 주변 **높이 스캔(17×11, 0.1 m 간격, 1.6×1.0 m)** 을 입력으로 받습니다. 실기에서는 이 입력을 elevation map에서 같은 격자로 샘플링해 만듭니다.
depth 카메라 student 단계 없이 **PPO로 학습한 정책 하나를 그대로 ONNX로 내보내 배포**합니다.

- 물리 200 Hz, 정책 50 Hz
- 평지·내리막 계단·오르막 계단·랜덤 박스를 같은 비율로 배치하고 난이도는 10단계로 조절한다. 평지와 계단에는 ±1~2 cm 요철이 있고, 박스 칸의 폭은 45 cm다.
- 발바닥이 주변 20×20 cm 구역의 최고 지면에 가까울수록 월드 수평 발 속도에 큰 비용을 준다. 여유 높이 4 cm에서 가중치는 약 37%다.
- 관측 762 = `[proprio 49 | height scan 187 | 몸통 선속도 3 | privileged 33 | proprio history 10×49]`
- Constraint PPO actor는 현재 proprio 49개와 elevation scan 187개, proprio 이력으로 추정한 몸통 속도 3개와 latent 32개를 사용합니다. 학습과 배포에서 입력이 같습니다. critic은 깨끗한 스캔과 privileged 관측을 봅니다.
- 관절 위치·속도, 발 clearance, 보행 접촉 패턴은 독립 cost입니다. TensorBoard의 `Cost/<이름>`은 스텝당 평균이고 `CostReturn/<이름>`은 할인된 return 추정치입니다. 스텝당 예산은 각각 0.01, 0.01, 0.01, 0.15입니다. 속도 cost는 hip/thigh/calf 각각 10/17/10 rad/s부터 계산합니다.
- 처음 constraint 학습은 새로 시작합니다. 새 체크포인트로 재개할 때는 actor, 두 critic, 이력 인코더와 optimizer를 복원합니다. 커밋 `62601a8`에 기존 PPO 학습 경로가 있습니다.

## 환경 설치

전용 conda 환경 `elevation_rl`을 사용합니다. 처음 한 번만 실행합니다.

```bash
cd /home/js/b2_workspace/elevation_RL_ws
./setup_env.sh
```

`setup_env.sh`가 하는 일:

1. `conda create -n elevation_rl python=3.11`
2. `pip install "isaacsim[all,extscache]==5.1.0"` (NVIDIA 인덱스), `torch==2.7.0` / `torchvision==0.22.0` (cu128)
3. `~/IsaacLab_50gpu`(Isaac Lab 2.3.2)의 `isaaclab`, `isaaclab_assets`, `isaaclab_contrib`, `isaaclab_rl`, `isaaclab_tasks`를 editable 설치
4. 이 워크스페이스의 `source/rsl_rl_constraints`, `source/b2_elevation`을 editable 설치
5. `onnxruntime`, `matplotlib`, `tensorboard` 설치

Isaac Lab 위치가 다르면 `ISAACLAB_DIR=/path/to/IsaacLab ./setup_env.sh`, 환경 이름을 바꾸려면 `ENV_NAME=...`을 앞에 붙입니다.

## 사용법

모든 명령은 워크스페이스 루트에서 실행합니다.

```bash
conda activate elevation_rl
cd /home/js/b2_workspace/elevation_RL_ws
```

### 학습

```bash
python scripts/train.py --num_envs 4096 --headless
```

| 옵션 | 설명 |
| --- | --- |
| `--no-terrain` | 지형 없이 평면에서만 학습 |
| `--resume [--checkpoint <model.pt>]` | 체크포인트에서 이어서 학습 (생략 시 가장 최근 실행) |
| `--no-noise` | 고유감각 관측 노이즈 끄기 (기본은 켜짐) |
| `--no-scan-noise` | 높이 스캔 변형 끄기 (기본은 켜짐). 켜져 있으면 정책은 실기 elevation map이 주는 형태의 스캔(밀림, 모서리 번짐, 가림, 오프셋)을 받고 critic은 깨끗한 스캔을 받는다. 설계는 `docs/height_scan_model.md` |
| `--run_name <이름>` | 실행 폴더 이름 뒤에 붙는 접미사 |

로봇은 각 타일 중앙에서 시작합니다. 에피소드(20초) 동안 타일 밖으로 걸어 나가면 난이도가 한 단계 오르고, 명령 거리의 절반도 못 가면 내려갑니다.
결과는 `logs/b2_elevation/<시각>_<run_name>/`에 저장됩니다 (`model_*.pt`, `params/`, TensorBoard 이벤트).

```bash
tensorboard --logdir logs/b2_elevation
```

지형, 명령 범위, 보상 계수는 `source/b2_elevation/b2_elevation/`의 `terrains.py`와 `env_cfg.py`에서 바꿉니다.

보행 명령 중 각 발이 다른 계단·박스 디딤면에 착지하면 높이 차가 5 cm 이상인 실제 모서리까지의 수평 거리에 따라 작은 보너스를 받습니다. 5 mm 이하에서 0, 35 mm 이상에서 발당 +0.005이며 그 사이는 선형입니다. 5 cm 미만의 단차를 건넌 착지, 리셋 직후 첫 접촉, 같은 면 재착지, 평지는 0입니다. 계단의 단 높이는 표면 요철을 제외한 값입니다. TensorBoard의 `Episode_Reward/tread_landing`에서 확인할 수 있습니다.

### 재생

```bash
python scripts/play.py                                   # 가장 최근 체크포인트, 학습과 같은 무작위 명령
python scripts/play.py --cmd 1.0 0 0 --level 5           # 고정 명령 [vx vy wz], 난이도 5
python scripts/play.py --checkpoint <model.pt> --plot --seconds 20
python scripts/play.py --onnx <export>/policy.onnx
```

기본 재생은 배포와 같은 history 경로입니다. 구형 elevation PPO 체크포인트에서는 `--latent privileged`도 지원합니다.
GUI에서 `N`/`B` 다음·이전 로봇, `R` 재중심, `V` 전체 보기.

### 평가

```bash
python scripts/evaluate.py --headless                    # 지형별 넘어짐 횟수·속도 추종 오차
python scripts/evaluate.py --headless --only pyramid_stairs --level 9
```

### 배포용 내보내기

```bash
python scripts/export.py --checkpoint <model.pt>
```

`<run>/model_<iter>_export/`에 다음이 생성됩니다. Isaac Sim 없이 실행됩니다.

| 파일 | 내용 |
| --- | --- |
| `policy.onnx`, `policy.pt` | `observations[N,762] → actions[N,12]` |
| `params/env.yaml` | 배포 계약(`deployment`: 관측 배치·스케일, 높이 스캔 격자, 액션, 보행 시계) + 학습 환경 설정 |
| `golden.npz` | 실기 코드 검증용 기준 입력/출력 |

실기에서 채워야 하는 관측 중 관절·IMU 밖에서 오는 것:

- **속도 명령** `[vx, vy, wz]`: 조이스틱 또는 상위 계획기.
- **height scan**: base_link 중심, yaw만 따라 도는 1.6×1.0 m 격자(x ±0.8 m, y ±0.5 m). 값은 `clip(base_z − ground_z − 0.5, −1, 1)`, 순서는 `i_y * 17 + i_x`. 매 스텝 최신 pose로 5 cm 맵의 최근접 셀을 읽고, 미관측 영역은 경계의 최소 높이로 채웁니다 (`params/env.yaml`의 `height_scan` 항목).
- **몸통 선속도** 3칸은 constraint 정책에서는 0으로 채웁니다. 구형 PPO 번들은 상태 추정기 값을 사용합니다.

## 폴더 구조

```
elevation_RL_ws/
├── setup_env.sh                 # conda 환경 생성
├── scripts/
│   ├── train.py  play.py  evaluate.py  export.py     # 실행 스크립트
│   ├── common.py                # 경로, 공통 옵션, 환경 설정 조립
│   ├── policy_io.py             # 체크포인트 로드, 배포용 추론 래퍼
│   ├── deploy_bundle.py         # ONNX 번들과 배포 계약
│   └── play_logger.py           # --plot 기록
└── source/
    ├── b2_elevation/b2_elevation/   # 환경 패키지 (태스크 ID: B2-Elevation)
    │   ├── env.py                   # 환경: 관측, 명령, 종료, curriculum
    │   ├── env_cfg.py               # 설정: 센서, 명령 범위, 보상 계수, 노이즈
    │   ├── rewards.py               # 보상 항
    │   ├── scan_model.py            # 지형 높이맵(TerrainMap)과 elevation map 스캔 모델(ScanModel)
    │   ├── terrains.py              # 지형 4종
    │   ├── agent_cfg.py             # PPO·네트워크 설정
    │   └── robots/                  # B2 USD, 액추에이터
    ├── rsl_rl_constraints/          # 기본 학습 경로 (RL_ws_50hz의 history PPO)
    └── rsl_rl_2.3.3/                # PPO (ActorCriticElevation 포함)
```
