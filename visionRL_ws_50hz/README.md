# B2 파쿠르 강화학습

Isaac Lab에서 B2 사족보행 로봇의 장애물 주행 정책을 학습하는 프로젝트입니다.
높이 스캔을 사용하는 교사 정책을 PPO로 학습한 뒤, 깊이 영상을 사용하는 학생 정책으로 지식을 전달합니다.

현재 작업은 `B2-Parkour` 하나로 통합되어 있습니다. 물리 시뮬레이션은 **200 Hz**, 정책 제어는 **50 Hz**로 실행됩니다.

## 실행 환경

기존에 구성된 Conda 환경을 활성화하고 워크스페이스 루트에서 실행합니다.

```bash
conda activate env_parkour_50gpu
cd /home/js/b2_workspace/visionRL_ws_50hz
```

위 경로와 환경 이름은 현재 개발 장비 기준입니다. 다른 장비에서는 프로젝트 위치와 설치 환경에 맞게 변경해야 합니다.
기존 시뮬레이터 검증 환경은 Isaac Sim 5.1과 RTX 5090입니다.
스크립트는 프로젝트 내부의 `source/B2_Lab`과 `source/rsl_rl_2.3.3`을 사용합니다.

### 패키지 설치

`env_parkour_50gpu` 환경에는 이미 Isaac Sim 5.1과 Isaac Lab, 그리고 `torch`·`torchvision`·`numpy`·`gymnasium`·`hydra`·`matplotlib`가 설치되어 있습니다.
그 위에 프로젝트 내부 패키지 두 개만 editable(`-e`) 모드로 설치하면 됩니다.

```bash
pip install -e source/rsl_rl_2.3.3
pip install -e source/B2_Lab
```

이 두 설치가 `GitPython`, `onnx`, `psutil`, `toml` 등 나머지 의존성을 함께 설치합니다.
ONNX 모델을 **재생**할 때만 추가로 `onnxruntime`이 필요합니다(내보내기에는 불필요).

```bash
pip install onnxruntime
```

새 환경을 처음부터 구성하는 경우에는 먼저 Isaac Sim 5.1과 Isaac Lab을 설치한 뒤 위 명령을 실행합니다. Isaac Lab 설치 방법은 공식 문서를 따릅니다.

아래 명령의 `/absolute/path/to/...`는 실제 체크포인트의 절대 경로로 바꿉니다.
`--num_envs`는 GPU 메모리에 맞춰 조절합니다.

## 학습

### 1단계: 교사 정책 학습

```bash
python scripts/rsl_rl/train_b2.py --num_envs 4096 --terrain --headless
```

장애물 지형과 커리큘럼은 기본 활성화(`--terrain`)입니다. 평지에서 학습하려면 `--no-terrain`을 사용합니다.
`--headless`는 시뮬레이터 창 없이 실행하는 옵션입니다.

보상은 Extreme Parkour 공식 저장소의 커밋
[`d2ffe27`](https://github.com/chengxuxin/extreme-parkour/tree/d2ffe27ba59a3229fad22a9fc94c38010bb1f519)을 기준으로
14개 활성 항의 수식·계수·지형별 적용 조건을 맞췄습니다. 현재는 `only_positive_rewards=False`로 설정하여
음수 합계 보상도 그대로 학습에 전달합니다. 원본의 양수 클리핑은 비활성화했으며 기본 종료 패널티는 없습니다.
자세 패널티는 평지 타입에만 적용하고, 비평지의 수직속도 패널티는 절반으로 적용합니다.
발 모서리 패널티는 메시 생성 시 얻은 모서리 마스크와 현재/이전 제어 스텝의 접촉 필터를 사용하며 레벨 4부터 적용합니다.
관절 가속도는 50 Hz 제어 스텝 간 관절 속도 차분으로 계산합니다. 발 들기 보상은 추가하지 않았습니다.
B2 로봇·액추에이터 설정, 관측 구조 및 기존 지형의 해상도와 2배 기하 스케일은 유지합니다.
따라서 보상 로직의 일치는 원본 Go1 학습 환경 전체의 재현을 뜻하지 않습니다.
이 변경은 새로 시작한 학습 프로세스부터 적용됩니다.

저장된 교사 정책에서 학습을 이어가려면 다음과 같이 실행합니다.

```bash
python scripts/rsl_rl/train_b2.py --terrain --headless --resume \
    --checkpoint /absolute/path/to/model_19999.pt
```

### 2단계: 깊이 영상 학생 정책 학습

```bash
python scripts/rsl_rl/train_parkour_vision.py --num_envs 256 --terrain --headless \
    --teacher_ckpt /absolute/path/to/model_19999.pt
```

학습된 교사 정책을 고정하고 깊이 영상 네트워크를 학습합니다. 카메라는 자동으로 활성화됩니다.
교사와 학생의 지형 설정을 맞춰 사용합니다.

두 학습 스크립트 모두 기본적으로 10회 반복마다 콘솔에 진행 상황을 출력합니다.
매 반복마다 출력하려면 `--log_interval 1`을 추가합니다.
교사 학습의 TensorBoard 지표는 콘솔 출력 간격과 관계없이 매 반복마다 기록됩니다.

## 정책 재생

교사 정책:

```bash
python scripts/rsl_rl/play_b2.py --terrain \
    --checkpoint /absolute/path/to/model_19999.pt
```

학생 정책:

```bash
python scripts/rsl_rl/play_b2.py --terrain \
    --checkpoint /absolute/path/to/model_19999.pt \
    --depth_checkpoint /absolute/path/to/depth_1200.pt
```

- `--num_envs`: 동시에 재생할 환경 수. 장애물 교사 재생은 기본 20개, 평지·학생 재생은 기본 1개입니다.
- `--plot`: 종료 시 모델 폴더의 `play_<시각>/`에 로봇 상태 PNG와 원시 데이터 `data.npz`를 저장합니다.
- `--plot-env`: 기록할 로봇의 환경 인덱스입니다. 기본값은 0이며 `--num_envs`보다 작아야 합니다.
- `--real-time`: 실시간 속도에 맞춰 재생합니다.
- `--hist_encoding`: RMA 이력 인코더를 사용합니다. 학습 시 사용한 설정과 맞춰야 합니다.

평지 보행을 기록하려면 다음과 같이 실행하고, 충분히 관찰한 뒤 창을 닫거나 Ctrl+C로 종료합니다.

```bash
python scripts/rsl_rl/play_b2.py --no-terrain --num_envs 1 --plot \
    --checkpoint /absolute/path/to/model_19999.pt
```

기존 속도·자세·접촉·관절 그래프에 더해, `11_foot_clearance_*.png`는 발바닥과 바로 아래 지면의 높이 차이를,
`12_foot_speed_*.png`는 발의 수평 속도와 접촉 중 수평 속도를 보여줍니다.
발·접촉 데이터는 현재 센서 상태에서 읽습니다. 목표 접촉 패턴은 보행 위상 참고값이며 현재 보상으로 강제되지 않습니다.
자동 리셋 지점은 그래프의 선을 끊어 표시합니다. `data.npz`에는 리셋 여부와 리셋 직후의 실제 값도 보존하며,
리셋 직전 종료 상태를 기록한 데이터는 아닙니다. 지면 레이가 빗나간 발 높이는 `NaN`으로 기록합니다.

새 학생 체크포인트에는 교사 경로와 이력 인코더 설정이 포함됩니다.
저장된 교사 경로가 유효하면 학생 재생 시 `--checkpoint`를 생략할 수 있습니다.
기존 학생 체크포인트에는 교사 경로를 명시해야 합니다.

## 모델 내보내기

시뮬레이터를 실행하지 않고 추론용 TorchScript 모델을 생성합니다.

```bash
# 교사 정책
python scripts/rsl_rl/deploy.py \
    --checkpoint /absolute/path/to/model_19999.pt

# 학생 정책
python scripts/rsl_rl/deploy.py \
    --checkpoint /absolute/path/to/model_19999.pt \
    --depth_checkpoint /absolute/path/to/depth_1200.pt
```

기본 출력 위치는 선택한 체크포인트 옆의 `<체크포인트이름>_export/`입니다.
`--output-dir`로 출력 폴더를 지정할 수 있습니다.

| 파일 | 내용 |
| --- | --- |
| `policy.pt` | 인코더를 포함한 TorchScript 추론 모델 |
| `policy.json` | 모델 입력·출력 규격 |
| `policy.onnx` | `--onnx`를 지정했을 때 추가 생성되는 ONNX 모델 |

ONNX 내보내기에는 `onnx`, ONNX 재생에는 `onnxruntime` 패키지가 필요합니다.
교사 ONNX 정책은 다음 명령으로 재생합니다.

```bash
python scripts/rsl_rl/play_b2.py --terrain \
    --onnx /absolute/path/to/policy.onnx
```

학생 정책 재생은 위의 교사·학생 체크포인트 조합을 사용합니다.
학생 추론 모델은 GRU 은닉 상태를 입력과 출력으로 전달하므로, 에피소드가 초기화될 때 해당 환경의 은닉 상태도 초기화해야 합니다.
내보낸 모델은 원시 정책 행동을 출력합니다. 실제 로봇에 연결하려면 관절 순서와 행동 스케일 등을 제어기에 맞춰 적용해야 합니다.

## 모델과 로그 저장 위치

새 학습 결과는 실행한 작업 디렉터리와 관계없이 워크스페이스 아래에 저장됩니다.

```text
logs/rsl_rl/
├── b2_parkour/<실행이름>/
│   ├── model_*.pt                  # 교사 체크포인트
│   ├── events.out.tfevents.*       # TensorBoard 학습 기록
│   ├── params/                    # 환경·학습·실행 인자 YAML
│   └── hydra/play_b2_<실행시각>/   # 재생 설정과 hydra.log
└── b2_parkour_vision/<실행이름>/
    ├── depth_*.pt                  # 학생 체크포인트
    ├── params/
    └── hydra/play_b2_<실행시각>/
```

Hydra는 실행 설정과 명령행 옵션을 관리하는 도구입니다.
재생 시 생성되는 `.hydra/` 설정 기록과 `hydra.log`는 **선택한 모델이 있는 폴더 내부**에 저장됩니다.
ONNX 재생에서는 ONNX 파일이 있는 폴더를 기준으로 합니다. 기본 설정에서는 루트에 별도의 `outputs/` 폴더를 만들지 않습니다.
학습 스크립트는 Hydra를 사용하지 않고 `params/`에 설정을 저장합니다.

기존 학습 결과는 이동하지 않았습니다. `scripts/rsl_rl/logs/rsl_rl/` 아래의 과거 모델을 사용할 때는 체크포인트 경로를 직접 지정합니다.
자동 최신 모델 선택은 새 저장 위치인 `logs/rsl_rl/b2_parkour/`를 기준으로 합니다.

## 코드 구조

```text
source/B2_Lab/B2_Lab/
├── tasks/direct/b2_lab/
│   ├── __init__.py                # B2-Parkour 등록
│   ├── b2_lab_env.py              # 환경·관측·초기화
│   ├── b2_lab_env_cfg.py          # 평지·장애물 환경 설정
│   ├── b2quad_reward.py          # 파쿠르 보상
│   └── agents/
│       ├── rsl_rl_ppo_cfg.py      # 정책과 PPO 설정
│       └── vecenv_wrapper.py     # 환경과 RSL-RL 연결
├── terrains/custom_terrains.py    # 장애물 커리큘럼 지형
└── robots/B2_robot.py            # 로봇과 액추에이터 설정

source/rsl_rl_2.3.3/              # 프로젝트에서 사용하는 RSL-RL

scripts/rsl_rl/
├── train_b2.py                   # 교사 PPO 학습
├── train_parkour_vision.py       # 깊이 영상 학생 학습
├── play_b2.py                    # 교사·학생·교사 ONNX 재생
├── deploy.py                     # 추론 모델 내보내기
├── policy_io.py                  # 공통 모델 로딩·추론·내보내기
├── runtime.py                    # 공통 경로·설정 처리
├── cli_args.py                   # 공통 명령행 옵션
├── hydra_output.py               # 모델 폴더 내부로 Hydra 기록 경로 지정
└── play_logger.py                # 선택적 로봇 상태 그래프 저장
```

환경·설정·보상은 각각 하나의 구현으로 통합했습니다.
기존 CENet 경로와 비용 계산은 제거했으며, 예전 옵션인 `--parkour`, `--task B2`, `--rsl_rl_type`은 지원하지 않습니다.

## 관측과 행동 규격

교사 정책에 전달되는 관측은 총 **696차원**입니다.

| 항목 | 차원 | 내용 |
| --- | ---: | --- |
| 로봇 자체 상태 | 49 | 각속도, 중력 방향, 목표 속도·방향, 관절 상태, 이전 행동, 보행 주기 |
| 높이 스캔 | 121 | 11×11 지형 높이 |
| 명시적 속도 | 3 | 몸체 좌표계 선속도 ×2 |
| 특권 정보 | 33 | 발 접촉, 마찰, 액추에이터 이득, 무게중심 높이 |
| 상태 이력 | 490 | 로봇 자체 상태 10프레임 |

깊이 영상의 기본 크기는 58×87입니다. 거리를 0.05~2.0 m로 제한한 뒤 0~1로 정규화합니다.
학생의 CNN·GRU는 높이 스캔 잠재 벡터와 목표 방향 값을 예측합니다.

정책은 12개 관절의 행동을 출력합니다. 환경에서 행동 범위를 제한하고 관절 위치에 `0.25` 스케일을 적용하며, 고관절에는 추가로 `0.5` 배율을 적용합니다.

## 진행 현황과 남은 작업

교사 PPO 학습, 깊이 영상 학생 학습, 정책 재생, 추론 모델 내보내기가 구현되어 있습니다.
기존 기록에서 교사는 `19999/20000` 반복, 학생은 1227회 반복까지 진행했으며 `depth_1200.pt`가 저장된 것을 확인했습니다.
실제 교사·학생 체크포인트를 이용한 CPU 추론과 TorchScript 내보내기도 확인했습니다.
학습 횟수만으로 수렴이나 장애물 통과 성능이 검증된 것은 아닙니다.

남은 작업은 다음과 같습니다.

- 리팩터링 이후 GPU 시뮬레이터에서 초기화·지형·학습 동작 재검증
- 교사·학생 정책의 장애물 통과율과 학습 수렴 평가
- RMA 이력 인코더를 사용하는 학생 정책의 전체 경로 검증
- 실제 B2의 RealSense 장착 위치와 카메라 내부 파라미터 반영
- 현재 전방 직선 형태인 경유점을 장애물 배치에 맞게 조정

`--hist_encoding`은 특권 정보 인코더를 이력 인코더로 교체하지만, 모든 특권 입력을 없애지는 않습니다.
명시적 몸체 속도가 여전히 필요하며 깊이 영상 네트워크도 목표 방향을 포함한 로봇 자체 상태를 입력받습니다.
실제 로봇용 상태 추정과 입력 연결은 추가 구현이 필요합니다.

최근 정리 작업 당시에는 NVIDIA 드라이버를 사용할 수 없어 전체 시뮬레이터 재검증을 수행하지 못했습니다.
상세 구현·검증 이력은 [기존 진행 문서](EXTREME_PARKOUR_PLAN.md)를 참고하세요.
