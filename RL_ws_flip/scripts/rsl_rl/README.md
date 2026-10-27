# B2 학습·재생 실행법

IsaacLab 환경을 활성화하고 실행한다.

```bash
conda activate env_isaaclab_50gpu
cd /home/js/b2_workspace/RL_ws_flip/scripts/rsl_rl
```

실행 파일은 `train_modes.py`, `play_modes.py`, `deploy.py`로 통합했다.
`cli_args.py`는 옵션 정의, `_support/`는 실행에 필요한 공통 코드이므로 삭제하지 않는다.
기존 로그·체크포인트는 이동하거나 삭제하지 않았다. 보상·제어·학습 알고리즘은 이번 실행 파일 통합에서 변경하지 않았다.

## Profile 선택

`--training_profile`은 **학습된 정책 종류**를 선택한다. `--mode`는 **modes 정책의 동작 요청**이다.
서로 다른 profile의 체크포인트를 섞어 사용하지 않는다.

| `--training_profile` | 동작 | 기본 로그 폴더 (`scripts/rsl_rl/logs/rsl_rl/` 아래) |
|---|---|---|
| `stand_hold` | 네 발에서 일어나서 제자리 유지. 1번 고정, 속도 0 | `b2_stand_hold_multi_critic` |
| `biped` | stand_hold에서 수집한 기립 상태로 시작, 두발 보행 전용 | `b2_biped_walk_multi_critic` |
| `quad_return` | 학습된 기립 자세에서 시작 → 네 발 복귀·정지 유지 | `b2_quad_return_multi_critic` |
| `modes` (기본값) | 1 기립·유지 / 2 두발 보행 / 3 네 발 복귀·정지 | `b2_modes_multi_critic` |
| `standup` | 이전 5-critic standup 태스크. 현재 stand_hold와 다른 정책 | `b2_standup_multi_critic` |
| `b2` | 이전 4족 보행 태스크 | `b2_constraints` |
| `quad_walk` | 네 발 자세에서 시작하는 평지 4족 보행 teacher | `b2_quad_walk_multi_critic` |
| `fall_recovery` | 전도 상태에서 네 발로 복구하고 정지 유지하는 teacher | `b2_fall_recovery_multi_critic` |

로그 경로는 현재 터미널 위치와 무관하다. 저장 위치를 바꾸려면 `--log_root /경로/실험폴더`를 사용한다.
이전 코드로 다른 위치에 저장한 모델은 `--checkpoint /절대경로/model_N.pt` 또는 `--log_root`로 지정한다.

## 학습

```bash
# 네 발 → 기립 → 제자리 유지
python train_modes.py --training_profile stand_hold --num_envs 4096 --headless

# 두발 보행만
python train_modes.py --training_profile biped --num_envs 4096 --headless

# 기립·유지 / 두발 보행 / 네 발 복귀 통합
python train_modes.py --training_profile modes --num_envs 4096 --headless

# 짧은 실행 확인: 64개 환경, 5회 업데이트
python train_modes.py --training_profile stand_hold --num_envs 64 --max_iterations 5 --headless
```

기본은 새 학습이며, 기본 업데이트 수는 모든 profile에서 10000이다.
동일 profile의 학습을 이어갈 때만 `--resume_path /경로/model_N.pt`를 추가한다.
`--max_iterations`는 이번 실행에서 수행할 업데이트 수다.

기존 biped actor로 modes/stand_hold를 초기화하려면 명시적으로 선택한다. critic과 optimizer는 새로 시작한다.

```bash
python train_modes.py --training_profile modes --init_biped latest --num_envs 4096 --headless
# latest 대신 biped 체크포인트 경로도 가능
```

각 런의 `params/`에 환경·학습 설정과 초기화 정보를 저장한다.

### Cassie 방식의 두발 보행 teacher (2026-10-23)

새 `biped` 학습은 좌우 위상과 발 높이 기준궤적을 사용한다. 기존 기립·복귀 teacher와
위상 없는 통합 모델의 동작은 유지한다.

새 학습은 `quad_return`과 동일하게 최신 `stand_hold` 정책을 먼저 실행하고, 안정된
기립 상태를 수집한다. 각 리셋에서 몸통·관절 위치/속도, 이전 action과 지연된 관절
목표값까지 복원한다. **기립 actor 가중치를 보행 actor에 복사하는 것은 아니다.**
기준 관절각과 `기준각 + 0.25*action` 제어는 유지한다.
수집한 상태와 원본 체크포인트·SHA256은 새 런의 `params/standing_states.pt`와 `.json`에 저장한다.
명시적으로 고르려면 `--stand_checkpoint /경로/model_N.pt`, 이미 수집한 상태를
재사용하려면 `--state_bank /경로/standing_states.pt`를 사용한다. 둘은 함께 지정하지 않는다.

```bash
# 새로운 teacher: 이전 biped 모델을 resume하지 않고 새로 학습
python train_modes.py --training_profile biped --stand_checkpoint latest \
  --num_envs 4096 --max_iterations 30000 --headless

# 최신 biped 모델 재생 / 제자리 회전
python play_modes.py --training_profile biped --num_envs 4 --vx 0.2
python play_modes.py --training_profile biped --num_envs 4 --wz 0.2
```

`b2_biped_walk/b2_biped_walk_env_cfg.py`의 시작값:

| 설정 | 값 |
|---|---|
| `gait_period` | 0.84초: 좌우 한 번씩, 한 발당 한 주기 |
| `gait_height` | 스윙 중간 최소 요구 높이 0.06m (실제 높이 상한 아님) |
| `gait_height_mode` | `minimum`: 스윙 발은 기준보다 높아도 높이 오차 감점 없음 |
| `gait_bias_ratio` | 0.2: 전체 주기의 약 12.8%를 양발 접지로 배정 |
| 좌우 위상 차이 | 반 주기, 0.42초 |
| 높이 오차 폭 `gait_height_sigma` | 0.05m, 보상 지수의 분모는 0.05² |
| 정지 구분 | 평면 명령 크기와 yaw 절댓값 모두 0.01 이하이면 발 들기 비활성 |

최소 높이 기준은 `max(0, 0.075*sin(phase)-0.015)`이며 반대 발은 위상을 π만큼 이동한다.
이륙·착지에는 0으로 연결하고 스윙 중간에 6cm를 요구한다. 스윙 내내 6cm를 요구하지 않는다.
주기·bias 비율은 [Cassie sine-wave 논문의 설정](https://arxiv.org/abs/2204.04157)을 참고하고,
높이 기준은 B2용으로 기존 12cm에서 6cm로 낮췄다.
지지/스윙에 따른 힘·속도 항은 [Cassie periodic reward 방법](https://arxiv.org/abs/2011.01387)을 참고했다.
**B2에 맞춘 보상 가중치이며 논문 전체 제어기나 힘 한계값을 복제한 것은 아니다.**

- 기존 `rear_foot_lift` 보너스를 높이 궤적 추종으로 대체한다. 높이 보상은
  `(exp(-sum(height_error²)/0.05²)-0.4)/0.6 × 4 × dt`이다.
  `minimum`에서는 스윙 발의 부족한 높이만 오차로 계산한다. 더 높게 들면 같은 최대
  높이 보상을 받으며, 무한히 높이 들도록 추가 보너스를 주지는 않는다. 지지 발에는
  기존 지면 높이 오차를 유지하므로 양발 점프가 높이 보상을 회피하지 못한다.
- 좌우 접촉 위상 불일치, 스윙 중 접촉력, 지지 단계의 수평 발 속도를 억제한다.
  접촉력은 각 환경의 실제 로봇 무게로 정규화하며 위상 경계는 smoothstep으로 완화한다.
- 이동 명령 중 양발 체공에 `-5 × dt`, 실제 접지 미끄러짐에 `-4 × sum(v_xy²) × dt`를 적용한다.
  정지 명령에는 교대 보상을 끄고 기존 자세·균형·안전 보상을 유지한다. yaw만 주어도 교대한다.
- 관절 목표각을 궤적으로 강제하지 않는다. 기존 PD와 `기준각 + 0.25*action` 제어는 유지한다.
- 속도 범위는 vx ±0.3, vy ±0.2, yaw ±0.3 그대로다. 기립 자세에서 시작한다.

Actor는 기존 48차원에 sin/cos를 붙인 **50차원**, critic은 58차원이다.
이전 48차원 biped를 `--resume_path`로 열면 **기존 보상·관측 방식으로 계속 학습**한다.
새 방식을 학습하려면 위 명령처럼 resume 없이 시작한다. 새 50차원 모델의 resume/play는
런의 `params/env.yaml`에서 위상 설정을 복원하므로 모델과 `params/`를 함께 보관한다.
기존 12cm 궤적 모델의 resume/play는 12cm 및 대칭 오차 계산을 복원한다.
이번 6cm·기립 상태 수집 설정으로 학습하려면 **resume 없이 새 런**을 시작한다.
새 런의 resume/play는 해당 런의 `params/standing_states.pt`를 자동 사용한다.
상태 파일이 없는 과거 biped 모델은 기존 고정 자세 리셋을 유지한다.
최신 선택은 이전과 동일한 biped 로그 폴더에서 이루어진다.

새 teacher가 충분히 학습된 뒤 기존 stand_hold/quad_return teacher와 다시 증류할 수 있다:

```bash
python train_modes.py --training_profile modes --distill_teachers \
  --teacher_biped /절대경로/새_biped_런/model_N.pt --num_envs 4096 --headless
```

50차원 teacher를 감지하면 통합 학생은 **54차원**으로 생성하고 같은 gait 설정을 사용한다.
기존 mode 특징 48:52를 유지하고 clock을 52:54에 붙인다. biped teacher에는
`obs[:48] + obs[52:54]`를 전달하며 기립·복귀 teacher에는 기존 52차원만 전달한다.
학생과 teacher는 같은 환경 clock을 공유한다. 기존 52차원 통합 모델 resume에는 적용되지 않는다.

TensorBoard의 `Biped/gait_*`는 **교대 보행 명령이 활성인 스텝만** 평균한다:
`height_error`, `flight_fraction`, `single_support_fraction`, `double_support_fraction`,
`contact_match`, `slip_speed`, 좌우 `clearance/target/air_fraction/touchdowns_per_s`를 기록한다.
속도 오차와 함께 보고, `--evaluate`로 정지·전후·좌우·제자리 회전을 각각 확인한다.
`height_error`는 새 최소 높이 방식에서는 스윙 높이 부족분과 지지 발 높이 오차다.
짧은 PPO 스모크 통과는 보상·학습 경로 검증이며, 교대 보행의 수렴이나 6cm 발 들기를 보장하지 않는다.

```bash
tensorboard --logdir logs/rsl_rl
```

## 재생

```bash
# 제자리 기립 전용: 이 명령만으로 충분
python play_modes.py --training_profile stand_hold --num_envs 4

# 두발 보행 전용
python play_modes.py --training_profile biped --num_envs 4 --vx 0.2

# 통합: 기립 후 제자리 유지 (자동으로 2번으로 넘어가지 않음)
python play_modes.py --training_profile modes --mode 1 --num_envs 4

# 통합: 기립 완료 후 보행 명령 추종
python play_modes.py --training_profile modes --mode 2 --vx 0.2 --num_envs 4

# 통합: 네 발 정지 (기본 mode=3)
python play_modes.py --training_profile modes --mode 3 --num_envs 4
```

`--checkpoint`를 생략하면 **선택한 profile의 최신 날짜 런 → 가장 큰 iteration 번호**를 선택한다.
모델이 없는 최신 런은 건너뛴다. 다른 profile의 모델로 자동 대체하지 않는다.
학습 중 새로 저장된 모델은 재생을 다시 실행해야 반영된다.

GUI 창에 포커스를 둔 상태에서:

- `1 / 2 / 3`: modes 정책의 기립·유지 / 두발 보행 / 네 발 복귀·정지
- `W / S`: 전후, `A / D`: 좌우, `Q / E`: 회전, `X`: 속도 0
- 키를 누를 때마다 0.05 증가/감소. biped/modes 명령은 학습 범위(전후 ±0.3, 좌우 ±0.2, 회전 ±0.3)로 제한한다.
- stand_hold에서는 모드 변경과 속도 입력을 사용하지 않는다. biped에서는 모드 전환이 없다.

`--headless --steps 100`은 창 없이 100스텝 확인, `--real-time`은 시뮬레이션 시간에 맞춰 재생한다.
`--vy`, `--wz`로 시작 시 좌우·회전 속도를 줄 수 있다.

### 두발 보행 평가 및 데이터 저장

```bash
# 정지, 전후, 좌우, 회전 각각 분리 평가
python play_modes.py --training_profile biped --evaluate --num_envs 64 \
  --evaluation_seconds 15 --evaluation_output /tmp/biped_eval.json --headless

# env 0의 명령, 월드 속도, 높이, 관절 상태, action을 매 스텝 CSV 저장
python play_modes.py --training_profile biped --vx 0.2 --steps 500 \
  --record_csv /tmp/biped_play.csv --headless
```

CSV는 행동 적용 전 상태를 기록한다. 이전 `data_save_play.py`의 전용 gait/발 센서 컬럼은 공통 CSV에 포함하지 않는다.
B2 전용 발·gait 상세 기록과 그래프가 필요하면 `--training_profile b2 --plot`을 사용한다.

### 이전 태스크

```bash
python train_modes.py --training_profile standup --num_envs 4096 --headless
python play_modes.py --training_profile standup --mode 2 --checkpoint /경로/model_N.pt

python train_modes.py --training_profile b2 --num_envs 4096 --headless
python play_modes.py --training_profile b2 --vx 0.3 --checkpoint /경로/model_N.pt --plot
```

legacy standup은 `--mode 3`이 네 발, `--mode 1`이 두발 정지, `--mode 2`가 두발 속도 명령이다.
새 modes 태스크의 단계 전환 기능은 없다.
B2 기본 라이브러리는 constraints이며, 이전 original 모델은 `--rsl_rl_type original`을 명시한다.
B2 기본 추론은 history encoder이다. CENet 모델은 `--encoder cenet`을 명시한다.

## 배포 파일 export와 ONNX 재생

`deploy.py`는 기존 **B2 4족 정책** 또는 **52/54차원 통합 modes 정책**을 내보낸다. 실제 로봇으로 전송하지 않는다.

```bash
# 현재 통합 모델 + 실제 사용된 teacher + 각 teacher 최신 PT를 백업하고 ONNX 변환
python deploy.py --training_profile modes
# 특정 통합 체크포인트 / 저장 폴더 지정
python deploy.py --training_profile modes --checkpoint /경로/model_N.pt --output-dir /경로/새_bundle
```

modes export는 시뮬레이터를 시작하지 않고, 현재 최신 **저장 완료된** 체크포인트를 한 번 선택한다.
기본 저장 위치는 `RL_ws_flip/models/modes_<run>_model_N_export/`이며 같은 이름의 `.tar.gz`와 SHA256 파일도 만든다.
같은 모델을 다시 export하면 기존 백업을 보존하고 `_v2`, `_v3` 순으로 새 폴더를 만든다.
`--output-dir`를 직접 지정한 경우에는 기존 경로를 덮어쓰지 않으며, 사용하지 않은 경로를 지정해야 한다.
실행 중인 학습을 중단하지 않는다. 이후 새로 저장되는 체크포인트는 이 백업에 자동 추가되지 않는다.

- `policy.onnx`, `policy.pt`(TorchScript), `obs_mean.txt`/`obs_std.txt`, 배포용 `params/*.yaml`/`*.pkl`
- `checkpoints/modes/model_N.pt`: optimizer·critic·증류 상태 포함 원본 PT. 옆의 `params/`, `teachers/`는 resume용 원본 사본
- `checkpoints/{stand_hold,biped,quad_return}/`: 각각의 최신 전체 PT와 원본 params
- 사용된 teacher가 최신과 다르면 `checkpoints/used_teachers/`에 당시 모델도 별도 보관
- NumPy 관측·목표각 변환 함수, 소스 스냅샷, USD, ONNX Runtime 비교 입력/결과, manifest·SHA256

모델의 출력은 관절각이 아닌 raw action이다. mode one-hot, 자세 혼합과 action→관절 목표각 계산은
동봉한 배포 계약을 따라야 한다. 이전 4족 history 입력 490차원 계약과는 다르다.
입력 폭은 저장된 환경 설정과 모델에서 자동 확인한다. 54차원 위상 모델은 기존 52개 특징 뒤에
gait `sin/cos` 두 개를 붙인다. `params/env.yaml`에 주기·활성 명령 임계값·갱신 순서를 저장하고,
`deployment_reference.py`의 `build_observation(..., gait_phase=..., gait_command_threshold=...)`와
`advance_gait_phase`로 동일하게 구성할 수 있다. 관측 생성만으로 clock을 진행하지 않는다.
초기화/실제 모드 진입 시 phase=0 또는 0.5로 시작하고, 정책 추론 후 매 스텝 한 번 갱신한다.
mode 2의 유효 이동/회전 명령에서만 sin/cos를 활성화하고 정지·다른 모드에서는 0으로 보낸다.
ONNX는 actor만 포함하므로 clock과 모드 상태기계는 외부 제어 코드에서 관리해야 한다.
ONNX Runtime 검증용 Python은 자동 탐색하며, 필요하면 `--ort-python /usr/bin/python3`로 지정한다.
체크포인트 모델과 deploy 변환용 파일은 구분된다: resume/play에는 `checkpoints/modes/model_N.pt`를 사용한다.
현재 modes/biped/stand_hold용 실기 배포기는 구현되어 있지 않다.

```bash
# 이전 deploy2.py의 history encoder export
python deploy.py --encoder history --checkpoint /경로/model_N.pt --output-dir /tmp/b2_bundle

# 이전 deploy.py의 CENet export
python deploy.py --encoder cenet --checkpoint /경로/model_N.pt --output-dir /tmp/b2_cenet_bundle

# ONNX 시뮬레이션 재생: 입력은 해당 profile의 관측 계약과 일치해야 함
python play_modes.py --training_profile b2 --onnx /tmp/b2_bundle/policy.onnx --num_envs 4
```

TorchScript·ONNX·설정 파일을 함께 export한다. ONNX 출력 비교에는 `onnxruntime`이 필요하다.
ONNX 재생은 CPU ONNX Runtime 추론을 사용하며, 시뮬레이션 device는 `--device`로 정한다.

## 이전 실행 파일 대체표

| 삭제한 파일 | 대체 명령/옵션 |
|---|---|
| `train_biped.py`, `play_biped.py` | `train_modes.py` / `play_modes.py --training_profile biped` |
| `train_standup.py`, `play_standup.py` | `--training_profile standup` |
| `train_b2.py`, `play_b2.py` | `--training_profile b2` |
| `play_onnx.py` | `play_modes.py --training_profile ... --onnx ...` |
| `data_save_play.py` | `play_modes.py --training_profile ... --record_csv ...` |
| `deploy2.py` | `deploy.py --encoder history` |
| `onnx_exporter.py`, `exporter.py` | B2 export는 `deploy.py --encoder history` 또는 `cenet` |

전체 옵션: `python train_modes.py --help`, `python play_modes.py --help`, `python deploy.py --help`.

## 이번 통합 검증

- `stand_hold`, `biped`, `modes`: GPU 64환경에서 각각 5회 PPO 업데이트, 모델 저장, 기존 모델 재생 통과.
- legacy `standup`, `b2`(constraints/history): 각각 1회 업데이트 및 저장한 모델 재생 통과.
- biped 7개 명령 평가 경로, stand_hold의 0 속도 명령 CSV, profile별 최신 모델 선택 검사 통과.
- deploy 두 encoder의 추론 및 TorchScript 결과 일치 검증 통과. 실제 배포 bundle 전체와 ONNX 재생은 이번에 검증하지 않았다(`onnxruntime` 미설치).
- GUI 키보드 조작 및 legacy `original` 라이브러리는 이번 headless 검증에 포함하지 않았다.

검증은 실행 경로 확인이며 정책의 기립·보행 성공률 평가와는 구분한다.

## stand_hold 무릎 정렬 보상

`stand_hold`에서는 기립 후 뒷다리 hip이 기준각 0rad에서 과도하게 돌아가는 자세를 약하게 억제한다.
`RL_hip_joint`, `RR_hip_joint`의 ±0.1rad는 균형 조절을 위해 허용하며,
그 밖의 각도 초과분 제곱합에 `−2 × step_dt`를 적용한다.
기립도 0.8→0.95, 몸통 높이 0.65→0.8m 구간의 smoothstep 게이트를 곱해 적용한다.
이 항은 posture critic에 들어가며, 다른 profile의 보상·제어에는 적용하지 않는다.

기존 모델을 재생만 하면 자세가 자동으로 교정되는 것은 아니다. 관측·네트워크 형태가 같으므로
기존 stand_hold 모델에서 이어서 학습할 수 있다.

```bash
python train_modes.py --training_profile stand_hold --num_envs 4096 --headless \
  --resume_path logs/rsl_rl/b2_stand_hold_multi_critic/2026-10-19_12-10-32/model_9999.pt \
  --max_iterations 1000
```

튜닝 값은 `B2ModesEnvCfg`의 `stand_hold_hip_*`에 모았다. 관절을 고정하거나 action을 추가 제한하지 않는다.
TensorBoard의 `Biped/rear_hip_abs_rad`, `Biped/rear_hip_excess_rad`,
`Biped/stand_hip_alignment_reward_rate`에서 각각 평균 hip 절댓값, 허용 범위 초과분,
게이트를 적용한 초당 보상 기여량을 확인한다. 기존 로거를 사용하므로 stand_hold도 `Biped/` 아래에 표시된다.
`Episode_Reward/orientation`에는 이 posture 보상 항이 포함된다.

재현 가능한 기립 재생·무릎 기구학 진단:

```bash
# workspace 루트에서 실행. 결과 JSON은 관절각, 무릎 위치, 기립 유지 비율, 실패 횟수 등을 담는다.
python scripts/tools/measure_stand_hips.py --checkpoint /경로/model_N.pt \
  --output /tmp/stand_hips.json --headless
python scripts/tools/test_hip_alignment.py
python scripts/tools/verify_modes.py --headless
```

2026-10-21 검증에서는 보상 수식·critic 분리·profile 제한 검사를 통과했다.
다만 기존 모델로 512환경에서 100회 추가 학습한 결과, 같은 30초 평가의 몸통 방향·높이 유지 비율이
95.2% → 70.9%, 실패 종료가 5 → 27회로 악화됐다. 이 결과만으로 정렬 개선이나 균형 유지를 보장할 수 없다.
검증 모델은 기본 로그에 넣지 않았으며, [전후 비교 기록](../../outputs/hip_alignment_validation/2026-10-21_09-48-57/README.md)에 별도로 보관했다.


## 두발 → 네 발 복귀 전용 (`quad_return`)

```bash
cd /home/js/b2_workspace/RL_ws_flip/scripts/rsl_rl

# 최신 stand_hold 모델의 실제 기립 상태를 수집한 뒤, 복귀 정책을 새로 학습
python train_modes.py --training_profile quad_return --stand_checkpoint latest \
  --num_envs 4096 --headless

# 서 있는 상태에서 바로 네 발로 내려오기. 별도 키 입력 불필요.
python play_modes.py --training_profile quad_return --num_envs 4
```

`quad_return`은 **3번 모드·속도 명령 0**으로 고정된다. 내려온 뒤 다시 일어나지 않고
네 발 초기자세(높이 0.58m)를 유지한다. 기립·두발 보행·네 발 보행은 학습하지 않는다.
기존 기립 모델은 초기 상태 수집에만 사용하며, 복귀 actor·critic·optimizer는 새로 시작한다.
관측 52차원과 critic 3개를 유지하고 가중치는 `[1, 0, 0.3]`이다.

첫 실행 시 별도 시뮬레이터 프로세스에서 64환경으로 기립 정책을 재생한다.
양쪽 뒷발 지지, 앞발·몸통·calf 비접촉, 기립도 >0.9, 높이 ≥0.75m,
선속도 <0.2m/s, 각속도 <0.5rad/s를 0.3초 유지한 상태만 0.2초 간격으로 수집한다.
최대 2,048개를 저장하며, 시뮬레이션 60초 안에 최소 256개도 모으지 못하면
이유를 출력하고 학습을 중단한다. 고정 두발 초기자세로 조용히 대체하지 않는다.

각 런의 `params/standing_states.pt`에 몸통 자세·속도, 관절각·속도,
직전 action·관절 목표값과 원본 기립 모델 경로·SHA256을 보관한다.
Play와 학습 재개는 **해당 런의 상태 묶음**을 사용하므로 파일을 모델과 함께 보관해야 한다.
이 상태 묶음은 물리 엔진의 전체 스냅샷이 아니다. 접촉 센서는 리셋 후 다시 계산하며,
지연 이력은 저장된 마지막 목표값으로 채운다. 부분 리셋은 다른 환경의 이력을 변경하지 않는다.

```bash
# 기립 모델 직접 지정
python train_modes.py --training_profile quad_return \
  --stand_checkpoint /경로/stand_hold/model_N.pt --num_envs 4096 --headless

# 이미 수집한 상태 재사용: 기립 재생을 생략하고 새로운 복귀 학습 시작
python train_modes.py --training_profile quad_return \
  --state_bank /경로/기존복귀런/params/standing_states.pt --num_envs 4096 --headless

# 복귀 학습 재개: 기존 런의 bank를 새 런에 복사하고 optimizer도 복원
python train_modes.py --training_profile quad_return \
  --resume_path /경로/quad_return/model_N.pt --num_envs 4096 --headless

# 특정 복귀 모델과 고정 seed 초기 상태로 평가
python play_modes.py --training_profile quad_return --checkpoint /경로/model_N.pt \
  --num_envs 64 --evaluate --evaluation_seconds 30 \
  --evaluation_output /tmp/quad_return_eval.json --headless
```

복귀는 10초 안에 네 발 안정 조건을 0.3초 만족해야 성공한다. 에피소드는 15초이며,
성공 후에도 정지를 유지하고 첫 연속 5초 유지 여부를 별도로 평가한다.
앞발 착지는 허용한다. 몸통·calf 지지 상태는 성공으로 세지 않고 기존 접촉 페널티를 적용한다.
보행·발 들기·기립 전용 hip 정렬 보상은 적용하지 않는다.

TensorBoard `Return/`에는 `success_rate`(완료된 시도 기준), `mean_return_time`,
`hold_5s_rate`, `body_contact_rate`, `calf_contact_rate`, `failures` 및 원시 횟수를 기록한다.
5초 평가 전에 정상 에피소드가 끝나거나 수동 리셋되면 `hold_censored`로 기록한다.
복귀 시간 평균은 성공 사례만 포함하므로 성공률과 함께 본다.
평가는 최소 한 에피소드 길이인 15초를 실행하며, 아직 진행 중인 시도는 완료 성공률의 분모에 넣지 않는다.

검증 명령(workspace 루트):

```bash
python scripts/tools/test_standing_states.py
python scripts/tools/verify_quad_return.py --state_bank /경로/standing_states.pt --headless
```

2026-10-22 구현 검증: 실제 기립 모델에서 2,048개 상태 수집, 전체·부분 리셋 및 지연 버퍼 격리,
성공·실패 판정, 64환경·5회 PPO 업데이트, CLI 자동 수집·학습·resume·play·평가,
기존 기립·통합 모드 회귀 검사까지 통과했다.
이 5회 업데이트 모델은 안정적인 복귀 정책이 아니며 본학습은 별도로 실행해야 한다.
[검증 기록](../../outputs/quad_return_validation/2026-10-22/summary.json).

## 학습된 세 actor를 통합: 교사 증류 → PPO

기립(`stand_hold`), 두발 보행(`biped`), 네발 복귀(`quad_return`)를 각각 학습한 뒤 실행한다.
기존 `--init_biped`는 actor 하나만 초기화한다. 세 정책을 활용하려면 **`--distill_teachers`**를 사용한다.

```bash
python train_modes.py --training_profile modes --distill_teachers \
  --num_envs 4096 --headless
```

기본적으로 각 profile의 최신 런에서 가장 큰 번호의 체크포인트를 한 번 선택한다.
동작을 확인한 특정 모델을 쓰려면 다음처럼 지정한다.

```bash
python train_modes.py --training_profile modes --distill_teachers \
  --teacher_stand /path/to/stand_hold/model_120700.pt \
  --teacher_biped /path/to/biped/model_9999.pt \
  --teacher_return /path/to/quad_return/model_2500.pt \
  --num_envs 4096 --headless
```

실행 순서:

1. 각 교사의 저장된 환경·학습 설정을 읽어 관측 차원, 기준 관절각, action scale,
   PD·지연·속도 제한, 관절 순서, 정규화 설정을 검사한다. 원본 actor와 복귀용 초기상태
   bank를 런의 `teachers/`에 복사하고 원본 경로·SHA256을 `params/teachers.json`에 기록한다.
2. 학생 actor는 기립 교사로 초기화한다. critic은 새로 시작하며 초기 행동 표준편차는 0.3이다.
3. **모방 2000회**: 현재 실행 모드에 맞는 교사의 결정적 행동을 학습한다. 보행 교사는
   공통 관측 앞 48개(새 위상 teacher는 clock 2개 추가), 나머지 교사는 기존 52개를 받는다.
   처음에는 교사가 로봇을 움직이며,
   70% 진행 시점까지 학생 행동 비율을 늘린다. 마지막 30%는 학생이 직접 움직이는
   상태에서 교사의 정답 행동을 학습한다. 모드마다 최대 8192개 표본을 보관하고 같은 수로
   샘플링한다. 사용한 행동은 실제 action history에 반영된다.
4. **PPO 기본 10000회**: 학생만 로봇을 움직인다. 기존 3-critic PPO 손실에 모드별로
   균형을 맞춘 교사 행동 MSE를 더한다. 계수는 1.0에서 시작해 PPO 2000회 동안 0으로
   감소한다. 교사 행동으로 실행한 transition은 PPO에 넣지 않는다.

`--distill_iterations`는 모방 횟수, `--max_iterations`는 그 **이후 PPO 횟수**다.
`--teacher_anchor_coef`, `--teacher_anchor_iterations`로 PPO 교사 손실을 조정한다.
이 기본값들은 초기 설정이며 정상 동작을 보장하는 수렴 기준은 아니다.

통합 증류 학습에서는 1번 모드에 기립 hip 정렬 보상을 유지한다. 기립 진입의 20%는
에피소드 종료까지 1번을 유지하며, 나머지는 기존 유지→보행→복귀 순환을 경험한다.
이 확률은 수집 스텝 비율과 다르다. 복귀로 시작하는 환경은 복귀 교사가 사용했던
기립 상태 bank에서 초기화한다. **실행 중 모드 전환에서는 상태를 덮어쓰지 않는다.**
4족 보행은 학습하지 않으며, 수동 재생에서 1번은 자동으로 2번으로 바뀌지 않는다.

모방 전 교사 조합, 모방 후 학생, PPO 종료 후 학생을 각각 기본 1500스텝 진단한다.
`teacher_baseline_*.json`, `distilled_student_*.json`, `ppo_student_*.json`에 모드별 표본 수,
실패 횟수, 준비 자세 비율, 몸통·calf 접촉 비율, 보행 속도 오차, 리셋을 제외한 전환 횟수를
저장한다. 한 발을 드는 보행에서는 두 뒷발 준비 조건의 비율이 낮을 수 있으므로,
그 비율만으로 보행 성패를 판단하지 않는다. 해당 진단은 학습 환경·DR에서의 짧은 점검이다.
기립 진입은 양쪽 뒷발 접촉을 요구하지만, `stand.hold_passed`의 5초 유지 판정은
뒷발 하나 이상 접촉이면 허용한다. 몸통 방향·높이 및 앞발/몸통/calf 비접촉 조건은 유지한다.
이 변경은 유지 통계만 바꾸며 보상·종료·보행 진입 조건은 바꾸지 않는다.
2026-10-23 변경 이전 로그는 양발 연속 접촉 기준이므로 새 로그와 직접 비교하지 않는다.
이미 실행 중인 학습에는 파일 수정이 반영되지 않으며, 재실행부터 새 기준을 사용한다.
`--integration_eval_steps 0`은 진단을 생략한다.

```bash
# 연결 확인용: 모방 5회 + PPO 5회 (동작 수렴 검증이 아님)
python train_modes.py --training_profile modes --distill_teachers \
  --num_envs 64 --distill_iterations 5 --max_iterations 5 \
  --integration_eval_steps 0 --log_root /tmp/b2_integration_smoke --headless

# 이어서 학습: 저장된 교사와 스케줄 자동 복원. --distill_teachers를 다시 넣지 않는다.
python train_modes.py --training_profile modes \
  --resume_path /path/to/run/model_9999.pt --num_envs 4096 --headless

# 통합 학생 하나만 재생. 교사 파일은 재생에 필요하지 않다.
python play_modes.py --training_profile modes --mode 1 --num_envs 4
python play_modes.py --training_profile modes --mode 2 --vx 0.2 --num_envs 4
```

로그는 `b2_modes_multi_critic/<run>/`에 저장된다. `Distillation/*`에서 모드별 현재 MSE,
재생 버퍼 MSE, 교사 행동 확률, 표본 수를 확인하고, PPO의 `Loss/teacher_mse`와
`Loss/teacher_coefficient`를 함께 본다. 교사 손실이 0이 된 후에는 teacher_mse도 0으로
기록되며, 이 값은 그때의 모방 정확도 측정값이 아니다.

`imitation_N.pt`는 모방 중간 저장, `distilled.pt`는 모방 완료 저장이며 명시적인
`--checkpoint`/`--resume_path`로 사용할 수 있다. 최신 모델 자동 선택은 PPO의
`model_N.pt`만 대상으로 한다. 통합 재학습 재개에는 런의 `teachers/`도 함께 보존한다.
재개 시 모방/PPO 진행 횟수·optimizer·교사 스케줄은 복원되지만 시뮬레이션과 모방 버퍼는
새로 시작하므로 비트 단위로 동일한 궤적을 재현하는 기능은 아니다. 현재 단일 GPU만 지원한다.

### 통합 보행 보상 조정 (2026-10-23)

`modes`의 2번 보행 모드는 선속도 추종 분모 `0.025`(기존 `0.05`),
yaw 추종 분모 `0.05`(기존 `0.25`)를 사용한다. 선속도는 전후·좌우 오차 제곱합에
같은 분모를 적용한다. 별도 `biped` 태스크의 설정은 변경하지 않았다.
1번 기립·유지와 3번 복귀에서는 이 추종 보상이 계속 0이다.
학습 중인 프로세스에는 적용되지 않으며 `--resume_path`로 재개할 때 새 설정을 사용한다.
보상 정의가 바뀌므로 변경 전후 총보상 값만으로 성능을 비교하지 않는다.

한 발 들기 보상은 통합 2번에도 적용된다. 한쪽 뒷발만 지지하고 반대쪽 발이
최대 0.5초 공중에 있을 때, 발 높이 0.06m까지 보상이 증가한다. 이동 명령과
기립 자세 조건을 만족해야 하며, 앞발·몸통·calf 접촉 중에는 주지 않는다.
양발 지지와 양발 공중 상태에는 발 들기 보상이 0이지만, 좌우 교대 순서를
강제하거나 양발 동시 점프에 별도 페널티를 주는 구조는 아니다.
접지 중인 뒷발의 수평 속도 제곱에는 기존 미끄러짐 페널티가 적용된다.
따라서 추종 분모 조정만으로 발 비비기나 동시 점프가 사라진다고 보장할 수 없다.

## 4족 보행·전도 복귀 teacher (2026-10-26)

두 profile은 기존 `modes` 계열의 로봇·PD·지연·관절 순서·정규화 규칙을 사용한다.
Actor 48차원, critic 관측 56차원, `posture / locomotion / safety` 3개 critic이다.
관측의 관절 기준은 기존 두발 관측 기준을 유지하고, 제어 기준은 `modes._quad_pose`와 같은
hip=0, thigh=0.7732, calf=-1.5rad이다. 목표각은 `quad_pose + 0.25 * action`이며
두발 pose blend와 gait clock은 사용하지 않는다. `is_standing`과 beta는 0이다.
기존 `b2` history 정책과는 다른 profile이다.

```bash
python train_modes.py --training_profile quad_walk --num_envs 4096 --headless
python train_modes.py --training_profile fall_recovery --num_envs 4096 --headless
```

`quad_walk`은 기본 높이 0.58m에서 시작하고 몸통 x/y 선속도와 z 각속도를 추종한다.
vx ±0.3, vy ±0.2m/s, yaw ±0.3rad/s이며 정지 명령을 포함한다.
이동 중 발 touchdown/clearance, 미끄러짐, 체공을 평가하고, 정지 중 발 들기 보상은 끈다.
보행 중 네 발 동시 접촉은 요구하지 않는다. 지속적인 전도·과도한 낮은 높이 또는
유효하지 않은 물리 상태에서 실패하며, 에피소드는 20초다.

`fall_recovery` 첫 학습은 별도 시뮬레이터에서 접은 관절 자세의 로봇을 지면 위 1.2m에
배치한 뒤 PD 목표를 유지하며 2초 안착시킨다. 실제 투영 중력으로 좌/우/엎어짐/뒤집힘을
분류하고, 낮은 속도·지면 접촉·링크 위치 조건을 통과한 상태를 종류별 최대 256개 수집한다.
종류마다 최소 64개가 없으면 학습을 중단한다. 공중 자세를 그대로 초기 상태로 쓰지 않는다.
이 bank는 평지에서 안착시킨 합성 분포이며, 실제 정책의 낙상 분포 전체를 대표하지 않는다.

몸통·관절 위치/속도, 이전 action, 관절 목표를 `params/fallen_states.pt`에 저장한다.
리셋은 이 상태를 복원하고 actuator 지연 이력을 해당 목표로 채운다.
물리 엔진 전체의 접촉 스냅샷은 아니므로 접촉 센서는 물리 계산에서 다시 갱신한다.
초기 커리큘럼은 엎어짐 60%·좌우 누움 각 20%, 다음 단계는 좌우/엎어짐 각 30%·뒤집힘 10%,
마지막 단계는 네 종류 균등이다. 엎어진 상태의 다리 펴기부터 함께 학습한다.
256개 이상 완료된 시도의 성공률이 70% 이상일 때 다음 단계로 이동한다.
커리큘럼 단계와 진행 중 집계는 checkpoint의 `infos.quadruped_teacher`에 저장한다.

전도·낮은 높이·몸통 접촉만으로 종료하지 않는다. 10초 안에 아래 조건을 연속 0.5초
만족해야 복구 성공이며 에피소드는 15초다.

- `-gravity_z > 0.9`, 높이 0.58±0.10m
- 네 발 접촉, 몸통·calf 비접촉
- 몸통 선속도 <0.2m/s, 각속도 <0.5rad/s

성공 후 첫 연속 3초 유지 여부를 별도 기록한다. 복구 후에도 성공 상태 유지를 학습하며,
몸통 방향·높이가 회복되는 정도에 따라 자세·접촉 보상을 강화하고, 정지·회전 억제는
복구 성공 후 유지 단계에 적용한다. 복구 전 높이는 선형 진행도를 보상해 다리 펴기를 돕는다.
모든 전도 상태에서 토크·관절 한계·충격 항은 적용한다. locomotion critic 가중치는 0이다.
실제 뒤집힘 복구 성능은 아래 평가 결과로 판단해야 한다.

```bash
# 기존에 수집한 전도 상태로 새 학습
python train_modes.py --training_profile fall_recovery \
  --state_bank /path/to/fallen_states.pt --num_envs 4096 --headless

# 재개 시 원래 bank를 새 런으로 복사하고 원래 task 설정·커리큘럼을 복원
python train_modes.py --training_profile fall_recovery \
  --resume_path /path/to/run/model_N.pt --num_envs 4096 --headless

python play_modes.py --training_profile quad_walk --vx 0.2 --num_envs 4
python play_modes.py --training_profile fall_recovery --num_envs 4

python play_modes.py --training_profile quad_walk --evaluate --num_envs 64 \
  --evaluation_output /tmp/quad_walk_eval.json --headless
python play_modes.py --training_profile fall_recovery --evaluate --num_envs 64 \
  --evaluation_output /tmp/fall_recovery_eval.json --headless
```

Play는 선택한 profile의 최신 checkpoint를 쓰고 저장된 task 설정을 복원한다.
복구 teacher의 재생에는 같은 런의 `params/fallen_states.pt`가 필요하다.
수동 재생도 학습 커리큘럼 단계와 관계없이 네 전도 종류를 모두 샘플링한다.
평가는 고정 seed로 명령별 7개 케이스, 또는 모든 4개 전도 클래스를 개별 평가한다.
각 케이스는 환경별 첫 시도만 집계하고 자동 리셋 후 표본을 제외한다.
종료 직전 상태는 포함한다. 복구 평가는 최소 1에피소드를 실행한다.
복구 시간 평균은 성공 사례만 포함하므로 성공률과 함께 확인한다.

각 런의 `params/teacher_contract.json`에 관측/제어 기준·bank SHA256·소스 SHA256을,
`source_snapshot/`에 학습 소스를 저장한다. 모델과 `params/`를 함께 보관한다.
새 teacher는 현재 3-teacher 학생에 아직 연결하지 않았다. 학생의 모드·관측 변환·
teacher 선택·전환 상태 분포는 다음 통합 단계에서 구현한다.

검증(workspace 루트):

```bash
python scripts/tools/test_quadruped_teachers.py
python scripts/tools/verify_quadruped_teachers.py --training_profile quad_walk --headless
python scripts/tools/verify_quadruped_teachers.py --training_profile fall_recovery \
  --state_bank /path/to/fallen_states.pt --headless

# 두 teacher의 순차 학습→재생→평가. 상태는 OUTPUT/status.json에 저장.
python scripts/tools/run_quadruped_teachers.py --output /path/to/OUTPUT \
  --state_bank /path/to/fallen_states.pt --num_envs 512 --iterations 200

# 이전 실험에서 각 profile을 재개. 새 OUTPUT 디렉터리를 사용한다.
python scripts/tools/run_quadruped_teachers.py --output /path/to/NEXT_OUTPUT \
  --resume_from /path/to/OUTPUT --num_envs 2048 --iterations 10000
```

Supervisor는 OOM일 때 환경 수를 반감하고 최대 3회 시도한다. 다른 실패는 기록하고
독립적인 나머지 profile을 진행한다. 완료 마커와 checkpoint의 유한값을 확인한다.
학습 완료와 정책의 동작 성공은 별개이며 평가 JSON을 함께 확인한다.
`--profiles fall_recovery`로 한 teacher만 실행할 수 있다. 서로 다른 예비 실험을 사용할 때는
`--recovery_resume_from /path/to/RECOVERY_OUTPUT`으로 복구 teacher의 원본만 지정한다.
`--require_completed_source`는 각 원본의 학습·재생·평가 통과를 확인하고 본학습을 시작한다.
