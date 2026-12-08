# Deploy handoff: elevation-map RL 정책을 b2_deploy_ws에 올리기

이 문서의 19,200 체크포인트는 기존 PPO 번들입니다. 새 constraint PPO 번들도 관측 762개와 관절 출력 12개를 사용합니다. 새 모델은 proprio 이력에서 몸통 선속도를 자체 추정하므로 선속도 3칸은 0으로 채울 수 있습니다. 각 번들의 `params/env.yaml`에 해당 모델의 입력 계약이 들어 있습니다.


작성 2026-12-06. 대상: `~/ros2_ws/src/b2_deploy_ws`에 이 정책의 실행 경로를 추가하는 사람(또는 세션).
기존 `vision_rl`(depth) 경로와 같은 자리에 handler 하나를 더 넣는 작업이다.

이 문서는 **정책이 무엇을 입력으로 기대하는지**만 정한다. deploy 쪽 구조(스레드, 토픽, 클래스 배치)는 정하지 않는다.
숫자의 기준은 항상 번들의 `params/env.yaml` → `deployment`이고, 이 문서와 다르면 번들이 맞다.

## 1. 넘기는 것

번들 위치:
`elevation_RL_ws/logs/b2_elevation/2026-12-06_00-34-03_395585_stairs_noedge/model_19200_export/`

| 파일 | 내용 |
| --- | --- |
| `policy.onnx` | `observations[N,762] → actions[N,12]`, opset 17, 배치 축만 가변. 상태 없음(순환층 없음) |
| `policy.pt` | 같은 네트워크의 TorchScript |
| `params/env.yaml` | `deployment`(배포 계약, schema `pkiro_b2_elevation` v1) + `training_environment`(학습 설정 전체) |
| `params/agent.yaml` | PPO·네트워크 설정 |
| `golden.npz` | `observations[30,762]`, `actions[30,12]`. **무작위 입력**에 대한 네트워크 출력. ONNX 로딩 검증용이고, 관측 조립 검증에는 못 쓴다 |
| `obs_mean.txt`, `obs_std.txt` | 0과 1 (정규화 없음). 기존 로더 호환용 |

다른 체크포인트로 다시 뽑으려면 `python scripts/export.py --checkpoint <model.pt>` (Isaac Sim 불필요).

vision 번들과 다른 점: ONNX가 **하나**다. encoder/actor 분리, GRU hidden, depth 전처리가 없다.

## 2. 이 정책의 상태

- 학습: Isaac Lab, 4096대, 19,200 iteration. 관측 노이즈와 높이 스캔 모델(아래 5장)을 켠 채 학습했다.
- 학습 종료 시 curriculum 난이도(0~9): 평지 5.5, 내리막 계단 5.6, 오르막 계단 4.3. 오르막 4.3은 단 높이 약 15 cm에 해당한다.
- **MuJoCo와 실기에서는 한 번도 돌려보지 않았다.** 높이 스캔 모델의 일부 항목은 실측이 아니라 코드에서 추론한 값이다(`height_scan_model.md`에 항목별 근거 표시).
- 지형은 평지·계단뿐이다. gap, 경사로, 장애물 넘기는 학습하지 않았다.

## 3. 제어 루프

| 항목 | 값 |
| --- | --- |
| 정책 주기 | 50 Hz (0.02 s) |
| 액션 | 12개, 관절 위치 목표의 오프셋 |
| 목표 관절각 | `default + scale × clip(action, −10, 10)` |
| scale | hip 0.125, thigh 0.25, calf 0.25 |
| default | hip 0.0, thigh 0.7732, calf −1.5 |
| PD | Kp 160, Kd 5 |
| 관절 순서 | `FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh, FR_thigh, RL_thigh, RR_thigh, FL_calf, FR_calf, RL_calf, RR_calf` |

관절 순서·scale·default·PD는 기존 vision 번들과 같다. 학습에서는 PD 명령에 0~25 ms 무작위 지연이 들어갔다.

`previous_action` 관측에는 **clip 뒤, scale 전** 값을 넣는다.

## 4. 관측 762

한 스텝의 순서: ① 속도 명령 읽기 → ② 보행 clock 갱신(4.2) → ③ 관측 조립 → ④ 추론.

| offset | 크기 | 내용 | 배율 | 비고 |
| --- | --- | --- | --- | --- |
| 0 | 3 | 몸통 각속도 | ×0.25 | body 프레임, rad/s |
| 3 | 3 | projected gravity | ×1 | body 프레임, 정지 직립이면 (0, 0, −1) |
| 6 | 3 | 속도 명령 `[vx, vy, wz]` | ×1 | body 프레임, m/s·m/s·rad/s |
| 9 | 12 | 관절각 − default | ×1 | rad |
| 21 | 12 | 관절 각속도 | ×0.05 | rad/s |
| 33 | 12 | 이전 액션 | ×1 | 3장 참고 |
| 45 | 4 | 보행 clock `[FL, FR, RL, RR]` | – | 4.2 |
| 49 | 187 | 높이 스캔 | – | 5장 |
| 236 | 3 | 몸통 선속도 | ×2.0 | body 프레임, 상태 추정기 값 |
| 239 | 33 | privileged | – | **0으로 채운다.** 내보낸 모델은 이 구간을 읽지 않는다 |
| 272 | 490 | proprio 이력 10 × 49 | – | 4.1 |

앞의 49개(offset 0~48)를 "proprio 프레임"이라 부른다.

### 4.1 proprio 이력

- 프레임 10개를 **오래된 것부터** 이어 붙인다. 마지막 칸이 **이번 스텝의** proprio 프레임이다(offset 0~48과 같은 값).
- RL 진입(리셋) 시: 10칸 전부를 현재 프레임으로 채운다.
- 이력에는 명령·이전 액션·clock도 포함된다(49개 전체).

### 4.2 보행 clock

1.4 Hz 고정 trot. 관측을 만들기 **전에** 매 스텝 갱신한다.

```
t        = (t + dt × 1.4) mod 1                      # dt = 0.02
phase_i  = (t + offset_i) mod 1                      # offset = [0.0, 0.5, 0.5, 0.0]  (FL, FR, RL, RR)
standing = |vx| < 0.05 and |vy| < 0.05 and |wz| < 0.05
latch_i  = standing and (latch_i or phase_i < 0.05)  # 정지 명령: 각 발이 다음 착지 시점에 멈춘다
if latch_i: phase_i = 0
s = 0.6                                              # stance 비율
w = phase_i × 0.5 / s                    if phase_i < s
    0.5 + (phase_i − s) × 0.5 / (1 − s)  otherwise
clock_i = sin(2π × w)
```

RL 진입 시 `t = 0`, `latch = false`. 첫 관측은 `t`를 한 번 전진시킨 뒤의 값이다.

정책은 이 clock에 맞춰 발을 떼도록 학습됐다. clock이 틀리면 보행이 무너지므로 5장 다음으로 중요하다.

### 4.3 속도 명령 범위

`vx` ±1.0 m/s, `vy` ±0.5 m/s, `wz` ±0.5 rad/s. 밖의 값은 학습 분포 밖이다.
세 값이 모두 0.05 미만이면 네 발로 서는 동작이 된다. 조이스틱 deadband를 0.05보다 작게 두면 미세 입력에서 제자리걸음을 한다.

## 5. 높이 스캔 187

### 5.1 정의

- 격자: x 17점 × y 11점, 간격 0.1 m. x는 −0.8 ~ +0.8 m(앞이 +), y는 −0.5 ~ +0.5 m(왼쪽이 +).
- 프레임: 원점은 base_link, 축은 **base yaw만** 따라 돈다. roll·pitch는 반영하지 않는다(중력 정렬).
- 순서: `index = i_y × 17 + i_x`. 두 축 모두 음수 끝에서 시작한다. 즉 첫 17개가 y = −0.5 m 줄이고 그 안에서 x가 −0.8 → +0.8.
- 값: `clip(base_z − ground_z − 0.5, −1, 1)`, 단위 m, world z. 평지에 0.55 m로 서 있으면 전부 약 +0.05.
- `base_z`: 맵을 만든 것과 **같은 odometry**(`/kf/odom`)의 z.

### 5.2 학습이 가정한 맵 읽는 방식

| 항목 | 학습이 가정한 것 |
| --- | --- |
| 샘플 시점 | **매 정책 스텝**, 그 시점의 최신 base pose(xy, yaw, z)로 맵을 읽는다 |
| 맵 셀 | 5 cm 격자에서 가장 가까운 셀 값 |
| 미관측 셀 | 5 cm 격자에서, 연결된 미관측 영역을 **그 경계의 가장 낮은 높이**로 채운다. 그 다음 한 칸씩 건너 0.1 m 격자로 뽑는다 |
| 지연 | 샘플 pose가 0~2 스텝(0~40 ms) 늦는 것까지 학습에 포함 |
| 반복 | 스텝의 20 %는 직전 스캔이 그대로 다시 들어오는 것까지 포함 |

### 5.3 지금 `b2_terrain_planning` 발행물과의 차이

`elevation_mapping_runner.py`가 `policy_heightmap` / `policy_mask`를 발행하지만 **이 정책에 그대로 넣으면 안 된다.** (2026-12-05 코드 기준)

| 항목 | 지금 발행물 | 이 정책이 기대하는 것 |
| --- | --- | --- |
| 점 개수 | 32 × 20 = **640** | 17 × 11 = **187** |
| 격자 | 0.05 m 간격 | 0.1 m 간격 (범위 1.6 × 1.0 m는 같음) |
| 점 위치 | 셀 중심: x = −0.775 … +0.775 (양 끝 미포함) | 끝점 포함: x = −0.8 … +0.8 |
| 값 | `ground_z − base_z` | `clip(base_z − ground_z − 0.5, −1, 1)` (부호 반대, 오프셋, clip) |
| 순서 | `[x][y]` | `i_y × 17 + i_x` |
| 미관측 셀 | 최근접 유효값 | 경계 최소값 |
| crop pose | 마지막 LiDAR 스캔 시점(10 Hz), 50 Hz로 재발행 | 매 스텝 최신 pose |

앞의 다섯(개수·격자·점 위치·값·순서)은 반드시 맞춰야 한다.

**발행된 640점을 솎아서는 187점을 만들 수 없다.** 발행 격자의 점은 ±0.025, ±0.075, … 에 있고 학습 격자의 점은
0, ±0.1, … 에 있어서 반 칸(2.5 cm) 어긋난다. crop을 다시 잘라야 한다. `get_policy_crop`은 점을
`(i − (n−1)/2) × resolution`, `n = round(length / resolution)`으로 놓으므로 코드 수정 없이 파라미터만으로 맞출 수 있다:

| 목적 | `policy_crop_length_x` | `policy_crop_length_y` | `policy_crop_resolution` | 결과 |
| --- | --- | --- | --- | --- |
| 5 cm 격자에서 채운 뒤 솎기 (학습 가정 그대로) | 1.65 | 1.05 | 0.05 | 33 × 21, x = −0.8 … +0.8. 채운 뒤 `[::2, ::2]` → 17 × 11 |
| 바로 0.1 m 격자 | 1.7 | 1.1 | 0.1 | 17 × 11, x = −0.8 … +0.8. 채움이 0.1 m 격자에서 일어나 학습 가정과 조금 다름 |

그 뒤 값은 `clip(−H − 0.5, −1, 1)` (`H = ground_z − base_z`), 순서는 `[x][y]` → `i_y × 17 + i_x`로 바꾼다.

뒤의 둘은 맞추는 쪽을 권한다. 못 맞추면 그 동작을 학습에 넣어 다시 학습해야 한다:

- crop pose를 스캔 시점에 묶어 둘 경우 → `env_cfg.scan`의 `hold_steps = 5`, `latency_steps = (2, 5)`로 재학습.
- 최근접 채움을 유지할 경우 → 스캔 모델의 채움 규칙을 최근접으로 바꿔 재학습. 내리막 계단 모서리가 약 6 cm 더 멀리 보인다.

매 스텝 최신 pose로 읽으려면 RL 쪽이 world 고정 맵 조각을 들고 있다가 50 Hz로 직접 조회하는 구조가 필요하다(권장안일 뿐, 구조는 deploy에서 정한다).

### 5.4 학습에 넣은 스캔 오차 범위

실기 맵이 이 범위 안이면 학습 분포 안이다. 근거와 항목 설명은 `height_scan_model.md`.

| 항목 | 범위 |
| --- | --- |
| 스캔 전체 z 오프셋 | ±5 cm, 천천히 변함 |
| 기울기 | 축당 ±5 cm/m |
| 셀 잡음 | σ 0.5~2 cm, 지형에 고정(매 스텝 흔들리지 않음) |
| 미관측 셀 | 0~8 % + 내리막 단 뒤 가림 |
| 진행 방향 밀림 | 속도 × 0.03~0.13 s |
| yaw 오차 | ±0.05 rad |

실측에서 발밑 맵이 12~96 cm 어긋난 주행(odom z 드리프트)이 있었다. 이건 학습 범위가 아니다. 파이프라인에서 막거나, 감지되면 RL을 내려야 한다.

## 6. deploy에서 해야 할 일

기존 `vision_rl` 경로를 기준으로 본 목록이다. 파일 이름은 2026-12-06 `main` 브랜치 기준.

1. **handler 추가.** `include/rl_policy_selection.h`의 `RobotPolicyHandler`가 `song`, `vision_rl`만 허용한다. 새 handler(예: `elevation_rl`)와 `lib_onnx/model/<handler>/selected.yaml`을 추가한다.
2. **schema 분기.** `vision_parkour_policy.cpp`는 `deployment.schema == pkiro_b2_vision_parkour`만 받는다. `pkiro_b2_elevation` v1용 실행 경로가 필요하다. 계약 키 이름이 vision 것과 다르다(`model.file`, `gait.frequency_hz` 등). 번들의 `env.yaml`을 보고 맞춘다.
3. **관측 조립.** 4장. vision 경로와 다른 점: clock 4개(8개 아님)와 그 계산식, heading 칸 대신 속도 명령 3개, proprio 49(53 아님).
4. **높이 스캔 입력.** 5장. `vision_depth_bridge.cpp` 자리에 맵을 받는 bridge가 필요하고, planner 쪽 발행 형식도 5.3대로 정해야 한다.
5. **몸통 선속도.** offset 236. 기존과 같이 상태 추정기 값을 body 프레임으로.
6. **검증.** 아래 7장.

vision 경로에서 **필요 없어지는 것**: depth 전처리, encoder ONNX, GRU hidden 관리, 5스텝마다 encoder 실행, 카메라 프레임 버퍼.

## 7. 검증 순서 (권장)

1. `golden.npz`로 ONNX 출력 일치 확인(오차 1e-4 이내). 네트워크 로딩만 검증된다.
2. 평지 MuJoCo에서 스캔을 **상수**(전부 `base_z − 0.5`에 해당하는 값, 약 +0.05)로 넣고 보행 확인. 관측 조립·clock·액션 경로를 스캔과 분리해서 본다. 이 정책은 Isaac에서 평지 0.8 m/s 명령에 0.77 m/s로 걸었다(이전 체크포인트 기준 측정).
3. 실제 맵을 연결하고 평지 → 낮은 계단 순서로.
4. 관측 조립을 수치로 맞춰 보고 싶으면, Isaac 재생에서 관측과 원시 상태를 스텝별로 뽑은 기준 시퀀스를 만들어 줄 수 있다. 지금 번들에는 없다(요청 시 학습 쪽에서 추가).

## 8. 운용 주의

- **시작은 평지에서.** 맵 초기화 때 몸통 아래를 평지로 채운다. 계단 위에서 시작하거나 맵이 리셋되면 스캔이 틀린다.
- **본 적 없는 쪽으로 후진 금지.** 바로 뒤 2 m는 그 자리에서 관측되지 않는다. 지나온 길로의 후진은 맵이 기억하므로 괜찮다.
- **gap은 보이지 않는다.** 좁고 깊은 틈은 바닥이 관측되지 않아 채움 후 메워져 보인다. 이 정책은 gap을 학습하지 않았다.
- **질량.** 학습 USD의 로봇 질량은 74.6 kg(±5 kg 랜덤화)이다. 실기가 크게 다르면 서 있는 높이부터 달라진다.
- **몸통 높이.** 정책은 지면 기준 약 0.55 m를 유지하도록 학습됐다.

## 9. 참고 파일 (학습 쪽)

| 파일 | 볼 것 |
| --- | --- |
| `source/b2_elevation/b2_elevation/env.py` | `_get_observations`(관측 조립), `_update_gait`(clock), `_pre_physics_step`(액션) |
| `source/b2_elevation/b2_elevation/env_cfg.py` | `commands`, `gait`, `noise`, `scan` |
| `source/b2_elevation/b2_elevation/scan_model.py` | 학습에서 스캔을 만드는 방식 |
| `scripts/deploy_bundle.py` | 계약 생성 코드 |
| `scripts/policy_io.py` | `ElevationInference`: 내보낸 네트워크의 입력 슬라이스 |
| `docs/height_scan_model.md` | 실기 맵 특성, 스캔 모델 설계와 근거 |
