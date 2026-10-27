# B2 modes 모델 백업 및 배포 파일

백업 시점: 2026-10-25T08:49:26.605572+00:00 (UTC). 저장 완료된 최신 체크포인트를 이 시점에 고정했다.
통합 모델: `model_29999.pt`, 원본 런 `2026-10-23_20-56-56_014766`.
이 모델은 **54입력 / 12출력 / 50Hz** 모델이다.

## 파일

- `policy.onnx`: 동적 batch, float32 `observations[N,54]` → `actions[N,12]`.
- `policy.pt`: 같은 actor의 TorchScript. 학습 체크포인트가 아니다.
- `checkpoints/modes/model_29999.pt`: optimizer·critic·증류 진행 상태를 포함한 원본 전체 PT.
- `checkpoints/modes/params/`: 원본 학습 YAML, teacher 기록. `teachers/`: 동결 actor와 복귀 상태 bank.
- `params/env.yaml`: 배포 관측 순서·스케일·기준각·PD·모드 조건과 원본 환경 설정.
- `params/agent.yaml`, `params/env.pkl`, `params/agent.pkl`: 일반 dict 설정. pkl은 Isaac 클래스 인스턴스가 아니다.
- `obs_mean.txt`, `obs_std.txt`: 54개 0/1. 관측 통계 정규화 없음; 각 feature 스케일은 env.yaml 참고.
- `deployment_reference.py`: NumPy 관측 조립·action→관절 목표각 변환 참고 함수.
- `source_snapshot/`, `original_run_git/`, `assets/`: export 시점 코드, 가능한 원본 run git 기록, USD 자산.
- `validation/`: 384개 관측의 PyTorch 출력과 TorchScript/ONNX Runtime 비교 결과.
- `manifest.json`, `SHA256SUMS`: 원본 경로·teacher 관계·무결성 기록.

Teacher 전체 체크포인트와 각각의 원본 params:
- stand_hold: `checkpoints/stand_hold/model_120700.pt` (학습에 사용한 teacher와 동일: True)
- biped: `checkpoints/biped/model_15800.pt` (학습에 사용한 teacher와 동일: True)
- quad_return: `checkpoints/quad_return/model_2500.pt` (학습에 사용한 teacher와 동일: True)

## 배포 연결

기존 RL_ws_50hz의 history 490차원 입력 계약과 다르다. 입력은 **현재 상태 54개**이고 별도 history encoder가 없다.
위상 입력 포함: 관측 52/53번에 sin/cos를 붙인다. 주기 0.84초, 명령 임계값 0.01. mode 2에서 이동/회전 명령이 있을 때만 활성화한다.
초기화·모드 진입 시 phase는 0 또는 0.5; actor 추론 뒤 한 번씩 advance_gait_phase로 갱신한다.
정지 시 두 특징은 모두 0이며, clock 갱신 시 phase도 0으로 돌아간다.
build_observation에 gait_phase와 저장된 gait_command_threshold를 전달해야 54개 특징을 만든다.
ONNX 출력은 관절각이 아니라 **raw action mean**이다. action을 ±100으로 자르고, active mode와 현재 몸통
기립도로 정한 기준각에 `0.25*action`을 더한다. 상세식은 `params/env.yaml`과 `deployment_reference.py`에 있다.
관측의 관절 위치 기준은 4족 모드에서도 항상 upright reference이며, previous action은 직전의 clipped action이다.
`mode 1=기립/유지`, `2=두발 보행`, `3=복귀/네발 정지`. one-hot에는 요청 모드가 아닌 실제 active mode를 넣는다.
요청 2는 먼저 mode 1로 기립 조건을 0.3초 유지한 뒤 활성화한다. mode 1 자체는 자동으로 2로 바꾸지 않는다.
모드 상태기계, 센서값 준비, PD/통신 등은 ONNX 밖에서 처리한다. 이 묶음은 로봇에 전송하거나 실행하지 않았다.

```python
import numpy as np
import onnxruntime as ort
session = ort.InferenceSession('policy.onnx', providers=['CPUExecutionProvider'])
# observations: env.yaml 계약에 따라 조립한 실제 [N,54] float32 상태
# raw_actions = session.run(['actions'], {'observations': observations})[0]
```

## 무결성·재생·재학습

```bash
# bundle 폴더에서
sha256sum -c SHA256SUMS
python validate_onnx.py .  # numpy, onnxruntime 설치된 Python

# RL_ws_flip/scripts/rsl_rl에서; /BUNDLE은 이 폴더의 절대경로로 변경
python play_modes.py --training_profile modes --checkpoint /BUNDLE/checkpoints/modes/model_29999.pt --num_envs 4
python train_modes.py --training_profile modes --resume_path /BUNDLE/checkpoints/modes/model_29999.pt --num_envs 4096 --headless
```

검증은 파일 무결성과 수치 출력 동등성이다. 새로운 하드웨어 동작 검증이나 보행 성능 평가를 의미하지 않는다.
학습 재실행은 원래 워크스페이스/Isaac 환경을 사용한다. 저장된 학습 YAML의 자산 경로를 자동으로 상대경로로 바꾸지 않았다.
