"""Create an immutable modes checkpoint/teacher backup and checked ONNX bundle."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import torch
import yaml

from .biped import latest_checkpoint
from .deployment_reference import build_observation, joint_targets
from .profiles import REPO_ROOT, log_root
from .teachers import JOINT_NAMES, read_config, sha256


def checked_copy(source, target, expected=None):
    source, target = Path(source), Path(target)
    before = sha256(source)
    if expected is not None and before != expected:
        raise ValueError(f'Source checksum differs from training manifest: {source}')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if sha256(source) != before or sha256(target) != before:
        raise RuntimeError(f'File changed while backing up: {source}; retry with a completed checkpoint')
    return before


def expand_joints(spec, names):
    if isinstance(spec, (float, int)):
        return [float(spec)] * len(names)
    values = []
    for name in names:
        matches = [float(value) for pattern, value in spec.items() if re.fullmatch(pattern, name)]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one setting for {name}, got {matches}')
        values.append(matches[0])
    return values


def deployment_config(env, agent, checkpoint, checkpoint_hash, manifest):
    names = manifest['contract']['joint_names']
    if names != JOINT_NAMES:
        raise ValueError('Unexpected joint order')
    upright = expand_joints(env['robot']['init_state']['joint_pos'], names)
    quad = [0. if '_hip_' in name else .7732 if '_thigh_' in name else -1.5 for name in names]
    if agent.get('empirical_normalization', False):
        raise ValueError('Normalized observations require a separate normalization export')
    gait_enabled = bool(env.get('gait_enabled', False))
    width = 54 if gait_enabled else 52
    if env['observation_space'] != width or env['state_space'] != width + 8:
        raise ValueError(f'Expected modes observation/state dimensions {width}/{width + 8}')
    gait = dict(enabled=False)
    if gait_enabled:
        period, threshold = env['gait_period'], env['gait_command_threshold']
        if not np.isfinite([period, threshold]).all() or period <= 0 or threshold < 0:
            raise ValueError('Invalid saved gait clock settings')
        gait = dict(enabled=True, phase_units='cycles in [0,1)', period_s=period,
                    command_threshold=threshold, active_only_in_mode=2,
                    activation='norm(effective_command[:2]) > threshold OR abs(effective_command[2]) > threshold',
                    observation_offsets=dict(sin=52, cos=53),
                    observation='[sin(2*pi*phase), cos(2*pi*phase)] * active',
                    reset_and_mode_entry_phase_choices=[0., .5],
                    update='After each policy action: phase=(phase+policy_dt/period)%1 if active else 0',
                    observation_reads_advance_phase=False,
                    training_height_m=env['gait_height'],
                    training_height_mode=env.get('gait_height_mode', 'tracking'),
                    note='Clock is external to ONNX. Height is reward shaping, not a commanded foot trajectory.')
    actuator = env['robot']['actuators']['legs']
    layout = [
        ('base_angular_velocity_body', 0, 3, .25), ('projected_gravity_body', 3, 3, 1.),
        ('joint_position_minus_upright_reference', 6, 12, 1.), ('joint_velocity', 18, 12, .05),
        ('previous_clipped_policy_action', 30, 12, 1.), ('alpha_beta_is_standing', 42, 3, 1.),
        ('effective_vx_vy_yaw_command', 45, 3, 1.), ('active_mode_one_hot_1_2_3', 48, 3, 1.),
        ('pose_blend', 51, 1, 1.),
    ]
    if gait_enabled:
        layout.append(('gated_gait_sin_cos', 52, 2, 1.))
    deployment = dict(
        schema='b2_modes_multi_critic_actor', schema_version=2,
        source=dict(checkpoint=str(checkpoint), sha256=checkpoint_hash,
                    iteration=int(checkpoint.stem.split('_')[-1]), run=checkpoint.parent.name),
        model=dict(input_name='observations', output_name='actions', input_dim=width, output_dim=12,
                   input_dtype='float32', dynamic_batch=True, output='deterministic raw action mean; NOT joint angles'),
        control=dict(policy_dt=env['sim']['dt'] * env['decimation'], physics_dt=env['sim']['dt'],
                     decimation=env['decimation'], policy_hz=1/(env['sim']['dt'] * env['decimation'])),
        observation=dict(frame_dim=width, history_length=1,
            layout=[dict(name=n, offset=o, size=s, scale=k) for n,o,s,k in layout],
            quaternion_convention='wxyz, body-to-world; projected gravity = inverse_rotate(q,[0,0,-1])',
            body_axes='asset local x/y/z; use body angular velocity, not world angular velocity',
            alpha='clamp(-gravity_body.z,0,1)', beta='clamp(-gravity_body.x,0,1)*is_standing',
            is_standing='1 for active modes 1/2, 0 for active mode 3',
            initial_previous_action=[0.] * 12, history_action='previous clipped action, before scaling/PD delay',
            clip=[-100.,100.], nonfinite=dict(nan=0., positive_infinity=10., negative_infinity=-10.),
            training_noise_at_deployment=False),
        action=dict(dimension=12, joint_order=names, scale=agent.get('action_scale', env['action_scale']),
                    clip=[-agent['clip_actions'], agent['clip_actions']], upright_reference=upright,
                    quad_reference=quad, use_default_offset=False,
                    target_formula='lerp(quad_reference,upright_reference,pose_blend)+action_scale*clip(actions)',
                    pose_blend=dict(u='clamp(-gravity_body.x,0,1)',
                        start=env['pose_blend_upright_start'], end=env['pose_blend_upright_end'],
                        formula='t=clamp((u-start)/(end-start),0,1); blend=t*t*(3-2*t); mode 2 forces blend=1'),
                    joint_target_clamp_in_training=False),
        actuator=dict(stiffness=expand_joints(actuator['stiffness'],names),
                      damping=expand_joints(actuator['damping'],names),
                      effort_limit=expand_joints(actuator['effort_limit'],names),
                      velocity_limit=expand_joints(actuator['velocity_limit'],names),
                      velocity_limit_sim=expand_joints(actuator['velocity_limit_sim'],names),
                      training_delay_physics_steps=[actuator['min_delay'],actuator['max_delay']],
                      note='Nominal values; startup DR is recorded in training_environment.events. Do not inject random delay during hardware inference.'),
        command=dict(order=['vx','vy','yaw'], limits=[env['cmd_lin_vel_x'],env['cmd_lin_vel_y'],env['cmd_yaw']],
                     active_only_in_mode=2, otherwise=[0.,0.,0.],
                     frame='forward: horizontal projection of -body z; left: world_up cross forward; yaw: world vertical axis'),
        modes=dict(names={1:'rise_and_hold',2:'biped_walk',3:'return_and_quad_hold'},
                   active_mode_not_requested_mode=True, initial_mode=3,
                   manual_mode_1_auto_walk=False, training_automatic_cycle=env['automatic_mode_cycle'],
                   request_2='Use active mode 1 until sustained stand readiness, then active mode 2',
                   stand_readiness=dict(upright=env['stand_ready_upright'], min_height_m=env['stand_ready_height'],
                       both_rear_feet_contact=True, front_feet_clear=True, base_and_calf_clear=True,
                       contact_force_threshold_N=env['contact_force_threshold'],
                       contact_history_length=env['contact_sensor']['history_length'],
                       duration_s=env['readiness_hold_s'], pose_blend_required=1.),
                   request_3='Switch active mode to 3, zero effective command; keep holding quad after return',
                   transitions_external_to_onnx=True),
        normalization=dict(enabled=False,mean_file='obs_mean.txt',std_file='obs_std.txt'),
        gait=gait,
    )
    return dict(deployment=deployment, actions={'joint_pos': deployment['action']}, training_environment=env)


def copy_training_run(source, destination, expected_hash=None):
    digest = checked_copy(source, destination / source.name, expected_hash)
    params = source.parent / 'params'
    if not params.is_dir():
        raise FileNotFoundError(f'Checkpoint is missing params: {source}')
    for path in sorted(params.rglob('*')):
        if path.is_file():
            checked_copy(path, destination / 'params' / path.relative_to(params))
    return digest


def validation_cases(config):
    d = config['deployment']
    rng = np.random.default_rng(42)
    n = 384
    mode = (np.arange(n) % 3 + 1).astype(np.int64)
    gravity = rng.normal(size=(n,3)).astype(np.float32)
    gravity /= np.linalg.norm(gravity,axis=-1,keepdims=True)
    gravity[:6] = [[0,0,-1],[-1,0,0],[0,0,-1],[-.9,0,-np.sqrt(.19)],[-1,0,0],[-1,0,0]]
    q = np.array(d['action']['upright_reference'],np.float32) + rng.normal(0,.4,(n,12)).astype(np.float32)
    qd = rng.normal(0,3,(n,12)).astype(np.float32)
    angular = rng.normal(0,1,(n,3)).astype(np.float32)
    previous = rng.normal(0,2,(n,12)).astype(np.float32)
    command = rng.uniform(-.3,.3,(n,3)).astype(np.float32)
    command[1] = 0.  # stationary mode 2
    command[4] = [0., 0., .2]  # pure yaw activates the gait too
    kwargs = {}
    if d['gait']['enabled']:
        kwargs = dict(gait_phase=rng.uniform(0., 1., n).astype(np.float32),
                      gait_command_threshold=d['gait']['command_threshold'])
    obs = build_observation(angular,gravity,q,qd,previous,mode,command,
                            d['action']['upright_reference'],d['command']['limits'],
                            d['action']['pose_blend']['start'],d['action']['pose_blend']['end'], **kwargs)
    return obs, gravity, mode


def ort_python(requested=None):
    candidates = [requested] if requested else [sys.executable, '/usr/bin/python3']
    for executable in candidates:
        result = subprocess.run([executable,'-c','import numpy, onnxruntime'], capture_output=True)
        if result.returncode == 0:
            return executable
    raise RuntimeError('ONNX Runtime is required for parity checking. Pass --ort-python /path/to/python.')


def export_actor(stage, saved, agent, config, opset, runtime_python):
    import onnx
    sys.path.insert(0, str(REPO_ROOT / 'source/rsl_rl_multi_critic'))
    from rsl_rl.modules import ActorCriticMultiCritic
    policy_cfg = dict(agent['policy'])
    policy_cfg.pop('class_name')
    width = config['deployment']['model']['input_dim']
    policy = ActorCriticMultiCritic(width, config['training_environment']['state_space'],12,**policy_cfg).cpu().eval()
    policy.load_state_dict(saved['model_state_dict'], strict=True)
    for value in policy.parameters():
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite checkpoint weights')
    actor = policy.actor.eval()
    obs, gravity, mode = validation_cases(config)
    sample = torch.from_numpy(obs)
    with torch.inference_mode():
        expected = policy.act_inference(sample)
        traced = torch.jit.freeze(torch.jit.trace(actor, sample[:1]).eval())
        actual = traced(sample)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    traced.save(str(stage / 'policy.pt'))
    torch.onnx.export(actor, sample[:1], str(stage/'policy.onnx'), export_params=True,
                      opset_version=opset, do_constant_folding=True, dynamo=False,
                      input_names=['observations'],output_names=['actions'],
                      dynamic_axes={'observations':{0:'batch_size'},'actions':{0:'batch_size'}})
    onnx.checker.check_model(onnx.load(str(stage/'policy.onnx')), full_check=True)
    (stage/'validation').mkdir()
    np.savez(stage/'validation/parity_cases.npz', observations=obs, actions=expected.numpy(),
             gravity_body=gravity,active_mode=mode)
    torch_report = dict(status='passed', samples=len(obs), input_dim=width, output_dim=12,
                        torch_version=torch.__version__, onnx_version=onnx.__version__, opset=opset,
                        torchscript_max_abs_error=float((expected-actual).abs().max()))
    (stage/'validation/torchscript.json').write_text(json.dumps(torch_report,indent=2)+'\n')
    script = stage/'validate_onnx.py'
    shutil.copy2(Path(__file__).with_name('validate_modes_onnx.py'),script)
    subprocess.run([runtime_python,str(script),str(stage)],check=True)


def resolve_output_dir(checkpoint, requested=None):
    base = Path(requested).expanduser().resolve() if requested else REPO_ROOT/'models'/f'modes_{checkpoint.parent.name}_{checkpoint.stem}_export'
    output, version = base, 1
    while True:
        archive = output.with_suffix('.tar.gz')
        artifacts = (output, archive, Path(str(archive)+'.sha256'), Path(str(archive)+'.tmp'))
        if not any(path.exists() or path.is_symlink() for path in artifacts):
            return output
        if requested:
            raise FileExistsError(f'Backup already exists: {output}. Omit --output-dir for automatic versioning, or choose a new directory.')
        version += 1
        output = base.with_name(f'{base.name}_v{version}')


def backup(args):
    # Select exactly once; live training may save later checkpoints during export.
    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else latest_checkpoint(log_root('modes')).resolve()
    output = resolve_output_dir(checkpoint, args.output_dir)
    print(f'[OUTPUT] {output}', flush=True)
    runtime_python = ort_python(args.ort_python)
    selected_at = datetime.now(timezone.utc).isoformat()
    latest_teachers = {p: latest_checkpoint(log_root(p)).resolve() for p in ('stand_hold','biped','quad_return')}
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.modes_backup_',dir=output.parent) as temporary:
        stage = Path(temporary)/'bundle'
        stage.mkdir()
        modes = stage/'checkpoints/modes'
        checkpoint_hash = copy_training_run(checkpoint,modes)
        frozen_checkpoint = modes/checkpoint.name
        saved = torch.load(frozen_checkpoint,map_location='cpu',weights_only=False)
        if saved['model_state_dict']['actor.0.weight'].shape[1] not in (52, 54):
            raise ValueError('Expected a 52/54-input integrated modes checkpoint')
        manifest = saved.get('integration',{}).get('manifest')
        if manifest is None:
            raise ValueError('The checkpoint must record its multi-teacher provenance')
        metadata = dict(schema='b2_modes_backup',version=1,selected_at_utc=selected_at,
                        checkpoint=dict(source=str(checkpoint),file=str(frozen_checkpoint.relative_to(stage)),sha256=checkpoint_hash),
                        teachers=[],scope='Latest completed checkpoints selected once; source training is not stopped')
        # These exact frozen actors and the bank are needed by resume, not just inference.
        for entry in manifest['teachers']:
            checked_copy(checkpoint.parent/entry['file'],modes/entry['file'],entry['sha256'])
        checked_copy(checkpoint.parent/manifest['bank']['file'],modes/manifest['bank']['file'],manifest['bank']['sha256'])
        for entry in manifest['teachers']:
            profile = entry['profile']
            latest = latest_teachers[profile]
            latest_dir = stage/'checkpoints'/profile
            latest_hash = copy_training_run(latest,latest_dir)
            used = Path(entry['source'])
            if latest == used.resolve():
                used_file = latest_dir/latest.name
                if latest_hash != entry['source_sha256']:
                    raise ValueError(f'Original teacher changed: {profile}')
            else:
                used_dir = stage/'checkpoints/used_teachers'/profile
                copy_training_run(used,used_dir,entry['source_sha256'])
                used_file = used_dir/used.name
            original = torch.load(used_file,map_location='cpu',weights_only=False)['model_state_dict']
            snapshot = torch.load(modes/entry['file'],map_location='cpu',weights_only=True)['actor_state_dict']
            if any(not torch.equal(original['actor.'+key],value) for key,value in snapshot.items()):
                raise ValueError(f'Frozen actor differs from full teacher checkpoint: {profile}')
            metadata['teachers'].append(dict(profile=profile,used_file=str(used_file.relative_to(stage)),
                latest_file=str((latest_dir/latest.name).relative_to(stage)),latest_source=str(latest),
                latest_sha256=latest_hash,used_sha256=entry['source_sha256'],latest_is_used=latest==used.resolve()))
        env = read_config(modes/'params/env.yaml')
        agent = read_config(modes/'params/agent.yaml')
        config = deployment_config(env,agent,checkpoint,checkpoint_hash,manifest)
        params = stage/'params'
        params.mkdir()
        for name,data in (('env',config),('agent',agent)):
            (params/f'{name}.yaml').write_text(yaml.safe_dump(data,sort_keys=False,allow_unicode=True))
            with (params/f'{name}.pkl').open('wb') as stream:
                pickle.dump(data,stream,protocol=pickle.HIGHEST_PROTOCOL)
        width = config['deployment']['model']['input_dim']
        np.savetxt(stage/'obs_mean.txt',np.zeros(width),fmt='%.18e')
        np.savetxt(stage/'obs_std.txt',np.ones(width),fmt='%.18e')
        shutil.copy2(Path(__file__).with_name('deployment_reference.py'),stage/'deployment_reference.py')
        export_actor(stage,saved,agent,config,args.opset,runtime_python)
        # Preserve current source and saved original run metadata separately.
        source_roots = [REPO_ROOT/'scripts/rsl_rl', REPO_ROOT/'source/B2_Lab/B2_Lab/tasks/direct/b2_modes',
                        REPO_ROOT/'source/B2_Lab/B2_Lab/tasks/direct/b2_biped_walk',
                        REPO_ROOT/'source/B2_Lab/B2_Lab/tasks/direct/b2_standup',
                        REPO_ROOT/'source/rsl_rl_multi_critic/rsl_rl']
        for root in source_roots:
            paths = list(root.glob('*.py')) + list((root/'_support').glob('*.py')) if root.name=='rsl_rl' and root.parent.name=='scripts' else root.rglob('*.py')
            for path in paths:
                checked_copy(path,stage/'source_snapshot'/path.relative_to(REPO_ROOT))
        for path in (REPO_ROOT/'scripts/rsl_rl/README.md',REPO_ROOT/'source/B2_Lab/B2_Lab/robots/B2_robot.py'):
            checked_copy(path,stage/'source_snapshot'/path.relative_to(REPO_ROOT))
        asset = Path(env['robot']['spawn']['usd_path'])
        metadata['robot_asset'] = dict(original_path=str(asset),file='assets/'+asset.name,
                                      sha256=checked_copy(asset,stage/'assets'/asset.name))
        metadata['source_snapshot_note'] = 'Source as of export, including later Cassie code; not claimed to be the historical training checkout. Original run params are under checkpoints/.'
        git = subprocess.run(['git','rev-parse','HEAD'],cwd=REPO_ROOT,capture_output=True,text=True,check=True)
        metadata['repository_head'] = git.stdout.strip()
        if (checkpoint.parent/'git').is_dir():
            shutil.copytree(checkpoint.parent/'git',stage/'original_run_git')
        write_readme(stage,checkpoint,metadata,config)
        metadata['files'] = {str(p.relative_to(stage)):dict(bytes=p.stat().st_size,sha256=sha256(p))
                             for p in sorted(stage.rglob('*')) if p.is_file()}
        (stage/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
        hashes = ''.join(f'{sha256(p)}  {p.relative_to(stage)}\n' for p in sorted(stage.rglob('*')) if p.is_file())
        (stage/'SHA256SUMS').write_text(hashes)
        stage.rename(output)
    archive = output.with_suffix('.tar.gz')
    temporary_archive = Path(str(archive)+'.tmp')
    with tarfile.open(temporary_archive,'w:gz') as tar:
        tar.add(output,arcname=output.name)
    temporary_archive.replace(archive)
    archive_hash = sha256(archive)
    Path(str(archive)+'.sha256').write_text(f'{archive_hash}  {archive.name}\n')
    print(f'[EXPORT COMPLETE] {output}\n[ARCHIVE] {archive}\n[CHECKPOINT] {checkpoint}',flush=True)
    return output


def write_readme(stage, checkpoint, metadata, config):
    d = config['deployment']
    width = d['model']['input_dim']
    phase_note = (f"위상 입력 포함: 관측 52/53번에 sin/cos를 붙인다. 주기 {d['gait']['period_s']}초, "
                  f"명령 임계값 {d['gait']['command_threshold']}. mode 2에서 이동/회전 명령이 있을 때만 활성화한다.\n"
                  "초기화·모드 진입 시 phase는 0 또는 0.5; actor 추론 뒤 한 번씩 advance_gait_phase로 갱신한다.\n"
                  "정지 시 두 특징은 모두 0이며, clock 갱신 시 phase도 0으로 돌아간다.\n"
                  "build_observation에 gait_phase와 저장된 gait_command_threshold를 전달해야 54개 특징을 만든다."
                  if d['gait']['enabled'] else "위상 입력 없는 기존 52차원 정책이다. gait_phase를 전달하지 않는다.")
    rows = '\n'.join(f"- {x['profile']}: `{x['latest_file']}` (학습에 사용한 teacher와 동일: {x['latest_is_used']})" for x in metadata['teachers'])
    text = f'''# B2 modes 모델 백업 및 배포 파일

백업 시점: {metadata['selected_at_utc']} (UTC). 저장 완료된 최신 체크포인트를 이 시점에 고정했다.
통합 모델: `{checkpoint.name}`, 원본 런 `{checkpoint.parent.name}`.
이 모델은 **{width}입력 / 12출력 / {d['control']['policy_hz']:g}Hz** 모델이다.

## 파일

- `policy.onnx`: 동적 batch, float32 `observations[N,{width}]` → `actions[N,12]`.
- `policy.pt`: 같은 actor의 TorchScript. 학습 체크포인트가 아니다.
- `checkpoints/modes/{checkpoint.name}`: optimizer·critic·증류 진행 상태를 포함한 원본 전체 PT.
- `checkpoints/modes/params/`: 원본 학습 YAML, teacher 기록. `teachers/`: 동결 actor와 복귀 상태 bank.
- `params/env.yaml`: 배포 관측 순서·스케일·기준각·PD·모드 조건과 원본 환경 설정.
- `params/agent.yaml`, `params/env.pkl`, `params/agent.pkl`: 일반 dict 설정. pkl은 Isaac 클래스 인스턴스가 아니다.
- `obs_mean.txt`, `obs_std.txt`: {width}개 0/1. 관측 통계 정규화 없음; 각 feature 스케일은 env.yaml 참고.
- `deployment_reference.py`: NumPy 관측 조립·action→관절 목표각 변환 참고 함수.
- `source_snapshot/`, `original_run_git/`, `assets/`: export 시점 코드, 가능한 원본 run git 기록, USD 자산.
- `validation/`: 384개 관측의 PyTorch 출력과 TorchScript/ONNX Runtime 비교 결과.
- `manifest.json`, `SHA256SUMS`: 원본 경로·teacher 관계·무결성 기록.

Teacher 전체 체크포인트와 각각의 원본 params:
{rows}

## 배포 연결

기존 RL_ws_50hz의 history 490차원 입력 계약과 다르다. 입력은 **현재 상태 {width}개**이고 별도 history encoder가 없다.
{phase_note}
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
# observations: env.yaml 계약에 따라 조립한 실제 [N,{width}] float32 상태
# raw_actions = session.run(['actions'], {{'observations': observations}})[0]
```

## 무결성·재생·재학습

```bash
# bundle 폴더에서
sha256sum -c SHA256SUMS
python validate_onnx.py .  # numpy, onnxruntime 설치된 Python

# RL_ws_flip/scripts/rsl_rl에서; /BUNDLE은 이 폴더의 절대경로로 변경
python play_modes.py --training_profile modes --checkpoint /BUNDLE/checkpoints/modes/{checkpoint.name} --num_envs 4
python train_modes.py --training_profile modes --resume_path /BUNDLE/checkpoints/modes/{checkpoint.name} --num_envs 4096 --headless
```

검증은 파일 무결성과 수치 출력 동등성이다. 새로운 하드웨어 동작 검증이나 보행 성능 평가를 의미하지 않는다.
학습 재실행은 원래 워크스페이스/Isaac 환경을 사용한다. 저장된 학습 YAML의 자산 경로를 자동으로 상대경로로 바꾸지 않았다.
'''
    (stage/'README.md').write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training_profile', choices=['modes'], required=True)
    parser.add_argument('--checkpoint', help='Default: latest completed modes checkpoint')
    parser.add_argument('--output-dir', help='Default: RL_ws_flip/models/<run>_<model>_export')
    parser.add_argument('--opset', type=int, default=11)
    parser.add_argument('--ort-python', help='Python with NumPy and ONNX Runtime; auto-detected when omitted')
    backup(parser.parse_args())
