"""GPU checks for integrated reset/control semantics and real teacher handoffs."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/rsl_rl'))
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--output', default='/tmp/multi_teacher_verification.json')
parser.add_argument('--eval_steps', type=int, default=1500)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
failed = False
try:
    import torch
    from types import SimpleNamespace
    from _support.profiles import configure_imports, configuration
    options = SimpleNamespace(training_profile='modes', rsl_rl_type='constraints', num_envs=64, device=args.device, seed=42)
    configure_imports(options)
    import gymnasium as gym
    import B2_Lab.tasks
    from rsl_rl.runners import OnPolicyRunner
    from _support.teachers import TeacherSet
    from _support.multi_teacher import diagnose_modes
    from isaaclab.utils.math import quat_from_euler_xyz

    checkpoint = Path(args.checkpoint).resolve()
    integration = torch.load(checkpoint, map_location='cpu', weights_only=False)['integration']
    cfg, agent, task, Wrapper = configuration(options)
    cfg.events = None
    cfg.modes_stand_hip_alignment = True
    cfg.stand_hold_episode_probability = .2
    cfg.return_states_path = str(checkpoint.parent/integration['manifest']['bank']['file'])
    wrapped = Wrapper(gym.make(task, cfg=cfg), agent.clip_actions)
    env = wrapped.unwrapped
    try:
        teacher = TeacherSet(checkpoint.parent, integration['manifest'], env.device)
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=env.device)
        runner.load(str(checkpoint), load_optimizer=False)
        obs, _ = wrapped.get_observations()
        assert obs.shape == (64, 52)
        original = torch.load(checkpoint, map_location=env.device, weights_only=False)['model_state_dict']
        for key, value in runner.alg.policy.state_dict().items():
            torch.testing.assert_close(value, original[key], rtol=0, atol=0)

        # Full/partial return resets restore learned states and preserve other robots.
        ids = torch.tensor([0, 5, 17], device=env.device)
        other = torch.ones(64, device=env.device, dtype=torch.bool)
        other[ids] = False
        before_q = env._robot.data.joint_pos.clone()
        before_actions = env.last_actions.clone()
        with patch.object(env, '_sample_reset_modes', side_effect=lambda n: torch.full((n,), 3, device=env.device, dtype=torch.long)):
            env._reset_idx(ids)
        assert env.mode[ids].eq(3).all()
        torch.testing.assert_close(before_q[other], env._robot.data.joint_pos[other])
        torch.testing.assert_close(before_actions[other], env.last_actions[other])
        distance = (env._robot.data.joint_pos[ids, None] - env._return_states['joint_pos'][None]).square().sum(-1)
        assert distance.min(-1).values.max() < 1e-10
        assert env.commands[ids].eq(0).all()

        all_ids = env._robot._ALL_INDICES
        active = torch.ones(64, dtype=torch.bool, device=env.device)
        ready = torch.ones_like(active)
        env._enter_mode(1, all_ids)
        env._requested_mode.fill_(1)
        env._hold_only.fill_(True)
        with patch.object(env, '_readiness', return_value=(ready, ready)), patch.object(env, '_update_pose_blend', side_effect=lambda: env.pose_blend.fill_(1)):
            for _ in range(350):
                env._advance_modes(active)
            assert env.mode.eq(1).all(), 'hold-only samples unexpectedly switched to walking'
            env.set_mode(2)
            env._advance_modes(active)
            assert env.mode.eq(2).all(), 'explicit walk request did not override hold-only curriculum'
            env.set_mode(3)
            for _ in range(70):
                env._advance_modes(active)
            assert env.mode.eq(1).all(), 'quad stability+stop did not return to rising'

        # Integrated alignment is posture-only and never constrains walking/return.
        env._enter_mode(1, all_ids)
        pose = env._robot.data.root_link_pose_w.clone()
        zero = torch.zeros(64, device=env.device)
        pose[:, 2] = env._terrain.env_origins[:, 2] + .85
        pose[:, 3:] = quat_from_euler_xyz(zero, zero - torch.pi/2, zero)
        env._robot.write_root_pose_to_sim(pose)
        q = env._robot.data.joint_pos.clone()
        q[:, env._stand_hold_rear_hip_ids] = q.new_tensor([.5, -.5])
        env._robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        for mode in (1, 2, 3):
            env._enter_mode(mode, all_ids)
            shaped = env._get_rewards()
            with patch('B2_Lab.tasks.direct.b2_modes.b2_modes_env.hip_alignment_reward_rate', return_value=zero):
                baseline = env._get_rewards()
            expected = -.64 * env.step_dt if mode == 1 else 0.
            torch.testing.assert_close(shaped['posture']-baseline['posture'], torch.full_like(zero, expected), atol=1e-6, rtol=1e-4)
            for key in ('locomotion', 'safety'):
                torch.testing.assert_close(shaped[key], baseline[key])
        report = dict(checks='reset_bank, partial_reset, hold_only, explicit_walk, quad_to_rise, hip_gating, standalone_load',
                      events_disabled=True, checkpoint=str(checkpoint))
        if args.eval_steps:
            report['teacher_baseline'] = diagnose_modes(wrapped, teacher, args.eval_steps)
            print('[TEACHER BASELINE]', json.dumps(report['teacher_baseline']), flush=True)
            report['student_smoke_policy'] = diagnose_modes(wrapped, runner.alg.policy.act_inference, args.eval_steps)
        Path(args.output).write_text(json.dumps(report, indent=2))
        print('[MULTI TEACHER VERIFICATION PASS]', args.output, flush=True)
    finally:
        wrapped.close()
except Exception:
    import traceback
    traceback.print_exc()
    failed = True
finally:
    app.close()
if failed:
    raise SystemExit(1)
