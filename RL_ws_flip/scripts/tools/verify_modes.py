"""Mode gating, transitions, reset, biped actor transfer, and PPO integration."""

import argparse
from pathlib import Path
import sys
import tempfile
import traceback
from unittest.mock import patch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "source/rsl_rl_multi_critic"))
sys.path.insert(0, str(root / "source/B2_Lab"))
sys.path.insert(0, str(root / "scripts/rsl_rl"))
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.modules import ActorCriticMultiCritic
import B2_Lab.tasks  # noqa: F401
from B2_Lab.tasks.direct.b2_modes.b2_modes_env_cfg import B2ModesEnvCfg
from B2_Lab.tasks.direct.b2_modes.agents.rsl_rl_ppo_cfg import B2ModesPPORunnerCfg
from B2_Lab.tasks.direct.b2_standup.agents.vecenv_wrapper import RslRlMultiCriticVecEnvWrapper
from _support.modes import initialize_biped_actor


def main():
    from isaaclab.utils.math import quat_from_euler_xyz
    from _support.modes import configure_profile, log_root

    cfg, agent = B2ModesEnvCfg(), B2ModesPPORunnerCfg()
    configure_profile(cfg, agent, "stand_hold")
    cfg.scene.num_envs = 64
    cfg.sim.device = args.device
    cfg.events = None
    wrapped = RslRlMultiCriticVecEnvWrapper(gym.make("B2-Modes-MultiCritic", cfg=cfg), 100.)
    env = wrapped.unwrapped
    zeros = torch.zeros(64, 12, device=env.device)
    active = torch.ones(64, dtype=torch.bool, device=env.device)
    all_ids = env._robot._ALL_INDICES

    def pose(u, height):
        root_pose = env._robot.data.root_link_pose_w.clone()
        root_pose[:, 2] = height + env._terrain.env_origins[:, 2]
        zero = torch.zeros(64, device=env.device)
        root_pose[:, 3:7] = quat_from_euler_xyz(zero, zero - torch.asin(zero + u), zero)
        env._robot.write_root_pose_to_sim(root_pose)
        env._robot.write_root_velocity_to_sim(torch.zeros(64, 6, device=env.device))

    rear_contact = torch.zeros_like(env._contacts())
    rear_contact[:, env._rear_foot_contact_ids] = True
    four_contact = rear_contact.clone()
    four_contact[:, env._front_foot_contact_ids] = True

    def succeed():
        pose(1., .85)
        with patch.object(env, "_contacts", return_value=rear_contact):
            for _ in range(env._ready_steps_required):
                env._advance_modes(active)

    try:
        assert log_root("stand_hold").name == "b2_stand_hold_multi_critic"
        assert cfg.episode_length_s == 30 and agent.experiment_name == log_root("stand_hold").name
        assert env.mode.eq(1).all() and env.commands.eq(0).all()
        torch.testing.assert_close(env._robot.data.joint_pos, env._quad_pose)
        obs = env._get_observations()
        assert obs["policy"].shape == (64, 52) and obs["critic"].shape == (64, 60)
        torch.testing.assert_close(env._compute_critic_weights(), env.commands.new_tensor([1., 0., .3]).expand(64, -1))
        env.set_commands([.3, .2, .3])
        assert env.commands.eq(0).all()
        try:
            env.set_mode(2)
            raise AssertionError("stand_hold accepted walking mode")
        except ValueError:
            pass
        for _ in range(5):
            env.step(zeros)
        assert env._contacts()[:, env._feet_contact_ids].all()

        # Alignment affects only stand_hold's posture head, not safety/walking.
        joint_pos = env._robot.data.joint_pos.clone()
        joint_pos[:, env._stand_hold_rear_hip_ids] = joint_pos.new_tensor([.5, -.5])
        env._robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
        pose(1., .85)
        aligned = env._get_rewards()
        with patch('B2_Lab.tasks.direct.b2_modes.b2_modes_env.hip_alignment_reward_rate',
                   return_value=torch.zeros(64, device=env.device)):
            baseline = env._get_rewards()
        torch.testing.assert_close(aligned['posture'] - baseline['posture'],
                                   torch.full((64,), -.64 * env.step_dt, device=env.device))
        for key in ('safety', 'locomotion'):
            torch.testing.assert_close(aligned[key], baseline[key])
        cfg.training_profile = 'modes'
        integrated = env._get_rewards()
        with patch('B2_Lab.tasks.direct.b2_modes.b2_modes_env.hip_alignment_reward_rate',
                   side_effect=AssertionError('alignment must not run in modes')):
            unchanged = env._get_rewards()
        for key in integrated:
            torch.testing.assert_close(integrated[key], unchanged[key])
        cfg.training_profile = 'stand_hold'
        env.reset()
        assert env._metric_sums['stand_hip_alignment_reward_rate'].eq(0).all()
        print('[HIP ALIGNMENT PASS] posture only, stand_hold only, reset metrics', flush=True)

        # Real orientations set the smoothstep reference, never elapsed time.
        for u, expected in ((0., 0.), (.2, 0.), (.55, .5), (.9, 1.), (1., 1.)):
            pose(u, .85 if u > .8 else .58)
            env._pre_physics_step(zeros)
            torch.testing.assert_close(env.pose_blend, torch.full_like(env.pose_blend, expected), atol=1e-5, rtol=1e-5)
            target = torch.lerp(env._quad_pose, env._robot.data.default_joint_pos, expected)
            torch.testing.assert_close(env._processed_actions, target, atol=1e-5, rtol=1e-5)
        env.reset()
        for _ in range(200):
            env._advance_modes(active)
        env._pre_physics_step(zeros)
        assert env.pose_blend.eq(0).all()
        torch.testing.assert_close(env._processed_actions, env._quad_pose)

        # Success is counted once. Mode 1 persists and 5 s hold is measured separately.
        env.reset()
        attempts = env._stand_stats["attempts"].clone()
        env.set_mode(1)
        assert env._stand_stats["attempts"] == attempts
        success_before = env._stand_stats["successes"].clone()
        holds_before = env._stand_stats["hold_passed"].clone()
        succeed()
        assert env._stand_achieved.all()
        assert env._stand_stats["successes"] - success_before == 64
        single_rear_contact = rear_contact.clone()
        single_rear_contact[:, env._rear_foot_contact_ids[0]] = False
        with patch.object(env, "_contacts", return_value=single_rear_contact):
            assert not env._readiness()[0].any()  # one foot cannot establish entry
            assert env._readiness(holding=True)[0].all()
            for _ in range(env._hold_steps_required):
                env._advance_modes(active)
            assert env.mode.eq(1).all() and env.commands.eq(0).all()
            assert env._stand_stats["hold_passed"] - holds_before == 64
            assert env._get_rewards()["locomotion"].eq(0).all()
            env._mode_elapsed.fill_(12.)
            assert not env._get_dones()[0].any()  # success bypasses transition timeout
        env.reset()
        succeed()
        evaluated = env._stand_stats["hold_evaluated"].clone()
        with patch.object(env, "_contacts", return_value=torch.zeros_like(rear_contact)):
            env._advance_modes(active)
        assert env._stand_stats["hold_evaluated"] - evaluated == 64
        assert not env._hold_pending.any()  # zero rear support still fails holding
        env.reset()
        env._mode_elapsed.fill_(10.)
        assert env._get_dones()[0].all()  # no success: still times out
        env.reset()
        succeed()
        evaluated = env._stand_stats["hold_evaluated"].clone()
        with patch.object(env, "_contacts", return_value=four_contact):
            env._advance_modes(active)
        assert env._stand_stats["hold_evaluated"] - evaluated == 64
        assert not env._hold_pending.any()
        env.reset()
        succeed()
        env.reset_terminated.zero_()
        censored = env._stand_stats["hold_censored"].clone()
        env._reset_idx(all_ids[:3])
        assert env._stand_stats["hold_censored"] - censored == 3
        assert env.mode[:3].eq(1).all() and env._ready_steps[:3].eq(0).all()
        torch.testing.assert_close(env._robot.data.joint_pos[:3], env._quad_pose[:3])
        print("[PROFILE PASS] quad reset, zero command, posture blending, sustained mode 1, hold metrics", flush=True)

        # Sample starts independently from episode durations: 60/20/20.
        cfg.training_profile = "modes"
        cfg.automatic_mode_cycle = True
        cfg.command_resampling = True
        sample = env._sample_reset_modes(100000)
        fractions = torch.bincount(sample - 1, minlength=3).float() / len(sample)
        torch.testing.assert_close(fractions, fractions.new_tensor([.6, .2, .2]), atol=.01, rtol=0)
        starts = torch.arange(64, device=env.device) % 3 + 1
        with patch.object(env, "_sample_reset_modes", return_value=starts):
            env.reset()
        assert torch.equal(env.mode, starts)
        torch.testing.assert_close(env._robot.data.joint_pos[starts == 1], env._quad_pose[starts == 1])
        torch.testing.assert_close(env._robot.data.joint_pos[starts != 1], env._robot.data.default_joint_pos[starts != 1])
        assert env.pose_blend[starts == 1].eq(0).all() and env.pose_blend[starts != 1].eq(1).all()

        # 3 requires 0.3 s continuous readiness, then 1 s wall time, and stable readiness again.
        env.set_mode(3)
        pose(0., .58)
        with patch.object(env, "_contacts", return_value=four_contact):
            for _ in range(env._ready_steps_required - 1):
                env._advance_modes(active)
        assert not env._quad_achieved.any()
        with patch.object(env, "_contacts", return_value=rear_contact):
            env._advance_modes(active)
        assert env._quad_ready_steps.eq(0).all()
        with patch.object(env, "_contacts", return_value=four_contact):
            for _ in range(env._ready_steps_required):
                env._advance_modes(active)
        assert env._quad_achieved.all() and env.mode.eq(3).all()
        torch.testing.assert_close(env._mode_time_left, torch.ones_like(env._mode_time_left))
        with patch.object(env, "_contacts", return_value=rear_contact):
            for _ in range(50):
                env._advance_modes(active)
        assert env.mode.eq(3).all()  # no valid support at the end: do not rise yet
        with patch.object(env, "_contacts", return_value=four_contact):
            for _ in range(env._ready_steps_required):
                env._advance_modes(active)
        assert env.mode.eq(1).all()
        succeed()
        assert env.mode.eq(1).all()  # stationary hold before the walk request
        with patch.object(env, "_contacts", return_value=rear_contact):
            env._mode_time_left.zero_()
            env._advance_modes(active)
            assert env.mode.eq(2).all()
            env._mode_time_left.zero_()
            env._advance_modes(active)
            assert env.mode.eq(3).all()
        assert env.commands.eq(0).all()
        assert env._get_rewards()["locomotion"].eq(0).all()

        # The action sees old mode 1 weights, the next observation sees mode 2.
        cfg.automatic_mode_cycle = False
        env.set_mode(2)
        pose(1., .85)
        env._ready_steps[:] = env._ready_steps_required - 1
        with patch.object(env, "_contacts", return_value=rear_contact):
            obs, _, _, _, info = env.step(zeros)
        assert env.mode.eq(2).all() and info["critic_weights"][:, 1].eq(0).all()
        assert obs["policy"][:, -3].eq(1).all()
        assert info["log"]["Samples/step_fraction_mode_1"] == 1
        print("[CYCLE PASS] 60/20/20 starts, return dwell, 3->1->hold->2->3, old/new mode timing", flush=True)

        # Keep the actor-transfer compatibility check despite the new reference semantics.
        log = Path(tempfile.mkdtemp(prefix="b2_modes_verify_"))
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=str(log), device=env.device)
        policy_cfg = dict(agent.policy)
        policy_cfg.pop("class_name")
        old = ActorCriticMultiCritic(48, 56, 12, **policy_cfg).to(env.device)
        source = log / "biped_initialization.pt"
        torch.save({"model_state_dict": old.state_dict()}, source)
        initialize_biped_actor(runner.alg.policy, str(source))
        with torch.inference_mode():
            inputs = torch.randn(64, 52, device=env.device)
            torch.testing.assert_close(runner.alg.policy.act_inference(inputs), old.act_inference(inputs[:, :48]))
        cfg.automatic_mode_cycle = True
        env.reset()
        update = runner.alg.update

        def checked_update():
            values = update()
            assert all(torch.isfinite(torch.tensor(v)) for v in values.values())
            assert all(torch.isfinite(p).all() for p in runner.alg.policy.parameters())
            return values

        runner.alg.update = checked_update
        runner.learn(5, init_at_random_ep_len=True)
        runner.writer.close()
        model = log / "model_4.pt"
        runner.load(str(model), load_optimizer=False)
        with torch.inference_mode():
            assert torch.isfinite(wrapped.step(runner.get_inference_policy()(wrapped.get_observations()[0]))[1]).all()
        print(f"[VERIFY PASS] profile, blend, reset mixture, transitions, metrics, actor transfer, 5 PPO updates: {model}", flush=True)
    finally:
        wrapped.close()


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    raise
finally:
    sys.stdout.flush()
    app.close()
