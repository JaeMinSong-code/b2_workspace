"""Isaac Lab integration checks: python scripts/tools/verify_biped.py --headless."""

import argparse
from pathlib import Path
import sys
import tempfile
import traceback
from unittest.mock import patch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--iterations", type=int, default=5)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch
import gymnasium as gym
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/rsl_rl_multi_critic"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/B2_Lab"))
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.math import quat_from_euler_xyz
from B2_Lab.tasks.direct.b2_biped_walk.b2_biped_walk_env_cfg import B2BipedWalkEnvCfg
from B2_Lab.tasks.direct.b2_biped_walk.agents.rsl_rl_ppo_cfg import B2BipedWalkPPORunnerCfg
from B2_Lab.tasks.direct.b2_standup.agents.vecenv_wrapper import RslRlMultiCriticVecEnvWrapper
from B2_Lab.tasks.direct.b2_standup.b2_standup_env_cfg import B2StandupEnvCfg


def check_reset(env, ids=slice(None)):
    data = env._robot.data
    torch.testing.assert_close(data.projected_gravity_b[ids], data.joint_pos.new_tensor([-1., 0., 0.]).expand_as(data.projected_gravity_b[ids]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(data.joint_pos[ids], data.default_joint_pos[ids])
    torch.testing.assert_close(data.joint_vel[ids], torch.zeros_like(data.joint_vel[ids]))
    torch.testing.assert_close(data.root_pos_w[ids, 2] - env._terrain.env_origins[ids, 2], data.joint_pos.new_full((data.joint_pos[ids].shape[0],), .85))
    assert env.is_standing[ids].eq(1).all()
    assert (data.joint_pos[ids] >= env._joint_pos_limits[:, 0]).all()
    assert (data.joint_pos[ids] <= env._joint_pos_limits[:, 1]).all()


def main():
    cfg = B2BipedWalkEnvCfg()
    # Preserve regression coverage for phase-free checkpoints and rewards.
    cfg.gait_enabled = False
    cfg.observation_space, cfg.state_space = 48, 56
    cfg.scene.num_envs = 64
    cfg.seed = 42
    # Geometry checks use nominal parameters; normal training keeps startup DR.
    cfg.events = None
    agent = B2BipedWalkPPORunnerCfg()
    assert B2StandupEnvCfg().robot.init_state.pos[2] == .58
    assert B2StandupEnvCfg().rear_stand_thigh == .5
    wrapped = RslRlMultiCriticVecEnvWrapper(gym.make("B2-Biped-Walk-MultiCritic", cfg=cfg), 100.)
    env = wrapped.unwrapped
    try:
        check_reset(env)
        obs = env._get_observations()
        assert obs["policy"].shape == (64, 48) and obs["critic"].shape == (64, 56)
        expected = torch.tensor([20.] * 8 + [12.] * 4, device=env.device)
        torch.testing.assert_close(env._robot.root_physx_view.get_dof_max_velocities().to(env.device), expected.expand(64, -1))
        env._pre_physics_step(torch.zeros(64, 12, device=env.device))
        torch.testing.assert_close(env._processed_actions, env._robot.data.default_joint_pos)
        foot_z = env._robot.data.body_link_pos_w[:, env._rear_foot_body_ids, 2]
        torch.testing.assert_close(foot_z, torch.full_like(foot_z, .032), atol=.003, rtol=0)
        calf_ids, _ = env._robot.find_bodies("[FR][LR]_calf")
        assert env._robot.data.body_link_pos_w[:, calf_ids, 2].min() > .2
        print(f"[GEOMETRY] rear foot center z={foot_z.min().item():.5f}..{foot_z.max().item():.5f}, calf origins >0.2m", flush=True)
        # Actual contacts after a short settling period with a zero residual.
        rear_contacts_seen = torch.zeros(64, 2, dtype=torch.bool, device=env.device)
        for _ in range(5):
            env.step(torch.zeros(64, 12, device=env.device))
            rear_contacts_seen |= env._contacts()[:, env._rear_foot_contact_ids]
        contacts = env._contacts()
        print(f"[SETTLE] rear contact seen per foot={rear_contacts_seen.sum(0).tolist()}, "
              f"final contacts={contacts[:, env._rear_foot_contact_ids].sum(0).tolist()}, "
              f"foot z range={env._robot.data.body_link_pos_w[:, env._rear_foot_body_ids, 2].amin().item():.5f}.."
              f"{env._robot.data.body_link_pos_w[:, env._rear_foot_body_ids, 2].amax().item():.5f}", flush=True)
        assert rear_contacts_seen.all()
        assert not contacts[:, env._base_contact_ids].any()
        assert not contacts[:, env._front_foot_contact_ids].any()
        print("[CONTACTS] each rear foot made contact; no calf/base/front-foot contacts", flush=True)

        env.reset()
        ids = torch.tensor([0, 1], device=env.device)
        # At pitch -90, yaw 0, chest forward is world +x; at yaw 90 it is +y.
        pose = env._robot.data.root_link_pose_w[ids].clone()
        z = torch.zeros(2, device=env.device)
        pose[:, 3:7] = quat_from_euler_xyz(z, z - torch.pi / 2, z.new_tensor([0., torch.pi / 2]))
        env._robot.write_root_pose_to_sim(pose, ids)
        velocity = torch.zeros(2, 6, device=env.device)
        velocity[:, 2] = 2.0
        env._robot.write_root_velocity_to_sim(velocity, ids)
        torch.testing.assert_close(env._ground_velocity()[ids], torch.zeros(2, 3, device=env.device))
        velocity[:, :2] = velocity.new_tensor([[.2, -.1], [.1, .2]])
        velocity[:, 5] = .3
        env._robot.write_root_velocity_to_sim(velocity, ids)
        torch.testing.assert_close(env._ground_velocity()[ids], velocity.new_tensor([[.2, -.1, .3]]).expand(2, -1), atol=1e-5, rtol=1e-5)

        # Ten consecutive bad samples are necessary; a good sample clears the timer.
        env.reset()
        pose = env._robot.data.root_link_pose_w[ids].clone()
        original_pose = pose.clone()
        pose[0, 3:7] = pose.new_tensor([1., 0., 0., 0.])
        pose[1, 2] = .4
        env._robot.write_root_pose_to_sim(pose, ids)
        for _ in range(9):
            assert not env._get_dones()[0][ids].any()
        assert env._get_dones()[0][ids].all()
        env._robot.write_root_pose_to_sim(original_pose, ids)
        assert not env._get_dones()[0][ids].any()
        assert env._fall_steps[ids].eq(0).all()

        # Contact alone must only affect the reward, not termination.
        env.reset()
        empty = torch.zeros_like(env._contacts())
        with patch.object(env, "_contacts", return_value=empty):
            baseline = env._get_rewards()["safety"].clone()
        forbidden = empty.clone()
        forbidden[:, env._calf_contact_ids] = True
        forbidden[:, env._front_foot_contact_ids] = True
        with patch.object(env, "_contacts", return_value=forbidden):
            assert not env._get_dones()[0].any()
            penalty = env._get_rewards()["safety"] - baseline
        torch.testing.assert_close(penalty, torch.full_like(penalty, -6 * 5 * env.step_dt), atol=1e-5, rtol=1e-5)
        env.reset_terminated[0] = True
        with patch.object(env, "_contacts", return_value=empty):
            torch.testing.assert_close(env._get_rewards()["safety"][0] - baseline[0], baseline.new_tensor(-5.))
        env.reset_terminated.zero_()

        # Lift shaping: either rear foot, saturation, no standing/jumping/holding reward.
        tensor = lambda value: torch.tensor(value, device=env.device)
        clearance = tensor([[.03, 0.], [0., .06], [.12, 0.], [.06, 0.],
                            [.06, .06], [.06, 0.], [.06, 0.], [0., 0.]])
        rear_contact = tensor([[False, True], [True, False], [False, True], [False, True],
                               [False, False], [True, True], [False, True], [False, True]])
        air_time = tensor([[.1, 0.], [0., .1], [.1, 0.], [.6, 0.],
                           [.1, .1], [0., 0.], [.1, 0.], [.1, 0.]])
        eligible = tensor([True, True, True, True, True, True, False, True])
        torch.testing.assert_close(env._foot_lift_score(clearance, rear_contact, air_time, eligible),
                                   tensor([.5, 1., 1., 0., 0., 0., 0., 0.]))
        env.reset()
        supported = torch.zeros_like(env._contacts())
        supported[:, env._rear_foot_contact_ids[0]] = True
        with patch.object(env, "_contacts", return_value=supported):
            for command, expected in (([0., 0., 0.], False), ([.2, 0., 0.], True), ([0., 0., .2], True)):
                env.set_commands(command)
                with patch.object(env, "_foot_lift_score", wraps=env._foot_lift_score) as score:
                    env._get_rewards()
                    assert score.call_args.args[-1].eq(expected).all()
            # New reward belongs only to locomotion, never to the safety sum.
            with patch.object(env, "_foot_lift_score", return_value=torch.zeros(64, device=env.device)):
                before_lift = env._get_rewards()
            with patch.object(env, "_foot_lift_score", return_value=torch.ones(64, device=env.device)):
                after_lift = env._get_rewards()
            torch.testing.assert_close(after_lift["locomotion"] - before_lift["locomotion"],
                                       torch.full((64,), cfg.rear_foot_lift_scale * env.step_dt, device=env.device))
            torch.testing.assert_close(after_lift["safety"], before_lift["safety"])
        print("[LIFT PASS] left/right clearance, saturation, jump/hold/stop gates, rotation command, critic routing", flush=True)

        # Force a subset timeout and a real posture-failure step; both reset upright.
        env.reset()
        env.episode_length_buf[0] = env.max_episode_length - 2
        pose = env._robot.data.root_link_pose_w[1:2].clone()
        pose[:, 3:7] = pose.new_tensor([1., 0., 0., 0.])
        env._robot.write_root_pose_to_sim(pose, ids[1:])
        env._fall_steps[1] = env._fail_steps_required - 1
        obs, rew, failed, timeout, info = env.step(torch.zeros(64, 12, device=env.device))
        assert timeout[0] and failed[1]
        check_reset(env, ids)
        torch.testing.assert_close(info["critic_weights"], rew.new_tensor([1., 1., .3]).expand(64, -1))
        assert rew.shape == (64, 3)
        assert obs["policy"][ids, 44].eq(1).all()

        # Command replacement happens after the transition reward, before next obs.
        env.reset()
        env._command_time_left[:] = 0
        env.set_commands([10., -10., 10.])
        torch.testing.assert_close(env.commands, env.commands.new_tensor([.3, -.2, .3]).expand(64, -1))
        before = env.commands.clone()
        original = env._get_rewards

        def check_reward_command():
            torch.testing.assert_close(env.commands, before)
            return original()

        with patch.object(env, "_get_rewards", check_reward_command):
            obs, *_ = env.step(torch.zeros(64, 12, device=env.device))
        assert ((env._command_time_left >= 3.) & (env._command_time_left <= 5.)).all()
        torch.testing.assert_close(obs["policy"][:, -3:], env.commands)
        assert not torch.equal(before, env.commands)

        env.reset()
        log = tempfile.mkdtemp(prefix="b2_biped_verify_")
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=log, device=env.device)
        update = runner.alg.update

        def checked_update():
            result = update()
            assert all(torch.isfinite(torch.tensor(v)) for v in result.values())
            assert all(torch.isfinite(p).all() for p in runner.alg.policy.parameters())
            return result

        runner.alg.update = checked_update
        runner.learn(args.iterations, init_at_random_ep_len=True)
        runner.writer.close()
        model = Path(log) / f"model_{args.iterations - 1}.pt"
        runner.load(str(model), load_optimizer=False)
        with torch.inference_mode():
            actions = runner.get_inference_policy()(wrapped.get_observations()[0])
            assert actions.shape == (64, 12) and torch.isfinite(actions).all()
            assert torch.isfinite(wrapped.step(actions)[1]).all()
            # Keep resets in the same inference context as simulation stepping:
            # Isaac Lab lazily caches physics tensors inside that context.
            env.reset()
            check_reset(env)
        print(f"[VERIFY PASS] biped geometry, contacts, commands, failure/reset, {args.iterations} PPO updates and reload: {model}", flush=True)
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
