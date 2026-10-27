"""64-env GPU clock/reset/reward/PPO checks; no trained-gait quality claim."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--iterations', type=int, default=5)
parser.add_argument('--modes', action='store_true')
parser.add_argument('--state_bank', help='Also verify learned standing resets and delay isolation.')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'source/rsl_rl_multi_critic'))
sys.path.insert(0, str(ROOT / 'source/B2_Lab'))
import torch
import gymnasium as gym
from isaaclab.utils.io import dump_yaml
from rsl_rl.runners import OnPolicyRunner
from B2_Lab.tasks.direct.b2_biped_walk.b2_biped_walk_env_cfg import B2BipedWalkEnvCfg
from B2_Lab.tasks.direct.b2_biped_walk.agents.rsl_rl_ppo_cfg import B2BipedWalkPPORunnerCfg
from B2_Lab.tasks.direct.b2_modes.b2_modes_env_cfg import B2ModesEnvCfg
from B2_Lab.tasks.direct.b2_modes.agents.rsl_rl_ppo_cfg import B2ModesPPORunnerCfg
from B2_Lab.tasks.direct.b2_standup.agents.vecenv_wrapper import RslRlMultiCriticVecEnvWrapper


def main():
    cfg = B2ModesEnvCfg() if args.modes else B2BipedWalkEnvCfg()
    agent = B2ModesPPORunnerCfg() if args.modes else B2BipedWalkPPORunnerCfg()
    cfg.scene.num_envs = 64
    cfg.sim.device = args.device
    cfg.seed = 42
    if args.state_bank:
        assert not args.modes
        cfg.standing_states_path = args.state_bank
    cfg.command_resampling = False
    cfg.gait_enabled = True
    cfg.observation_space = 54 if args.modes else 50
    cfg.state_space = cfg.observation_space + 8
    if args.modes:
        cfg.reset_mode_probabilities = (0., 1., 0.)
        cfg.automatic_mode_cycle = False
    task = 'B2-Modes-MultiCritic' if args.modes else 'B2-Biped-Walk-MultiCritic'
    wrapped = RslRlMultiCriticVecEnvWrapper(gym.make(task, cfg=cfg), agent.clip_actions)
    env = wrapped.unwrapped
    runner = None
    try:
        env.reset()
        def check_bank_reset(ids):
            selected = env._biped_bank_indices[ids]
            bank = env._biped_standing_states
            root = bank['root_state'][selected].clone()
            root[:, :3] += env._terrain.env_origins[ids]
            torch.testing.assert_close(env._robot.data.root_state_w[ids], root, atol=1e-5, rtol=1e-5)
            for attr, field in (('joint_pos', 'joint_pos'), ('joint_vel', 'joint_vel'),
                                ('joint_pos_target', 'joint_target')):
                torch.testing.assert_close(getattr(env._robot.data, attr)[ids], bank[field][selected])
            torch.testing.assert_close(env.last_actions[ids], bank['actions'][selected])
            for actuator in env._robot.actuators.values():
                ring = actuator.positions_delay_buffer._circular_buffer
                target = bank['joint_target'][selected][:, actuator.joint_indices]
                torch.testing.assert_close(ring._buffer[:, ids], target[None].expand(ring.max_length, -1, -1))
        if args.state_bank:
            check_bank_reset(env._robot._ALL_INDICES)
        env.set_commands([0., 0., .2])
        obs = env._get_observations()
        assert obs['policy'].shape == (64, cfg.observation_space)
        assert obs['critic'].shape == (64, cfg.state_space)
        phase = env._gait_phase.clone()
        torch.testing.assert_close(obs['policy'][:, -2:], torch.stack(((2 * torch.pi * phase).sin(), (2 * torch.pi * phase).cos()), -1))
        env._get_observations()
        torch.testing.assert_close(env._gait_phase, phase)
        actions = torch.zeros(64, 12, device=env.device)
        _, rewards, _, _, _ = env.step(actions)
        torch.testing.assert_close(env._gait_phase, (phase + env.step_dt / cfg.gait_period) % 1)
        assert rewards.shape == (64, 3) and torch.isfinite(rewards).all()
        assert env._gait_steps.eq(1).all()
        # Timeouts and explicit partial resets must not reset any other clock.
        before = env._gait_phase.clone()
        ids = torch.tensor([0, 3], device=env.device)
        keep = torch.ones(64, dtype=torch.bool, device=env.device)
        keep[ids] = False
        root_before = env._robot.data.root_state_w[keep].clone()
        history = []
        if args.state_bank:
            for actuator in env._robot.actuators.values():
                for name in ('positions_delay_buffer', 'velocities_delay_buffer', 'efforts_delay_buffer'):
                    ring = getattr(actuator, name)._circular_buffer
                    history.append((ring, ring._buffer[:, keep].clone(), ring._pointer, ring._num_pushes[keep].clone()))
        env._reset_idx(ids)
        if args.state_bank:
            check_bank_reset(ids)
            torch.testing.assert_close(env._robot.data.root_state_w[keep], root_before)
            for ring, buffer, pointer, pushes in history:
                torch.testing.assert_close(ring._buffer[:, keep], buffer)
                torch.testing.assert_close(ring._num_pushes[keep], pushes)
                assert ring._pointer == pointer
            print('[BANK RESET PASS] full/partial state, actions, targets and isolated delays', flush=True)
        torch.testing.assert_close(env._gait_phase[keep], before[keep])
        assert ((env._gait_phase[ids] == 0) | (env._gait_phase[ids] == .5)).all()
        assert env._gait_steps[ids].eq(0).all()
        env.set_commands([0., 0., 0.])
        assert env._get_observations()['policy'][:, -2:].eq(0).all()
        env._get_rewards()
        for key in ('gait_height', 'gait_contact', 'gait_swing_force', 'gait_stance_velocity', 'gait_flight'):
            before = env._episode_sums[key].clone()
            env._get_rewards()
            torch.testing.assert_close(env._episode_sums[key], before)
        env.reset()
        env.set_commands([.2, 0., 0.])
        env.episode_length_buf[0] = env.max_episode_length - 2
        obs, _, _, timeout, _ = env.step(actions)
        assert timeout[0]
        phase = env._gait_phase.clone()
        active = env._gait_active()
        torch.testing.assert_close(obs['policy'][:, -2:],
                                   torch.stack(((2 * torch.pi * phase).sin(), (2 * torch.pi * phase).cos()), -1) * active[:, None])
        if args.modes:
            env.reset()
            env.mode[:32] = 1
            env.mode[32:] = 3
            env._refresh_commands()
            env._get_rewards()
            for key in ('gait_height', 'gait_contact', 'gait_swing_force', 'gait_stance_velocity', 'gait_flight'):
                assert env._episode_sums[key].eq(0).all()
            assert env._get_observations()['policy'][:, 52:54].eq(0).all()
        env.reset()
        log = Path(tempfile.mkdtemp(prefix='b2_gait_modes_' if args.modes else 'b2_gait_teacher_'))
        dump_yaml(str(log / 'params/env.yaml'), cfg)
        dump_yaml(str(log / 'params/agent.yaml'), asdict(agent))
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=str(log), device=env.device)
        original = runner.alg.update

        def checked_update():
            value = original()
            assert all(torch.isfinite(torch.as_tensor(x)).all() for x in value.values())
            assert all(torch.isfinite(p).all() for p in runner.alg.policy.parameters())
            return value

        runner.alg.update = checked_update
        runner.learn(args.iterations, init_at_random_ep_len=True)
        model = log / f'model_{args.iterations - 1}.pt'
        runner.load(str(model), load_optimizer=False)
        with torch.inference_mode():
            action = runner.get_inference_policy()(wrapped.get_observations()[0])
            assert action.shape == (64, 12) and torch.isfinite(action).all()
            assert torch.isfinite(wrapped.step(action)[1]).all()
        print(f'[GAIT VERIFY PASS] modes={args.modes}; phase/reset/stop/yaw/PPO/reload; model={model}', flush=True)
    finally:
        if runner is not None and runner.writer is not None:
            runner.writer.close()
        wrapped.close()


try:
    main()
except Exception:
    traceback.print_exc()
    raise
finally:
    sys.stdout.flush()
    app.close()
