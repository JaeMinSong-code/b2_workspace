"""Verify Standup transitions and run five PPO iterations in Isaac Lab.

Run with the Isaac Lab Python environment:
    python scripts/tools/verify_standup.py --headless

Checkpoints are written to a temporary directory, outside normal training logs.
"""

import argparse
from collections import Counter
from copy import deepcopy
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

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/rsl_rl_multi_critic"))

from isaaclab.managers import EventManager, EventTermCfg
from isaaclab.utils.math import quat_from_euler_xyz
from rsl_rl.runners import OnPolicyRunner

from B2_Lab.robots.B2_robot import B2_CFG
from B2_Lab.tasks.direct.b2_standup.agents.rsl_rl_ppo_cfg import B2StandupPPORunnerCfg
from B2_Lab.tasks.direct.b2_standup.agents.vecenv_wrapper import RslRlMultiCriticVecEnvWrapper
from B2_Lab.tasks.direct.b2_standup.b2_standup_env import B2StandupEnv
from B2_Lab.tasks.direct.b2_standup.b2_standup_env_cfg import B2StandupEnvCfg


def check_mode(env, obs=None):
    gravity = env._robot.data.projected_gravity_b
    alpha = (-gravity[:, 2]).clamp(0, 1)
    beta = (-gravity[:, 0]).clamp(0, 1) * env.is_standing
    torch.testing.assert_close(env.alpha, alpha)
    torch.testing.assert_close(env.beta, beta)
    if obs is not None:
        assert obs["policy"].shape == (64, 48)
        assert obs["critic"].shape == (64, 56)
        torch.testing.assert_close(obs["policy"][:, 42:45], torch.stack([alpha, beta, env.is_standing], -1))
        torch.testing.assert_close(obs["critic"][:, 42:45], obs["policy"][:, 42:45])


def check_quad_reset(env, env_ids=slice(None)):
    data = env._robot.data
    gravity = data.projected_gravity_b[env_ids]
    torch.testing.assert_close(gravity, gravity.new_tensor([0.0, 0.0, -1.0]).expand_as(gravity))
    torch.testing.assert_close(data.joint_pos[env_ids], data.default_joint_pos[env_ids])
    root_pos = data.root_pos_w[env_ids] - env._terrain.env_origins[env_ids]
    torch.testing.assert_close(root_pos, data.default_root_state[env_ids, :3])


def main():
    counts = Counter()
    base_limits = deepcopy(B2_CFG.actuators["legs"].velocity_limit)
    base_sim_limits = deepcopy(B2_CFG.actuators["legs"].velocity_limit_sim)
    cfg = B2StandupEnvCfg()
    cfg.scene.num_envs = 64
    cfg.seed = 42
    assert cfg.fall_reset_prob == 0.0

    def reset_probe(env, env_ids):
        counts["reset_term"] += 1

    cfg.events.reset_probe = EventTermCfg(func=reset_probe, mode="reset")
    apply_events = EventManager.apply

    def counted_apply(manager, mode, *args, **kwargs):
        counts[mode] += 1
        return apply_events(manager, mode, *args, **kwargs)

    with patch.object(EventManager, "apply", counted_apply):
        env = B2StandupEnv(cfg)
        try:
            assert counts["startup"] == 1, counts
            wrapped = RslRlMultiCriticVecEnvWrapper(env, clip_actions=100.0)
            assert counts["reset"] == counts["reset_term"] == 1, counts
            check_mode(env, env._get_observations())
            check_quad_reset(env)

            # Verify every joint in every environment, including the PhysX values.
            expected = torch.tensor([
                12.0 if name.endswith("_calf_joint") else 20.0
                for name in env._robot.data.joint_names
            ], device=env.device)
            torch.testing.assert_close(env._joint_vel_limits, expected)
            torch.testing.assert_close(env._robot.data.joint_vel_limits, expected.expand(64, -1))
            physical_limits = env._robot.root_physx_view.get_dof_max_velocities().to(env.device)
            torch.testing.assert_close(physical_limits, expected.expand(64, -1))
            for actuator in env._robot.actuators.values():
                torch.testing.assert_close(actuator.velocity_limit, expected.expand(64, -1))
                torch.testing.assert_close(actuator.velocity_limit_sim, expected.expand(64, -1))
            assert B2_CFG.actuators["legs"].velocity_limit == base_limits
            assert B2_CFG.actuators["legs"].velocity_limit_sim == base_sim_limits

            # Check reward timing and exact tracking kernels on real simulation states.
            get_rewards = env._get_rewards

            def checked_rewards():
                check_mode(env)
                previous = {k: env._episode_sums[k].clone() for k in ("lin_vel_track", "yaw_track")}
                result = get_rewards()
                data = env._robot.data
                lin_err = (env.commands[:, 0] - data.root_lin_vel_b[:, 2]).square()
                lin_err += (env.commands[:, 1] - data.root_lin_vel_b[:, 1]).square()
                yaw_err = (env.commands[:, 2] - data.root_ang_vel_b[:, 0]).square()
                for key, expected_reward in (
                    ("lin_vel_track", torch.exp(-lin_err / 0.05) * cfg.lin_vel_scale * env.step_dt),
                    ("yaw_track", torch.exp(-yaw_err / 0.25) * cfg.yaw_rate_scale * env.step_dt),
                ):
                    torch.testing.assert_close(env._episode_sums[key] - previous[key], expected_reward, atol=1e-5, rtol=1e-4)
                return result

            env._get_rewards = checked_rewards
            # Force an upright-to-quad timeout to distinguish s_t weights from reset weights.
            ids = torch.tensor([0], device=env.device)
            pose = env._robot.data.root_link_pose_w[ids].clone()
            pose[:, 2] = 1.1
            zero = torch.zeros(1, device=env.device)
            pose[:, 3:7] = quat_from_euler_xyz(zero, zero - torch.pi / 2, zero)
            env._robot.write_root_pose_to_sim(pose, ids)
            env.is_standing[0] = 1.0
            cfg.is_standing_prob = 0.0
            env.episode_length_buf[:] = 0
            env.episode_length_buf[0] = env.max_episode_length - 2
            env._get_observations()
            before = env._compute_critic_weights().clone()
            assert before[0, 3] > 0.99
            obs, rewards, terminated, truncated, info = env.step(torch.zeros(64, 12, device=env.device))
            assert truncated[0] and not terminated.any()
            assert env.is_standing[0] == 0
            check_quad_reset(env, ids)
            torch.testing.assert_close(info["critic_weights"], before)
            check_mode(env, obs)
            assert counts["reset"] == counts["reset_term"] == 2, counts
            assert torch.isfinite(rewards).all()
            # An ordinary transition must preserve its own pre-action weights too.
            before = env._compute_critic_weights().clone()
            obs, _, _, _, info = env.step(torch.zeros(64, 12, device=env.device))
            torch.testing.assert_close(info["critic_weights"], before)
            check_mode(env, obs)

            cfg.is_standing_prob = 0.5
            wrapped.reset()
            check_mode(env, env._get_observations())
            check_quad_reset(env)
            assert counts["reset"] == counts["reset_term"] == 3, counts

            log_dir = tempfile.mkdtemp(prefix="b2_standup_verify_")
            runner = OnPolicyRunner(wrapped, B2StandupPPORunnerCfg().to_dict(), log_dir=log_dir, device=env.device)
            update = runner.alg.update

            def checked_update():
                losses = update()
                assert all(torch.isfinite(torch.tensor(value)) for value in losses.values()), losses
                assert all(torch.isfinite(param).all() for param in runner.alg.policy.parameters())
                return losses

            runner.alg.update = checked_update
            runner.learn(num_learning_iterations=5, init_at_random_ep_len=True)
            checkpoint = Path(log_dir) / "model_4.pt"
            assert checkpoint.is_file()
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            assert saved["iter"] == 4
            assert counts["startup"] == 1
            assert counts["reset"] == counts["reset_term"], counts
            runner.writer.flush()
            runner.writer.close()
            print(f"[VERIFY PASS] 64 envs, limits, events, reward/observation timing, reset weights, 5 PPO updates; {checkpoint}", flush=True)
        finally:
            env.close()


try:
    main()
except Exception:
    # Kit shutdown can exit before Python prints an unhandled exception.
    traceback.print_exc()
    sys.stderr.flush()
    raise
finally:
    sys.stdout.flush()
    app.close()
