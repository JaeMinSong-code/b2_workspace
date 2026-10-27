"""GPU checks for action contracts, partial-reset isolation, rewards, and recovery conditions."""
import argparse
from pathlib import Path
import sys
import traceback
from unittest.mock import patch
from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training_profile", choices=("quad_walk", "fall_recovery"), required=True)
    parser.add_argument("--state_bank")
    parser.add_argument("--zero_baseline", action="store_true", help="Diagnose fixed quad-reference control; recovery starts from prone")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    failed = False
    try:
        verify(args)
    except Exception:
        failed = True
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        app.close()
    if failed:
        raise SystemExit(1)


def verify(args):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts/rsl_rl"))
    from _support.profiles import configure_imports, configuration
    args.num_envs, args.seed, args.rsl_rl_type = 64, 42, "constraints"
    configure_imports(args)
    import torch
    import gymnasium as gym
    import B2_Lab.tasks  # noqa: F401
    cfg, agent, task, Wrapper = configuration(args, play=True)
    wrapped = Wrapper(gym.make(task, cfg=cfg), agent.clip_actions)
    env = wrapped.unwrapped
    try:
        obs, _ = wrapped.get_observations()
        assert obs.shape == (64, 48)
        assert env._get_observations()["critic"].shape == (64, 56)
        actions = torch.randn(64, 12, device=env.device)
        env._pre_physics_step(actions)
        torch.testing.assert_close(env._processed_actions, env._quad_pose + cfg.action_scale * actions)
        assert env.is_standing.eq(0).all()
        env.set_commands([.2, .1, .1])
        assert (env.commands.eq(0).all() if env.recovery else env.commands.abs().sum() > 0)
        wrapped.step(actions)
        ids = torch.tensor([0, 7], device=env.device)
        keep = torch.tensor([i for i in range(64) if i not in (0, 7)], device=env.device)
        state = env._robot.data.root_state_w[keep].clone()
        histories = []
        for actuator in env._robot.actuators.values():
            for name in ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer"):
                ring = getattr(actuator, name)._circular_buffer
                histories.append((ring, ring._buffer[:, keep].clone(), ring._pointer, ring._num_pushes[keep].clone()))
        env._reset_idx(ids)
        torch.testing.assert_close(env._robot.data.root_state_w[keep], state)
        for ring, old, pointer, pushes in histories:
            torch.testing.assert_close(ring._buffer[:, keep], old)
            torch.testing.assert_close(ring._num_pushes[keep], pushes)
            assert ring._pointer == pointer
        for actuator in env._robot.actuators.values():
            ring = actuator.positions_delay_buffer._circular_buffer
            target = env._processed_actions[ids][:, actuator.joint_indices]
            torch.testing.assert_close(ring._buffer[:, ids], target.unsqueeze(0).expand(ring.max_length, -1, -1))
        torch.testing.assert_close(env._robot.data.joint_pos_target[ids], env._processed_actions[ids])
        torch.testing.assert_close(env.last_actions[ids], env._actions[ids])
        if env.recovery:
            bank = env._bank
            rows = env._bank_indices[ids]
            expected = bank["root_state"][rows].clone()
            expected[:, :3] += env._terrain.env_origins[ids]
            torch.testing.assert_close(env._robot.data.root_state_w[ids], expected)
            torch.testing.assert_close(env._robot.data.joint_pos[ids], bank["joint_pos"][rows])
            torch.testing.assert_close(env._processed_actions[ids], bank["joint_target"][rows])
        print("[VERIFY PASS] observations, quad action reference, partial reset and delay isolation", flush=True)

        env.reset()
        root = env._robot.data.root_link_pose_w.clone()
        root[:, 2] = env._terrain.env_origins[:, 2] + .58
        root[:, 3:7] = root.new_tensor([1, 0, 0, 0])
        env._robot.write_root_pose_to_sim(root)
        env._robot.write_root_velocity_to_sim(torch.zeros(64, 6, device=env.device))
        c = torch.zeros_like(env._contacts())
        c[:, env._feet_contact_ids] = True
        with patch.object(env, "_contacts", return_value=c):
            if env.recovery:
                velocity = torch.zeros(64, 6, device=env.device)
                velocity[:, 3] = 1.0
                env._robot.write_root_velocity_to_sim(velocity)
                env._get_rewards()
                assert env._last_terms["stop_motion"].eq(0).all(), "recovery motion must not be penalized before success"
                env._robot.write_root_velocity_to_sim(torch.zeros_like(velocity))
                count = 0
                hold = 0
                for _ in range(round((cfg.recovery_ready_s + cfg.recovery_hold_s) / env.step_dt) + 5):
                    assert not env._get_dones()[0].any()
                    count += int(env._new_success.sum())
                    hold += int(env._new_hold.sum())
                assert count == hold == 64
                env._robot.write_root_velocity_to_sim(velocity)
                env._get_rewards()
                assert env._last_terms["stop_motion"].lt(0).all(), "post-recovery hold must suppress motion"
                env._robot.write_root_velocity_to_sim(torch.zeros_like(velocity))
                assert env._get_rewards()["locomotion"].eq(0).all()
                env._achieved.zero_()
                env._ready_steps.zero_()
                c[:, env._calf_contact_ids] = True
                for _ in range(round(cfg.recovery_ready_s / env.step_dt) + 3):
                    env._get_dones()
                assert not env._achieved.any()
                # Low/inverted poses are legal until recovery timeout.
                env._elapsed.zero_()
                root[:, 2] = env._terrain.env_origins[:, 2] + .18
                root[:, 3:7] = root.new_tensor([0, 1, 0, 0])
                env._robot.write_root_pose_to_sim(root)
                for _ in range(20):
                    assert not env._get_dones()[0].any()
                env._elapsed.fill_(cfg.recovery_timeout_s)
                assert env._get_dones()[0].all()
            else:
                # Moving with fewer than four contacts must remain a valid walking state.
                c[:, env._feet_contact_ids[0]] = False
                env.set_commands([.2, 0, 0])
                assert not env._get_dones()[0].any()
                env._get_rewards()
                assert env._last_terms["stop_motion"].eq(0).all()
                assert env._last_terms["lin_vel_track"].gt(0).all()
                env.set_commands([0, 0, 0])
                env._get_rewards()
                for key in ("air_time", "clearance", "flight"):
                    assert env._last_terms[key].eq(0).all()
        print("[VERIFY PASS] reward gating, support and sustained recovery/hold conditions", flush=True)
        env.reset()
        for _ in range(25):
            result = wrapped.step(torch.zeros(64, 12, device=env.device))
            assert torch.isfinite(result[1]).all()
        if args.zero_baseline:
            if env.recovery:
                env._evaluation_class = 2
            env.reset()
            success = torch.zeros(64, dtype=torch.bool, device=env.device)
            for _ in range(round((9.0 if env.recovery else 3.0) / env.step_dt)):
                wrapped.step(torch.zeros(64, 12, device=env.device))
                success |= env._achieved
            height = env._robot.data.root_pos_w[:, 2] - env._terrain.env_origins[:, 2]
            print(f"[ZERO BASELINE] recovery={env.recovery}, successes={int(success.sum())}/64, "
                  f"ready={int(env._ready().sum())}/64, height={float(height.min()):.4f}..{float(height.max()):.4f}", flush=True)
        print(f"[VERIFY COMPLETE] {args.training_profile}", flush=True)
    finally:
        wrapped.close()


if __name__ == "__main__":
    main()
