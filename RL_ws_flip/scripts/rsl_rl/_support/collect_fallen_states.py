"""Drop folded robots without terrain penetration and collect settled fall classes."""
import argparse
import json
import math
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    failed = False
    try:
        from .profiles import configure_imports
        args.training_profile, args.rsl_rl_type = "fall_recovery", "constraints"
        configure_imports(args)
        collect(args)
    except Exception:
        failed = True
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        app.close()
    if failed:
        raise SystemExit(1)


def collect(args):
    import torch
    import gymnasium as gym
    import B2_Lab.tasks  # noqa: F401
    from isaaclab.utils.math import quat_from_euler_xyz
    from B2_Lab.tasks.direct.b2_quadruped.quadruped_env_cfg import B2FallRecoveryEnvCfg
    from B2_Lab.tasks.direct.b2_quadruped.logic import FALL_CLASSES, classify_falls
    from B2_Lab.tasks.direct.b2_quadruped.fallen_states import load_fallen_states, FIELDS
    from B2_Lab.tasks.direct.b2_modes.standing_states import seed_delayed_targets
    cfg = B2FallRecoveryEnvCfg()
    cfg.scene.num_envs, cfg.sim.device, cfg.seed, cfg.events = 128, args.device, args.seed, None
    cfg.recovery_collect = True
    sim = gym.make("B2-Fall-Recovery-MultiCritic", cfg=cfg)
    env = sim.unwrapped
    groups = [[] for _ in FALL_CLASSES]
    counts = [0] * 4
    try:
        env.reset()
        for batch in range(24):
            env.reset()
            n = env.num_envs
            desired = torch.arange(n, device=env.device) % 4
            q = env._quad_pose.clone()
            q[:, env._hip_ids] = 0
            q[:, env._thigh_ids] = 1.3
            q[:, env._calf_ids] = -2.5
            q += torch.empty_like(q).uniform_(-0.12, 0.12)
            q = q.clamp(env._joint_pos_limits[:, 0], env._joint_pos_limits[:, 1])
            action = (q - env._quad_pose) / cfg.action_scale
            root = env._robot.data.default_root_state.clone()
            root[:, :3] = env._terrain.env_origins
            root[:, 2] += 1.2
            roll = root.new_tensor([math.pi / 2, -math.pi / 2, 0, math.pi])[desired]
            roll += torch.empty(n, device=env.device).uniform_(-0.12, 0.12)
            pitch = torch.empty_like(roll).uniform_(-0.12, 0.12)
            yaw = torch.empty_like(roll).uniform_(-math.pi, math.pi)
            root[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
            root[:, 7:] = 0
            env._robot.write_root_pose_to_sim(root[:, :7])
            env._robot.write_root_velocity_to_sim(root[:, 7:])
            env._robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            env._robot.set_joint_position_target(q)
            env._processed_actions.copy_(q)
            env._actions.copy_(action)
            env.last_actions.copy_(action)
            for actuator in env._robot.actuators.values():
                seed_delayed_targets(actuator, env._robot._ALL_INDICES, q[:, actuator.joint_indices])
            # Advance the same scene/control timestep as training; preserve real contacts.
            for _ in range(round(2.0 / env.step_dt)):
                env.step(action)
            d = env._robot.data
            height = d.root_pos_w[:, 2] - env._terrain.env_origins[:, 2]
            labels = classify_falls(d.projected_gravity_b, height)
            valid = ((labels >= 0) & (height > 0.08) & (height < 0.8)
                     & (d.root_lin_vel_w.norm(dim=-1) < 0.5) & (d.root_ang_vel_w.norm(dim=-1) < 1.5)
                     & ((d.body_link_pos_w[:, :, 2] - env._terrain.env_origins[:, 2:3]).amin(-1) > -0.04)
                     & env._contacts().any(-1))
            for k in range(4):
                ids = (valid & (labels == k)).nonzero().flatten()[:max(0, 256 - counts[k])]
                if not len(ids):
                    continue
                state = {"root_state": d.root_state_w[ids].clone(), "joint_pos": d.joint_pos[ids].clone(),
                         "joint_vel": d.joint_vel[ids].clone(), "actions": action[ids].clone(), "joint_target": q[ids].clone(),
                         "labels": labels[ids].clone()}
                state["root_state"][:, :3] -= env._terrain.env_origins[ids]
                groups[k].append({key: value.cpu() for key, value in state.items()})
                counts[k] += len(ids)
            print(f"[FALL BANK] batch={batch + 1}, counts={dict(zip(FALL_CLASSES, counts))}", flush=True)
            if min(counts) >= 256:
                break
        if min(counts) < 64:
            raise RuntimeError(f"Could not collect >=64 valid states per class: {counts}")
        all_states = [state for group in groups for state in group]
        bank = {key: torch.cat([state[key] for state in all_states]) for key in (*FIELDS, "labels")}
        bank.update(version=1, source_profile="fall_recovery", joint_names=env._robot.joint_names,
                    quad_reference=env._quad_pose[0].cpu(), action_scale=cfg.action_scale,
                    step_dt=env.step_dt, seed=args.seed, collection="folded PD target; 1.2m release; 2s settling; measured orientation labels")
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bank, output)
        load_fallen_states(output, env._robot.joint_names, env.step_dt)
        from .teachers import sha256
        output.with_suffix(".json").write_text(json.dumps({"version": 1, "sha256": sha256(output), "counts": dict(zip(FALL_CLASSES, counts)),
                                                         "seed": args.seed, "collection": bank["collection"]}, indent=2))
        print(f"[FALL BANK COMPLETE] {output}", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
