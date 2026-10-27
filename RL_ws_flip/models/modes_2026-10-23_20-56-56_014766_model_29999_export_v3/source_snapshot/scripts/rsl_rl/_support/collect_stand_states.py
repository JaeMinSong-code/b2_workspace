"""Collect stand_hold states in an isolated simulator process, never PPO samples."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        from .profiles import configure_imports, configuration
        args.training_profile, args.rsl_rl_type, args.num_envs = 'stand_hold', 'constraints', 64
        configure_imports(args)
        import gymnasium as gym
        import torch
        import B2_Lab.tasks
        from rsl_rl.runners import OnPolicyRunner
        from B2_Lab.tasks.direct.b2_modes.standing_states import FIELDS, load_standing_states
        cfg, agent, task, Wrapper = configuration(args, play=True)
        wrapped = Wrapper(gym.make(task, cfg=cfg), agent.clip_actions)
        env = wrapped.unwrapped
        try:
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=env.device)
            runner.load(args.checkpoint, load_optimizer=False)
            policy = runner.get_inference_policy()
            stable = torch.zeros(64, dtype=torch.long, device=env.device)
            required, cadence = math.ceil(.3/env.step_dt), math.ceil(.2/env.step_dt)
            collected = {k: [] for k in FIELDS}
            count = qualified_steps = 0
            with torch.inference_mode():
                for step in range(math.ceil(60/env.step_dt)):
                    obs, _ = wrapped.get_observations()
                    _, _, done, _ = wrapped.step(policy(obs))
                    data = env._robot.data
                    valid = env._readiness()[0] & ~done.bool()
                    valid &= data.root_lin_vel_w.norm(dim=-1) < .2
                    valid &= data.root_ang_vel_w.norm(dim=-1) < .5
                    stable[:] = torch.where(valid, stable+1, 0)
                    qualified_steps += valid.sum().item()
                    if step % cadence == 0:
                        ids = (stable >= required).nonzero().flatten()[:2048-count]
                        if len(ids):
                            root = data.root_state_w[ids].clone()
                            root[:, :3] -= env._terrain.env_origins[ids]
                            snapshot = dict(root_state=root, joint_pos=data.joint_pos[ids],
                                            joint_vel=data.joint_vel[ids], actions=env.last_actions[ids],
                                            joint_target=data.joint_pos_target[ids])
                            for key, value in snapshot.items():
                                collected[key].append(value.detach().cpu().clone())
                            count += len(ids)
                    if step % math.ceil(5/env.step_dt) == 0:
                        print(f'[STATE COLLECTION] {step*env.step_dt:.1f}s, {count}/2048 states',flush=True)
                    if count == 2048:
                        break
            if count < 256:
                raise RuntimeError(f'Only {count} stable states in 60s (qualified env-steps={qualified_steps}). '
                                   'Check upright/height, rear-foot support, base/calf/front contact and velocity; no fallback pose used.')
            source = Path(args.checkpoint).resolve()
            bank = dict(version=1, source_profile='stand_hold', source_checkpoint=str(source),
                        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), seed=args.seed,
                        joint_names=env._robot.joint_names, step_dt=env.step_dt,
                        criteria=dict(hold_s=.3, linear_speed=.2, angular_speed=.5, sample_period_s=.2,
                                      upright=cfg.stand_ready_upright, height=cfg.stand_ready_height,
                                      clean_contact=True, rear_support=True),
                        **{k:torch.cat(v) for k,v in collected.items()})
            output=Path(args.output)
            output.parent.mkdir(parents=True,exist_ok=True)
            torch.save(bank,output)
            load_standing_states(output,env._robot.joint_names,env.step_dt)
            output.with_suffix('.json').write_text(json.dumps({k:v for k,v in bank.items() if k not in FIELDS},indent=2))
            print(f'[COLLECTION COMPLETE] {count} states: {output}',flush=True)
        finally:
            wrapped.close()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        sys.stdout.flush()
        app.close()


if __name__ == '__main__':
    main()
