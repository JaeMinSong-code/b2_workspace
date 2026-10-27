"""Deterministic stand_hold rollout and USD forward-kinematics hip diagnosis."""
import argparse
import json
from pathlib import Path
import sys
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--steps', type=int, default=1500)
parser.add_argument('--num_envs', type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'scripts/rsl_rl'))
from _support.profiles import configure_imports, configuration
args.training_profile, args.rsl_rl_type, args.seed = 'stand_hold', 'constraints', 42
configure_imports(args)
import numpy as np
import torch
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation
import gymnasium as gym
import B2_Lab.tasks
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from B2_Lab.robots.B2_robot import B2_USD_PATH


def transform(pos, quat):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    t[:3, 3] = pos
    return t


def main():
    cfg, agent, task, Wrapper = configuration(args, play=True)
    wrapped = Wrapper(gym.make(task, cfg=cfg), agent.clip_actions)
    env = wrapped.unwrapped
    try:
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=env.device)
        runner.load(args.checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy()
        names = env._robot.joint_names
        hips = [names.index(n) for n in ('RL_hip_joint','RR_hip_joint')]
        bodies, _ = env._robot.find_bodies(['RL_hip','RL_calf','RL_foot','RR_hip','RR_calf','RR_foot'], preserve_order=True)
        stage = Usd.Stage.Open(B2_USD_PATH)
        joints = []
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not a or not b:
                continue
            axis = str(prim.GetAttribute('physics:axis').Get()) if prim.IsA(UsdPhysics.RevoluteJoint) else None
            joints.append((prim.GetName(), a[0].name, b[0].name,
                           transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                           np.linalg.inv(transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())), axis))

        def fk(q):
            result = {'base_link': np.eye(4)}
            pending = joints.copy()
            while pending:
                progressed = False
                for item in pending[:]:
                    name, a, b, pre, post, axis = item
                    if a not in result:
                        continue
                    motion = np.eye(4)
                    if axis and name in names:
                        motion[:3,:3] = Rotation.from_euler(axis.lower(), q[names.index(name)]).as_matrix()
                    result[b] = result[a] @ pre @ motion @ post
                    pending.remove(item)
                    progressed = True
                if not progressed:
                    break
            return np.stack([result[n][:3,3] for n in ('RL_hip','RL_calf','RL_foot','RR_hip','RR_calf','RR_foot')])

        sums = dict(ready=0., falls=0., samples=0.)
        records = []
        with torch.inference_mode():
            for step in range(args.steps):
                env.set_commands([0,0,0])
                obs, _ = wrapped.get_observations()
                _, _, done, _ = wrapped.step(policy(obs))
                data = env._robot.data
                ready = (-data.projected_gravity_b[:,0] > .95) & (data.root_pos_w[:,2] - env._terrain.env_origins[:,2] > .8)
                sums['ready'] += ready.sum().item()
                sums['falls'] += env.reset_terminated.sum().item()
                sums['samples'] += env.num_envs
                if step % 25 == 0 and ready.any():
                    i = ready.nonzero()[0,0].item()
                    q = data.joint_pos[i].cpu().numpy()
                    original = fk(q)
                    corrected = q.copy(); corrected[hips] = 0
                    neutral = fk(corrected)
                    rot = data.root_quat_w[i].expand(6,-1)
                    measured = quat_apply_inverse(rot, data.body_link_pos_w[i,bodies] - data.root_pos_w[i]).cpu().numpy()
                    error = float(np.max(np.abs(original-measured)))
                    if error > .005:
                        raise AssertionError(f'FK mismatch {error}; do not use this geometry diagnosis')
                    # Chest-horizontal left vector transformed into body coordinates.
                    chest = quat_apply(rot[:1], rot.new_tensor([[0,0,-1.]]))[0]
                    left_w = torch.stack((-chest[1],chest[0],chest.new_zeros(())))
                    left_w /= left_w.norm()
                    left_b = quat_apply_inverse(rot[:1],left_w.unsqueeze(0))[0].cpu().numpy()
                    def inward(points):
                        return float(((points[0]-points[1]) @ left_b + (points[4]-points[3]) @ left_b)/2)
                    records.append(dict(step=step, hips=q[hips].tolist(), knee_body=original[[1,4]].tolist(),
                                        neutral_knee_body=neutral[[1,4]].tolist(), inward_m=inward(original),
                                        neutral_inward_m=inward(neutral), fk_error_m=error))
        result = dict(checkpoint=args.checkpoint, **sums, upright_fraction=sums['ready']/sums['samples'],
                      stand_stats={k:v.item() for k,v in env._stand_stats.items()}, geometry=records)
        if records:
            result['mean_abs_hip_rad'] = np.abs([r['hips'] for r in records]).mean(axis=0).tolist()
            result['mean_inward_m'] = float(np.mean([r['inward_m'] for r in records]))
            result['neutral_mean_inward_m'] = float(np.mean([r['neutral_inward_m'] for r in records]))
        Path(args.output).write_text(json.dumps(result,indent=2))
        print('[DIAG COMPLETE]', json.dumps({k:v for k,v in result.items() if k!='geometry'}),flush=True)
    finally:
        wrapped.close()

try:
    main()
finally:
    sys.stdout.flush()
    app.close()
