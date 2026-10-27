"""Actual-bank reset, delay isolation, rewards, success/failure and PPO checks."""
import argparse
from pathlib import Path
import sys
import tempfile
import traceback
from unittest.mock import patch
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--state_bank',required=True)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'scripts/rsl_rl'))
from _support.profiles import configure_imports,configuration
args.training_profile,args.rsl_rl_type,args.num_envs,args.seed='quad_return','constraints',64,42
configure_imports(args)
import torch
import gymnasium as gym
import B2_Lab.tasks
from rsl_rl.runners import OnPolicyRunner


def main():
    cfg,agent,task,Wrapper=configuration(args,play=True)
    wrapped=Wrapper(gym.make(task,cfg=cfg),agent.clip_actions)
    env=wrapped.unwrapped
    all_ids=env._robot._ALL_INDICES
    zeros=torch.zeros(64,12,device=env.device)
    try:
        def check_reset(ids):
            selected=env._bank_indices[ids]
            bank=env._standing_states
            state=bank['root_state'][selected].clone()
            state[:,:3]+=env._terrain.env_origins[ids]
            torch.testing.assert_close(env._robot.data.root_state_w[ids],state,atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(env._robot.data.joint_pos[ids],bank['joint_pos'][selected])
            torch.testing.assert_close(env._robot.data.joint_vel[ids],bank['joint_vel'][selected])
            torch.testing.assert_close(env.last_actions[ids],bank['actions'][selected])
            torch.testing.assert_close(env._robot.data.joint_pos_target[ids],bank['joint_target'][selected])
            assert env.mode[ids].eq(3).all() and env.commands[ids].eq(0).all()
        check_reset(all_ids)
        obs=env._get_observations()
        assert obs['policy'].shape==(64,52) and obs['critic'].shape==(64,60)
        torch.testing.assert_close(env._compute_critic_weights(),zeros.new_tensor([1,0,.3]).expand(64,-1))
        env.set_commands([.3,.2,.3]); assert env.commands.eq(0).all()
        for mode in (1,2):
            try: env.set_mode(mode)
            except ValueError: pass
            else: raise AssertionError('return accepted another mode')
        wrapped.step(zeros)
        ids=torch.tensor([0,7],device=env.device)
        keep=torch.tensor([i for i in range(64) if i not in (0,7)],device=env.device)
        state=env._robot.data.root_state_w[keep].clone()
        histories=[]
        for actuator in env._robot.actuators.values():
            for name in ('positions_delay_buffer','velocities_delay_buffer','efforts_delay_buffer'):
                ring=getattr(actuator,name)._circular_buffer
                histories.append((ring,ring._buffer[:,keep].clone(),ring._pointer,ring._num_pushes[keep].clone()))
        env._reset_idx(ids)
        check_reset(ids)
        torch.testing.assert_close(env._robot.data.root_state_w[keep],state)
        for ring,old,pointer,pushes in histories:
            torch.testing.assert_close(ring._buffer[:,keep],old)
            torch.testing.assert_close(ring._num_pushes[keep],pushes)
            assert ring._pointer==pointer
        for actuator in env._robot.actuators.values():
            ring=actuator.positions_delay_buffer._circular_buffer
            target=env._standing_states['joint_target'][env._bank_indices[ids]][:,actuator.joint_indices]
            torch.testing.assert_close(ring._buffer[:,ids],target.unsqueeze(0).expand(ring.max_length,-1,-1))
        print('[RESET PASS] learned poses, velocities, actions, partial delay isolation',flush=True)

        def flat_pose(height=.58):
            pose=env._robot.data.root_link_pose_w.clone()
            pose[:,2]=env._terrain.env_origins[:,2]+height
            pose[:,3:7]=pose.new_tensor([1,0,0,0])
            env._robot.write_root_pose_to_sim(pose)
            env._robot.write_root_velocity_to_sim(torch.zeros(64,6,device=env.device))
        contact=torch.zeros_like(env._contacts())
        contact[:,env._feet_contact_ids]=True
        flat_pose()
        with patch.object(env,'_contacts',return_value=contact):
            rewards=env._get_rewards()
            assert rewards['locomotion'].eq(0).all()
            terms_before={k:v.clone() for k,v in env._episode_sums.items()}
            env._get_rewards()
            assert (env._episode_sums['front_contact']-terms_before['front_contact']).eq(0).all()
            assert env._metric_sums['stand_hip_alignment_reward_rate'].eq(0).all()
            before=env._return_stats['successes'].clone()
            for _ in range(env._ready_steps_required):env._get_dones()
            assert env._return_stats['successes']-before==64
            for _ in range(env._return_hold_required):env._get_dones()
            assert env._return_stats['hold_passed']==64
            env._mode_elapsed.fill_(12)
            assert not env._get_dones()[0].any()
        env.reset();flat_pose()
        forbidden=contact.clone();forbidden[:,env._calf_contact_ids]=True
        with patch.object(env,'_contacts',return_value=forbidden):
            for _ in range(env._ready_steps_required+2):
                assert not env._get_dones()[0].any()  # contact alone is not terminal
            assert not env._quad_achieved.any()
            env._mode_elapsed.fill_(10)
            assert env._get_dones()[0].all()
        env.reset();flat_pose(.2)
        for _ in range(env._fail_steps_required):done,_=env._get_dones()
        assert done.all()
        env.reset()
        print('[RETURN PASS] zero walking, front landing allowed, calf cheating rejected, hold and failure',flush=True)
        log=Path(tempfile.mkdtemp(prefix='quad_return_verify_'))
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=str(log),device=env.device)
        update=runner.alg.update
        def checked():
            losses=update()
            assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
            return losses
        runner.alg.update=checked
        runner.learn(5,init_at_random_ep_len=False)
        runner.writer.close()
        runner.load(str(log/'model_4.pt'),load_optimizer=False)
        with torch.inference_mode():
            assert torch.isfinite(wrapped.step(runner.get_inference_policy()(wrapped.get_observations()[0]))[1]).all()
        print('[VERIFY PASS] quad_return, 64 environments, 5 PPO updates, save and reload',flush=True)
    finally:wrapped.close()

try:main()
except Exception:
    traceback.print_exc();sys.stderr.flush();raise
finally:
    sys.stdout.flush();app.close()
