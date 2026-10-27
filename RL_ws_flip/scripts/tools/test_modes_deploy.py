"""Portable adapter parity against the actual environment observation/control methods."""
import ast
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/rsl_rl'))
from _support.deployment_reference import build_observation, joint_targets, advance_gait_phase
from _support.modes_deploy import expand_joints, deployment_config, validation_cases
from _support.teachers import JOINT_NAMES


def environment_excerpt():
    base = ast.parse((ROOT/'source/B2_Lab/B2_Lab/tasks/direct/b2_standup/b2_standup_env.py').read_text())
    biped = ast.parse((ROOT/'source/B2_Lab/B2_Lab/tasks/direct/b2_biped_walk/b2_biped_walk_env.py').read_text())
    modes = ast.parse((ROOT/'source/B2_Lab/B2_Lab/tasks/direct/b2_modes/b2_modes_env.py').read_text())
    def methods(tree, names):
        cls = next(n for n in tree.body if isinstance(n,ast.ClassDef))
        return [n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    tree = ast.Module(body=[
        ast.ClassDef(name='Base',bases=[],keywords=[],decorator_list=[],body=methods(base,{'_compute_mode','_get_observations'})),
        ast.ClassDef(name='Biped',bases=[ast.Name(id='Base',ctx=ast.Load())],keywords=[],decorator_list=[],
                     body=methods(biped,{'_get_observations','_gait_active','_advance_gait'})),
        ast.ClassDef(name='Modes',bases=[ast.Name(id='Biped',ctx=ast.Load())],keywords=[],decorator_list=[],
                     body=methods(modes,{'_update_pose_blend','_get_observations','_pre_physics_step'})),
    ],type_ignores=[])
    scope = {'torch':torch, 'math':math,
             'motion_requested':lambda command, threshold: (command[:, :2].norm(dim=-1) > threshold) | (command[:, 2].abs() > threshold)}
    exec(compile(ast.fix_missing_locations(tree),'actual_environment_excerpt','exec'),scope)
    return scope['Modes']()


class DeploymentTests(unittest.TestCase):
    def test_deployment_config_legacy_and_clock_contracts(self):
        env=dict(robot=dict(init_state=dict(joint_pos={'.*':0.}),actuators=dict(legs=dict(
            stiffness=160.,damping=5.,effort_limit=200.,velocity_limit=20.,velocity_limit_sim=20.,min_delay=0,max_delay=5))),
            sim=dict(dt=.005),decimation=4,action_scale=.25,pose_blend_upright_start=.2,pose_blend_upright_end=.9,
            cmd_lin_vel_x=[-.3,.3],cmd_lin_vel_y=[-.2,.2],cmd_yaw=[-.3,.3],automatic_mode_cycle=True,
            stand_ready_upright=.9,stand_ready_height=.75,contact_force_threshold=1.,
            contact_sensor=dict(history_length=3),readiness_hold_s=.3,
            gait_period=.84,gait_command_threshold=.01,gait_height=.06,gait_height_mode='minimum')
        agent=dict(clip_actions=100.)
        manifest=dict(contract=dict(joint_names=JOINT_NAMES))
        for enabled in (False,True):
            width=54 if enabled else 52
            env.update(gait_enabled=enabled,observation_space=width,state_space=width+8)
            config=deployment_config(env,agent,Path('/run/model_1.pt'),'hash',manifest)
            d=config['deployment']
            self.assertEqual(d['model']['input_dim'],width)
            self.assertEqual(sum(item['size'] for item in d['observation']['layout']),width)
            self.assertEqual(d['gait']['enabled'],enabled)
            obs,_,modes=validation_cases(config)
            self.assertEqual(obs.shape,(384,width))
            if enabled:
                self.assertEqual(d['gait']['period_s'],.84)
                self.assertEqual(d['gait']['training_height_mode'],'minimum')
                self.assertTrue((obs[modes!=2,-2:]==0).all())
                np.testing.assert_array_equal(obs[1,-2:],[0.,0.])
                self.assertGreater(np.linalg.norm(obs[4,-2:]),.99)
        env['observation_space']=52  # phase flag and checkpoint contract must agree
        with self.assertRaises(ValueError):
            deployment_config(env,agent,Path('/run/model_1.pt'),'hash',manifest)

    def test_adapter_matches_training_observations_and_targets(self):
        self.check_adapter(False)

    def test_phase_adapter_matches_training_observations_and_clock(self):
        self.check_adapter(True)

    def check_adapter(self, gait_enabled):
        torch.manual_seed(4)
        n=9
        env=environment_excerpt()
        noise=SimpleNamespace(func=lambda value,cfg:value)
        env.cfg=SimpleNamespace(ang_vel_noise_cfg=noise,projected_gravity_noise_cfg=noise,
            joint_pos_noise_cfg=noise,joint_vel_noise_cfg=noise,pose_blend_upright_start=.2,
            pose_blend_upright_end=.9,gait_enabled=gait_enabled,action_scale=.25,
            gait_period=.84,gait_command_threshold=.01)
        env.step_dt=.02
        env._gait_phase=torch.linspace(0., .99, n)
        env.mode=torch.tensor([1,2,3]*3)
        env.WALK=2
        env.pose_blend=torch.zeros(n)
        env.is_standing=(env.mode!=3).float()
        gravity=torch.tensor([[0.,0.,-1.],[-1.,0.,0.],[-.5,0.,-np.sqrt(.75)]],dtype=torch.float32).repeat(3,1)
        upright=torch.tensor([.6,-.6,0.,0.,.3,.3,2.39237,2.39237,-2.4,-2.4,-1.59216,-1.59216])
        quad=torch.tensor([0.]*4+[.7732]*4+[-1.5]*4)
        data=SimpleNamespace(root_ang_vel_b=torch.randn(n,3),projected_gravity_b=gravity,
            joint_pos=upright+torch.randn(n,12)*.2,default_joint_pos=upright.expand(n,-1),
            joint_vel=torch.randn(n,12),root_lin_vel_b=torch.zeros(n,3),root_pos_w=torch.zeros(n,3))
        env._robot=SimpleNamespace(data=data)
        env._contact_sensor=SimpleNamespace(data=SimpleNamespace(net_forces_w_history=torch.zeros(n,3,4,3)))
        env._feet_contact_ids=[0,1,2,3]
        env.last_actions=torch.randn(n,12)
        raw_commands=torch.tensor([[.9,-.9,.9]]).expand(n,-1)
        raw_commands=raw_commands.clone()
        raw_commands[1]=0.  # mode 2 stopped
        raw_commands[4]=torch.tensor([0., 0., -.2])  # pure yaw
        env.commands=raw_commands.clamp(torch.tensor([-.3,-.2,-.3]),torch.tensor([.3,.2,.3]))*(env.mode==2)[:,None]
        kwargs = dict(gait_phase=env._gait_phase.numpy(),gait_command_threshold=.01) if gait_enabled else {}
        actual=build_observation(data.root_ang_vel_b.numpy(),gravity.numpy(),data.joint_pos.numpy(),
            data.joint_vel.numpy(),env.last_actions.numpy(),env.mode.numpy(),raw_commands.numpy(),
            upright.numpy(),[[-.3,.3],[-.2,.2],[-.3,.3]],**kwargs)
        expected=env._get_observations()['policy'].numpy()
        np.testing.assert_allclose(actual,expected,atol=1e-6)
        self.assertEqual(actual.shape, (n,54 if gait_enabled else 52))
        if gait_enabled:
            np.testing.assert_array_equal(actual[1,-2:], [0.,0.])
            self.assertGreater(np.linalg.norm(actual[4,-2:]), .99)
            # Full cycles, wraparound, command stops and reversals: same order as training.
            for step in range(85):
                if step == 20: env.commands.zero_()
                if step == 22: env.commands[:,2]=(env.mode==2).float()*.2
                phase=advance_gait_phase(env._gait_phase.numpy(),env.mode.numpy(),env.commands.numpy(),.02,.84,.01)
                env._advance_gait()
                np.testing.assert_allclose(phase,env._gait_phase.numpy(),atol=1e-6)
        env._quad_pose=quad.expand(n,-1)
        env._actions=torch.zeros(n,12)
        env._refresh_commands=lambda:None
        env._advance_gait=lambda:None
        raw_actions=torch.randn(n,12)*140
        env._pre_physics_step(raw_actions)
        target,action=joint_targets(raw_actions.numpy(),gravity.numpy(),env.mode.numpy(),quad.numpy(),upright.numpy())
        np.testing.assert_allclose(target,env._processed_actions.numpy(),atol=1e-6)
        np.testing.assert_array_equal(action,env._actions.numpy())

    def test_joint_mapping_rejects_missing_or_ambiguous_patterns(self):
        self.assertEqual(expand_joints({'.*_hip_joint':20.,'.*_calf_joint':12.},['RL_hip_joint','RR_calf_joint']),[20.,12.])
        with self.assertRaises(ValueError):
            expand_joints({'.*':1.,'.*_hip_joint':2.},['RL_hip_joint'])
        with self.assertRaises(ValueError):
            expand_joints({'FL_hip_joint':1.},['RL_hip_joint'])


if __name__=='__main__':
    unittest.main()
