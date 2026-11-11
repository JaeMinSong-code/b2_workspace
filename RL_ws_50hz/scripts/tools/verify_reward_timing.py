"""Regression checks for substep collision capture and post-physics heights."""

import ast
from types import SimpleNamespace as NS
import unittest

import torch

from verify_contact_liftoff import TASK, Reward, CFG, StepUpGuide, FootResidualOrientation


tree = ast.parse((TASK / 'b2_lab_env.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'B2LabEnv')
names = {'step', '_update_height_measurements', 'compute_foot_height_data', '_update_foot_contacts'}
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
partial = ast.ClassDef(name='EnvMethods', bases=[], keywords=[], body=methods, decorator_list=[])
module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), partial], type_ignores=[])
namespace = {'torch': torch}
exec(compile(ast.fix_missing_locations(module), 'env_methods', 'exec'), namespace)


class TimingEnv(namespace['EnvMethods']):
    def __init__(self):
        self.num_envs = 2
        self.device = 'cpu'
        self.dt = .02
        self.physics_dt = .005
        self.cfg = NS(action_noise_model=None, decimation=4, events=None,
                      sim=NS(render_interval=4), foot_radius=.04, rewards=CFG,
                      commands=NS(zero_command_threshold=.05))
        self._feet_ids = [0, 1, 2, 3]
        self._feet_ids_contact = [3, 0, 2, 1]
        self._robot = NS(data=NS(body_pos_w=torch.zeros(2, 4, 3), body_lin_vel_w=torch.zeros(2, 4, 3),
                                root_pos_w=torch.zeros(2, 3),
                                root_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1)))
        self._commands = torch.tensor([[.5, 0., 0.]]).repeat(2, 1)
        self.desired_contact_states = torch.ones(2, 4)
        self._robot.data.body_pos_w[..., 2] = .24
        self._robot.data.body_lin_vel_w[..., 2] = -1.
        self._height_scanner = NS(data=NS(pos_w=torch.tensor([[0., 0., .55]]*2), ray_hits_w=torch.zeros(2, 4, 3)))
        for foot in ('fl', 'fr', 'rl', 'rr'):
            setattr(self, '_foot_scanner_'+foot, NS(data=NS(ray_hits_w=torch.zeros(2, 4, 3))))
        self._contact_sensor = NS(data=NS(net_forces_w=torch.zeros(2, 4, 3),
                                         net_forces_w_history=torch.zeros(2, 3, 4, 3)))
        self.foot_force = torch.zeros(2, 4, 3)
        self.foot_contact_state = torch.zeros(2, 4, dtype=torch.bool)
        self.foot_contact_time = torch.zeros(2, 4)
        self.swing_clearance_hold_steps = torch.zeros(2, dtype=torch.long)
        self.swing_clearance_stumbled = torch.zeros(2, dtype=torch.bool)
        self.footscanner_height_data = torch.full((2, 4), .2)  # old, pre-action clearance
        self.com_height = torch.full((2, 1), .1)  # stale height must be replaced
        self.episode_length_buf = torch.full((2,), 10)
        self.reset_terminated = torch.zeros(2, dtype=torch.bool)
        self.reset_time_outs = torch.zeros(2, dtype=torch.bool)
        self.reset_buf = torch.zeros(2, dtype=torch.bool)
        self.common_step_counter = 0
        self._sim_step_counter = 0
        self.observation_calls = 0
        self.reward_container = Reward(self)
        self.reward_container.step_up_guide = StepUpGuide(2, 'cpu', CFG)
        self.reward_container.foot_residual_orientation = FootResidualOrientation(2, 'cpu', self.dt, CFG)
        self.extras = {'observations': {}}
        self.sim = NS(has_gui=lambda: False, has_rtx_sensors=lambda: False, step=self.physics_step)
        self.scene = NS(has_rtx_sensors=lambda: False, write_data_to_sim=lambda: None, update=lambda dt: None)

    def physics_step(self, render=False):
        data = self._contact_sensor.data
        data.net_forces_w.zero_()
        if self._sim_step_counter == 1:
            data.net_forces_w[0, 3, 0] = -30.
        data.net_forces_w_history = data.net_forces_w_history.roll(1, dims=1)
        data.net_forces_w_history[:, 0] = data.net_forces_w
        self._robot.data.body_pos_w[..., 2] = .24 - .05*self._sim_step_counter

    def _pre_physics_step(self, action):
        pass

    def _apply_action(self):
        pass

    def _get_dones(self):
        return torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)

    def compute_reward(self):
        assert self.observation_calls == 0
        self.reward_container.update_swing_clearance_hold()
        self.rew_buf = self.reward_container._reward_contact_vel_rough()

    def compute_cost(self):
        self.cost_height = self.com_height.clone()
        self.cost_buf = torch.zeros(2, 6)

    def _get_observations(self):
        self.observation_calls += 1
        self._update_height_measurements()
        return {'policy': torch.zeros(2, 49)}

    def _post_physics_step(self):
        pass


class RewardTimingTests(unittest.TestCase):
    def test_actual_step_catches_first_substep_collision_and_current_landing(self):
        env = TimingEnv()
        # Old height .20 would suppress the 1cm landing gate to effectively zero.
        torch.testing.assert_close(env.reward_container._reward_contact_vel_rough(), torch.zeros(2))
        env.step(torch.zeros(2, 12))
        self.assertEqual(env.swing_clearance_hold_steps.tolist(), [50, 0])
        self.assertFalse(env._contact_sensor.data.net_forces_w_history.any())
        self.assertFalse(env.foot_force.any())  # current force, not the captured past impact
        torch.testing.assert_close(env.footscanner_height_data, torch.zeros(2, 4), atol=1e-7, rtol=0)
        torch.testing.assert_close(env.rew_buf, torch.full((2,), 1.5))
        torch.testing.assert_close(env.cost_height, torch.full((2, 1), .55))
        self.assertEqual(env.observation_calls, 1)

    def test_height_refresh_has_no_history_or_phase_side_effects(self):
        env = TimingEnv()
        height_obs = env._update_height_measurements()
        self.assertEqual(env.observation_calls, 0)
        self.assertEqual(env._sim_step_counter, 0)
        torch.testing.assert_close(env.footscanner_height_data, torch.full((2, 4), .2))
        torch.testing.assert_close(height_obs, torch.full((2, 4), .05))
        # Simulate a teleport/reset: a second refresh uses the new body and terrain.
        env._robot.data.body_pos_w[..., 2] = .54
        for foot in ('fl', 'fr', 'rl', 'rr'):
            getattr(env, '_foot_scanner_'+foot).data.ray_hits_w[..., 2] = .5
        env._update_height_measurements()
        torch.testing.assert_close(env.footscanner_height_data, torch.zeros(2, 4), atol=1e-7, rtol=0)

    def test_contact_refresh_uses_latest_sample_with_contact_history_preserved(self):
        env = TimingEnv()
        data = env._contact_sensor.data
        data.net_forces_w_history[:, -1, 3, 0] = -30.
        data.net_forces_w[:, 0, 2] = 50.
        data.net_forces_w_history[:, 0] = data.net_forces_w
        env._update_foot_contacts()
        torch.testing.assert_close(env.foot_force[:, 0], torch.zeros(2, 3))
        torch.testing.assert_close(env.foot_force[:, 1, 2], torch.full((2,), 50.))
        self.assertTrue(env.foot_contact_state[:, :2].all())
        torch.testing.assert_close(env.foot_contact_time[:, :2], torch.full((2, 2), .02))


if __name__ == '__main__':
    unittest.main()
