"""Check legacy and rough-terrain contact rewards without starting Isaac Sim."""

import ast
import importlib.util
from math import ceil, cos, sin, pi
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch


TASK = Path(__file__).resolve().parents[2] / "source/B2_Lab/B2_Lab/tasks/direct/b2_lab"
step_up_spec = importlib.util.spec_from_file_location('step_up', TASK / 'step_up.py')
step_up_module = importlib.util.module_from_spec(step_up_spec)
step_up_spec.loader.exec_module(step_up_module)
StepUpGuide = step_up_module.StepUpGuide
posture_spec = importlib.util.spec_from_file_location('terrain_posture', TASK / 'terrain_posture.py')
posture_module = importlib.util.module_from_spec(posture_spec)
posture_spec.loader.exec_module(posture_module)
FootResidualOrientation = posture_module.FootResidualOrientation


def quat_apply(q, v):
    cross = torch.cross(q[..., 1:], v, dim=-1)
    return v + 2 * (q[..., :1] * cross + torch.cross(q[..., 1:], cross, dim=-1))


namespace = dict(torch=torch, ceil=ceil, quat_apply=quat_apply)
for filename, class_name in [('b2quad_reward.py', 'B2quadReward'), ('b2_lab_env_cfg.py', 'rewards')]:
    tree = ast.parse((TASK / filename).read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == class_name)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), filename, 'exec'), namespace)
Reward = namespace['B2quadReward']
CFG = namespace['rewards']


class ContactLiftoffTests(unittest.TestCase):
    def setUp(self):
        self.cfg = NS(**{k: v for k, v in vars(CFG).items() if not k.startswith('_')})
        self.velocity = torch.zeros(2, 6, 3)
        self.feet = [4, 1, 5, 2]
        self.env = NS(
            cfg=NS(rewards=self.cfg, target_height=.55, gait_stance_fraction=.6,
                   commands=NS(zero_command_threshold=.05)),
            _robot=NS(data=NS(body_lin_vel_w=self.velocity, root_quat_w=torch.tensor([[1.,0.,0.,0.]]*2))),
            _feet_ids=self.feet, footscanner_height_data=torch.zeros(2,4),
            swing_clearance_hold_steps=torch.zeros(2, dtype=torch.long),
            swing_clearance_stumbled=torch.zeros(2, dtype=torch.bool),
            _feet_ids_contact=[1,3,0,5],
            _contact_sensor=NS(data=NS(net_forces_w=torch.zeros(2,6,3))),
            episode_length_buf=torch.full((2,),10), reset_buf=torch.zeros(2,dtype=torch.bool),
            _commands=torch.tensor([[.5,0.,0.],[.5,0.,0.]]), foot_indices=torch.full((2,4),.66),
            foot_force=torch.zeros(2,4,3), foot_contact_state=torch.zeros(2,4,dtype=torch.bool), dt=.02,
            com_height=torch.tensor([[.45], [.65]]),
        )
        self.reward = Reward(self.env)
        self.guide = FootResidualOrientation(2, 'cpu', .02, self.cfg)
        self.reward.foot_residual_orientation = self.guide

    def test_vertical_up_is_free_even_with_body_pitch_and_roll(self):
        self.velocity[:, self.feet, 2] = 1.
        for q in ([1.,0.,0.,0.], [cos(pi/6),sin(pi/6),0.,0.], [cos(pi/6),0.,sin(pi/6),0.]):
            self.env._robot.data.root_quat_w[:] = torch.tensor(q)
            torch.testing.assert_close(self.reward._reward_contact_vel(), torch.zeros(2))

    def test_merge_keeps_separate_worst_foot_aggregation(self):
        self.velocity[:, self.feet[0], 0] = 1.
        self.velocity[:, self.feet[1], 2] = -2.
        # Horizontal .25+.5=.75; downward .5+1=1.5, even on different feet.
        torch.testing.assert_close(self.reward._reward_contact_vel(), torch.full((2,),2.25))
        self.cfg.contact_vel_horizontal_weight = 2.
        self.cfg.contact_vel_vertical_weight = .5
        torch.testing.assert_close(self.reward._reward_contact_vel(), torch.full((2,),2.25))
        self.cfg.contact_vel_horizontal_weight = 0.
        torch.testing.assert_close(self.reward._reward_contact_vel(), torch.full((2,),.75))

    def test_independent_height_widths_and_collision_hold(self):
        self.env.footscanner_height_data.fill_(.04)
        self.velocity[:, self.feet, 0] = 1.
        self.velocity[:, self.feet, 2] = -1.
        self.env.swing_clearance_hold_steps[1] = 50
        expected = 1.5 * (torch.exp(torch.tensor(-16.)) + torch.exp(torch.tensor([-1.,-.16])))
        torch.testing.assert_close(self.reward._reward_contact_vel(), expected)

    def test_negative_clearance_keeps_full_horizontal_penalty(self):
        self.env.footscanner_height_data.fill_(-.15)
        self.velocity[:, self.feet, 0] = 1.
        torch.testing.assert_close(self.reward._reward_contact_vel(), torch.full((2,),1.5))

    def test_contact_ignores_nonfeet_and_stationary_feet(self):
        self.velocity[:,0] = torch.tensor([10.,10.,-10.])
        torch.testing.assert_close(self.reward._reward_contact_vel(), torch.zeros(2))

    def test_in_place_turn_contact_uses_xy_plus_z(self):
        self.env._commands[:] = torch.tensor([[0., 0., .5], [0., 0., -.5]])
        self.velocity[:, self.feet, :2] = torch.tensor([3., -4.])
        torch.testing.assert_close(self.reward._reward_contact_vel_rough(), torch.full((2,), 7.5))
        self.velocity[:, self.feet[1], 2] = -2.
        torch.testing.assert_close(self.reward._reward_contact_vel_rough(), torch.full((2,), 9.))
        torch.testing.assert_close(self.reward._reward_contact_vel_rough(), self.reward._reward_contact_vel())

    def test_ordinary_motion_and_standstill_use_z_only(self):
        self.velocity[:, self.feet, :2] = torch.tensor([3., -4.])
        for command in ([.5, 0., 0.], [.5, 0., .5], [0., .2, -.5], [0., 0., 0.],
                        [.06, 0., .5], [.04, .04, .5], [0., 0., .04]):
            with self.subTest(command=command):
                self.env._commands[:] = torch.tensor(command)
                self.velocity[..., 2] = 0.
                torch.testing.assert_close(self.reward._reward_contact_vel_rough(), torch.zeros(2))
                self.velocity[:, self.feet[1], 2] = -2.
                torch.testing.assert_close(self.reward._reward_contact_vel_rough(), torch.full((2,), 1.5))

    def test_turn_horizontal_gate_is_per_environment(self):
        self.env._commands[:] = torch.tensor([[0., 0., .5], [.5, 0., .5]])
        self.velocity[:, self.feet, :2] = torch.tensor([3., -4.])
        self.velocity[:, self.feet[1], 2] = -2.
        torch.testing.assert_close(self.reward._reward_contact_vel_rough(), torch.tensor([9., 1.5]))

    def test_turn_gate_matches_zero_command_threshold(self):
        self.velocity[:, self.feet, 0] = 1.
        for command, expected in [([0., 0., .05], 1.5), ([0., 0., -.05], 1.5),
                                  ([.05, 0., .5], 0.), ([0., .05, .5], 0.)]:
            self.env._commands[:] = torch.tensor(command)
            torch.testing.assert_close(self.reward._reward_contact_vel_rough(), torch.full((2,), expected))

    def test_support_height_difference_relaxes_all_contact_components(self):
        self.env._commands[:] = torch.tensor([[0., 0., .5], [0., 0., -.5]])
        support = torch.ones(2, 4, dtype=torch.bool)
        for height in (0., .01, .02, .05, .08, .12, .15):
            self.guide.update(torch.tensor([[0., height, 0., 0.]]).repeat(2, 1), support)
            weight = torch.exp(torch.tensor(-(max(height - .02, 0.) / .07)**2))
            for axis in range(3):
                self.velocity.zero_()
                self.velocity[:, self.feet, axis] = -2.
                torch.testing.assert_close(self.reward._reward_contact_vel_rough(),
                                           torch.full((2,), 3.) * weight)
            self.assertGreater(self.reward._reward_contact_vel_rough()[0].item(), 0.)

    def test_high_swing_feet_do_not_release_contact_or_base_height(self):
        self.guide.update(torch.tensor([[0., 0., .4, .8]]).repeat(2, 1),
                          torch.tensor([[True, True, False, False]]).repeat(2, 1))
        self.velocity[:, self.feet, 2] = -1.
        torch.testing.assert_close(self.reward._reward_contact_vel_rough(), self.reward._reward_contact_vel())
        torch.testing.assert_close(self.reward._reward_foot_residual_base_height(), self.reward._reward_base_height())

    def test_base_height_keeps_flat_target_and_relaxes_low_and_high_errors(self):
        for height in (0., .02, .08, .12, .15):
            self.guide.update(torch.tensor([[0., height, 0., 0.]]).repeat(2, 1),
                              torch.ones(2, 4, dtype=torch.bool))
            weight = torch.exp(torch.tensor(-(max(height - .02, 0.) / .07)**2))
            torch.testing.assert_close(self.reward._reward_foot_residual_base_height(),
                                       torch.full((2,), .01) * weight)
        self.env.com_height.fill_(.55)
        torch.testing.assert_close(self.reward._reward_foot_residual_base_height(), torch.zeros(2))

    def test_new_reward_widths_can_be_tuned_independently(self):
        self.guide.update(torch.tensor([[0., .12, 0., 0.]]).repeat(2, 1),
                          torch.ones(2, 4, dtype=torch.bool))
        self.velocity[:, self.feet, 2] = -1.
        original_base = self.reward._reward_foot_residual_base_height().clone()
        original_contact = self.reward._reward_contact_vel_rough().clone()
        self.cfg.contact_vel_rough_sigma = .035
        self.assertTrue((self.reward._reward_contact_vel_rough() < original_contact).all())
        torch.testing.assert_close(self.reward._reward_foot_residual_base_height(), original_base)
        self.cfg.foot_residual_base_height_sigma = .14
        self.assertTrue((self.reward._reward_foot_residual_base_height() > original_base).all())

    def test_residual_rewards_restore_after_contact_loss_and_partial_reset(self):
        self.guide.update(torch.tensor([[0., .15, 0., 0.]]).repeat(2, 1),
                          torch.ones(2, 4, dtype=torch.bool))
        self.velocity[:, self.feet, 2] = -1.
        before = self.reward._reward_contact_vel_rough().clone()
        self.guide.update(torch.zeros(2, 4), torch.zeros(2, 4, dtype=torch.bool))
        self.assertTrue((self.reward._reward_contact_vel_rough() > before).all())
        self.guide.reset(torch.tensor([0]))
        contact = self.reward._reward_contact_vel_rough()
        base = self.reward._reward_foot_residual_base_height()
        self.assertAlmostEqual(contact[0].item(), 1.5)
        self.assertLess(contact[1].item(), 1.5)
        self.assertAlmostEqual(base[0].item(), .01)
        self.assertLess(base[1].item(), .01)

    def test_rough_contact_matches_legacy_vertical_component_and_upward_is_free(self):
        self.cfg.contact_vel_horizontal_weight = 0.
        self.env.footscanner_height_data[:] = torch.tensor([[0., .01, .02, -.01]])
        self.velocity[:, self.feet, 2] = torch.tensor([-1., -2., 1., -3.])
        torch.testing.assert_close(self.reward._reward_contact_vel_rough(), self.reward._reward_contact_vel())
        self.velocity[:, self.feet, 2] = 1.
        torch.testing.assert_close(self.reward._reward_contact_vel_rough(), torch.zeros(2))

    def test_contact_reset_guards(self):
        self.velocity[:,self.feet,0] = 1.
        self.env.episode_length_buf[0] = 1
        self.env.reset_buf[1] = True
        torch.testing.assert_close(self.reward._reward_contact_vel(), torch.zeros(2))
        torch.testing.assert_close(self.reward._reward_contact_vel_rough(), torch.zeros(2))

    def test_renamed_hold_setting_still_maintains_global_height_gate(self):
        self.env._contact_sensor.data.net_forces_w[0,1,0] = -30.
        self.reward.accumulate_swing_clearance_contact()
        self.reward.update_swing_clearance_hold()
        self.assertEqual(self.env.swing_clearance_hold_steps.tolist(), [50,0])
        self.env._contact_sensor.data.net_forces_w.zero_()
        for _ in range(50):
            self.reward.accumulate_swing_clearance_contact()
            self.reward.update_swing_clearance_hold()
        self.assertEqual(self.env.swing_clearance_hold_steps.tolist(), [0,0])

    def test_pulse_in_any_substep_is_retained_once(self):
        force = self.env._contact_sensor.data.net_forces_w
        for collision_substep in range(4):
            self.env.swing_clearance_hold_steps.zero_()
            for substep in range(4):
                force.zero_()
                if substep == collision_substep:
                    force[0, 1, 0] = -30.
                self.reward.accumulate_swing_clearance_contact()
            self.reward.update_swing_clearance_hold()
            self.assertEqual(self.env.swing_clearance_hold_steps.tolist(), [50, 0])
            self.assertFalse(self.env.swing_clearance_stumbled.any())
            # Consumed pulse must not renew the timer on the following step.
            force.zero_()
            self.reward.accumulate_swing_clearance_contact()
            self.reward.update_swing_clearance_hold()
            self.assertEqual(self.env.swing_clearance_hold_steps.tolist(), [49, 0])

    def test_stale_cached_force_does_not_trigger(self):
        self.env.foot_force[..., 0] = 100.
        self.env.foot_contact_state[:] = True
        self.reward.accumulate_swing_clearance_contact()
        self.reward.update_swing_clearance_hold()
        self.assertEqual(self.env.swing_clearance_hold_steps.tolist(), [0, 0])

    def test_collision_condition_uses_same_sample_and_actual_foot(self):
        force = self.env._contact_sensor.data.net_forces_w
        for sample in ([.5, 0., 0.], [0., 0., 100.], [10., 0., 10.]):
            force[0, 1] = torch.tensor(sample)
            self.reward.accumulate_swing_clearance_contact()
        force.zero_()
        force[0, 2, 0] = 100.  # not a foot contact body
        self.reward.accumulate_swing_clearance_contact()
        self.assertFalse(self.env.swing_clearance_stumbled.any())
        force[0, 1] = torch.tensor([-30., 0., 0.])
        self.reward.accumulate_swing_clearance_contact()
        self.assertEqual(self.env.swing_clearance_stumbled.tolist(), [True, False])

    def test_reset_and_initial_steps_discard_collision(self):
        self.env.swing_clearance_stumbled[:] = True
        self.env.swing_clearance_hold_steps[:] = 25
        self.env.episode_length_buf[0] = 1
        self.env.reset_buf[1] = True
        self.reward.update_swing_clearance_hold()
        self.assertEqual(self.env.swing_clearance_hold_steps.tolist(), [0, 0])
        self.assertFalse(self.env.swing_clearance_stumbled.any())


    def test_removed_terms_are_not_registered(self):
        for name in ['swing_horizontal','swing_recovery','feet_stumble', 'liftoff_backward', 'contact_vel', 'turn_clearance']:
            self.assertFalse(hasattr(CFG.scales,name))
        self.assertFalse(hasattr(Reward,'update_swing_recovery'))
        self.assertFalse(hasattr(Reward,'_reward_swing_horizontal'))
        self.assertFalse(hasattr(Reward,'_reward_liftoff_backward'))
        self.assertFalse(hasattr(Reward,'_reward_turn_clearance'))


if __name__ == '__main__':
    unittest.main()
