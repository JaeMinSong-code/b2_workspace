"""Test merged contact/liftoff rewards without starting Isaac Sim."""

import ast
from math import ceil, cos, sin, pi
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch


TASK = Path(__file__).resolve().parents[2] / "source/B2_Lab/B2_Lab/tasks/direct/b2_lab"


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
            cfg=NS(rewards=self.cfg, gait_stance_fraction=.6, commands=NS(zero_command_threshold=.05)),
            _robot=NS(data=NS(body_lin_vel_w=self.velocity, root_quat_w=torch.tensor([[1.,0.,0.,0.]]*2))),
            _feet_ids=self.feet, footscanner_height_data=torch.zeros(2,4),
            swing_clearance_hold_steps=torch.zeros(2, dtype=torch.long),
            swing_clearance_stumbled=torch.zeros(2, dtype=torch.bool),
            _feet_ids_contact=[1,3,0,5],
            _contact_sensor=NS(data=NS(net_forces_w=torch.zeros(2,6,3))),
            episode_length_buf=torch.full((2,),10), reset_buf=torch.zeros(2,dtype=torch.bool),
            _commands=torch.tensor([[.5,0.,0.],[.5,0.,0.]]), foot_indices=torch.full((2,4),.66),
            foot_force=torch.zeros(2,4,3), foot_contact_state=torch.zeros(2,4,dtype=torch.bool), dt=.02,
        )
        self.reward = Reward(self.env)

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

    def test_backward_is_better_than_stationary_or_forward(self):
        losses = []
        for vx in [-.15,0.,.15]:
            self.velocity[:,self.feet,0] = vx
            losses.append(self.reward._reward_liftoff_backward().clone())
        torch.testing.assert_close(losses[0], torch.zeros(2), atol=1e-7, rtol=0)
        self.assertTrue((losses[0] < losses[1]).all())
        self.assertTrue((losses[1] < losses[2]).all())

    def test_reference_follows_reverse_sideways_and_yawed_command(self):
        cases = [([-0.5,0.,0.], [1.,0.,0.,0.], [.15,0.]),
                 ([0.,.5,0.], [1.,0.,0.,0.], [0.,-.15]),
                 ([.5,0.,0.], [cos(pi/4),0.,0.,sin(pi/4)], [0.,-.15])]
        for command, quaternion, expected_velocity in cases:
            self.env._commands[:] = torch.tensor(command)
            self.env._robot.data.root_quat_w[:] = torch.tensor(quaternion)
            self.velocity[:,self.feet,:2] = torch.tensor(expected_velocity)
            torch.testing.assert_close(self.reward._reward_liftoff_backward(), torch.zeros(2), atol=1e-6, rtol=0)

    def test_no_liftoff_cost_during_stance_forward_swing_or_landing(self):
        self.velocity[:,self.feet,0] = .8
        for phase in [.0,.3,.59,.6,.72,.8,.95]:
            self.env.foot_indices.fill_(phase)
            torch.testing.assert_close(self.reward._reward_liftoff_backward(), torch.zeros(2), atol=1e-7, rtol=0)

    def test_gate_uses_phase_not_actual_vertical_velocity_or_contact(self):
        self.env.foot_contact_state[:] = True
        stopped = self.reward._reward_liftoff_backward().clone()
        self.assertTrue((stopped > 0).all())
        self.velocity[:,self.feet,2] = 1.
        torch.testing.assert_close(self.reward._reward_liftoff_backward(), stopped)

    def test_zero_translation_and_reset_guards(self):
        self.env._commands[:] = torch.tensor([0.,0.,.5])
        torch.testing.assert_close(self.reward._reward_liftoff_backward(), torch.zeros(2))
        self.env._commands[:,0] = .5
        self.velocity[:,self.feet,0] = 1.
        self.env.episode_length_buf[0] = 1
        self.env.reset_buf[1] = True
        torch.testing.assert_close(self.reward._reward_contact_vel(), torch.zeros(2))
        torch.testing.assert_close(self.reward._reward_liftoff_backward(), torch.zeros(2))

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

    def test_combined_cost_prefers_backward_motion_at_liftoff_peak(self):
        losses = []
        for vx in [0.,-.15]:
            self.velocity[:,self.feet,0] = vx
            losses.append(-CFG.scales.contact_vel * self.reward._reward_contact_vel()
                          -CFG.scales.liftoff_backward * self.reward._reward_liftoff_backward())
        self.assertTrue((losses[1] < losses[0]).all())

    def test_removed_terms_are_not_registered(self):
        for name in ['swing_horizontal','swing_recovery','feet_stumble']:
            self.assertFalse(hasattr(CFG.scales,name))
        self.assertFalse(hasattr(Reward,'update_swing_recovery'))
        self.assertFalse(hasattr(Reward,'_reward_swing_horizontal'))


if __name__ == '__main__':
    unittest.main()
