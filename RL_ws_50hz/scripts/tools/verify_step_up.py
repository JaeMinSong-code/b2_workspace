"""CPU tests of blocked-foot detection and bounded next-swing clearance rewards."""

from math import cos, sin, pi
from types import SimpleNamespace as NS
import unittest

import torch

from verify_contact_liftoff import CFG, Reward, StepUpGuide


class StepUpTests(unittest.TestCase):
    def setUp(self):
        self.cfg = NS(**{k: v for k, v in vars(CFG).items() if not k.startswith('_')})
        self.guide = StepUpGuide(2, 'cpu', self.cfg)
        self.pos = torch.zeros(2, 4, 3)
        self.pos[..., 2] = .035
        self.pos[..., :2] = torch.tensor([[.4, .2], [.4, -.2], [-.4, .2], [-.4, -.2]])
        self.vel = torch.zeros_like(self.pos)
        self.forces = torch.zeros_like(self.pos)
        self.commands = torch.tensor([[.5, 0.], [.5, 0.]])
        self.swing = torch.tensor([[True, False, False, True]]).repeat(2, 1)
        self.valid = torch.ones(2, dtype=torch.bool)
        self.support_for_swing()

    def support_for_swing(self):
        self.forces.zero_()
        self.forces[..., 2] = torch.where(self.swing, 0., 100.)

    def sample(self, steps=1):
        for _ in range(steps):
            self.guide.accumulate(self.pos, self.vel, self.forces, self.commands,
                                  self.swing, self.valid, .005, .05)

    def block(self, height=.06):
        self.sample()
        self.pos[:, 0, 2] += height
        self.forces[:, 0, 0] = -30.
        self.sample(6)
        self.assertTrue((self.guide.pending_time > 0).all())

    def next_swing(self):
        self.swing = ~self.swing
        self.support_for_swing()
        self.sample()

    def test_force_direction_stall_phase_and_duration_are_all_required(self):
        cases = ('small', 'vertical', 'forward_force', 'side_force', 'fast', 'stance')
        for case in cases:
            with self.subTest(case=case):
                self.setUp()
                self.forces[:, 0, 0] = -30.
                if case == 'small':
                    self.forces[:, 0, 0] = -10.
                elif case == 'vertical':
                    self.forces[:, 0, 2] = 100.
                elif case == 'forward_force':
                    self.forces[:, 0, 0] = 30.
                elif case == 'side_force':
                    self.forces[:, 0, :2] = torch.tensor([0., 30.])
                elif case == 'fast':
                    self.vel[:, 0, 0] = .2
                else:
                    self.swing[:] = False
                self.sample(10)
                self.assertFalse(self.guide.sources.any())
        self.setUp()
        self.forces[:, 0, 0] = -30.
        self.sample(5)
        self.assertFalse(self.guide.sources.any())
        self.forces[:, 0, 0] = 0.
        self.sample()  # a gap resets the consecutive-contact duration
        self.forces[:, 0, 0] = -30.
        self.sample(5)
        self.assertFalse(self.guide.sources.any())
        self.sample()
        self.assertTrue(self.guide.sources[:, 0].all())

    def test_next_pair_uses_failed_peak_plus_margin_and_bonus_is_bounded(self):
        self.block()
        self.pos[:, 3, 2] += .2  # partner already in swing cannot claim the target
        self.sample()
        torch.testing.assert_close(self.guide.consume_bonus(self.valid), torch.zeros(2))
        self.next_swing()
        torch.testing.assert_close(self.guide.target[:, 1:3], torch.full((2, 2), .10))
        self.assertFalse(self.guide.sources.any())
        total = torch.zeros(2)
        for height in (.025, .05, .10, .20, .05, .20):
            self.pos[:, 1:3, 2] = .035 + height
            self.sample()
            bonus = self.guide.consume_bonus(self.valid)
            if height < .06:
                torch.testing.assert_close(bonus, torch.zeros(2))
            total += bonus
        torch.testing.assert_close(total, torch.ones(2))
        self.sample(10)  # holding or re-lifting cannot repeatedly collect it
        torch.testing.assert_close(self.guide.consume_bonus(self.valid), torch.zeros(2))

    def test_failed_peak_continues_updating_until_the_next_swing(self):
        self.block(.03)
        self.pos[:, 0, 2] = .035 + .12
        self.sample()
        self.next_swing()
        torch.testing.assert_close(self.guide.target[:, 1:3], torch.full((2, 2), .16))

    def test_height_cap_world_translation_and_no_reward_without_a_block(self):
        self.pos[..., 2] += 30.
        self.block(.24)
        self.next_swing()
        torch.testing.assert_close(self.guide.target[:, 1:3], torch.full((2, 2), .25))
        self.setUp()
        self.block(.30)  # no feasible higher target remains beyond the height cap
        self.next_swing()
        self.assertFalse((self.guide.target > 0).any())
        self.setUp()
        self.sample()
        self.next_swing()
        self.pos[:, 1:3, 2] += .25
        self.sample()
        torch.testing.assert_close(self.guide.consume_bonus(self.valid), torch.zeros(2))

    def test_stop_reverse_reset_and_expiry_clear_targets(self):
        for reason in ('stop', 'reverse', 'reset', 'expiry'):
            with self.subTest(reason=reason):
                self.setUp()
                self.block()
                if reason == 'stop':
                    self.commands.zero_()
                elif reason == 'reverse':
                    self.commands *= -1.
                elif reason == 'reset':
                    self.valid[:] = False
                else:
                    self.forces[:, 0, 0] = 0.
                    self.sample(301)
                self.sample()
                self.next_swing()
                self.assertFalse((self.guide.target > 0).any())

    def test_partial_reset_and_airborne_body_do_not_pay_a_bonus(self):
        self.block()
        self.guide.reset(torch.tensor([0]))
        self.next_swing()
        self.assertFalse((self.guide.target[0] > 0).any())
        self.assertTrue((self.guide.target[1] > 0).any())
        self.forces.zero_()  # all feet airborne is not a foot-clearance achievement
        self.pos[:, 1:3, 2] += .2
        self.sample()
        torch.testing.assert_close(self.guide.consume_bonus(self.valid), torch.zeros(2))

    def test_horizontal_force_detector_follows_reverse_and_sideways_commands(self):
        for direction in ((-1., 0.), (0., 1.)):
            self.setUp()
            self.commands[:] = torch.tensor(direction)*.5
            self.forces[:, 0, :2] = -torch.tensor(direction)*30.
            self.sample(6)
            self.assertTrue(self.guide.sources[:, 0].all())

    def test_zero_translation_cannot_arm_a_target(self):
        self.commands.zero_()
        self.forces[:, 0, 0] = -30.
        self.sample(10)
        self.assertFalse(self.guide.sources.any())
        self.assertFalse((self.guide.pending_time > 0).any())

    def test_reward_wrapper_uses_actual_body_ids_current_forces_and_world_yaw(self):
        body_ids, contact_ids = [4, 1, 5, 2], [1, 3, 0, 5]
        pos = torch.zeros(2, 6, 3)
        pos[..., 2] = .035
        forces = torch.zeros_like(pos)
        forces[:, contact_ids, 2] = torch.where(self.swing, 0., 100.)
        forces[:, contact_ids[0]] = torch.tensor([0., -30., 0.])
        env = NS(cfg=NS(commands=NS(zero_command_threshold=.05)), _feet_ids=body_ids,
                 _feet_ids_contact=contact_ids, physics_dt=.005, dt=.02,
                 _commands=torch.tensor([[0., 0., .5]]).repeat(2, 1),
                 desired_contact_states=(~self.swing).float(),
                 episode_length_buf=torch.full((2,), 10), reset_buf=~self.valid,
                 _robot=NS(data=NS(body_pos_w=pos, body_lin_vel_w=torch.zeros_like(pos),
                                   root_pos_w=torch.zeros(2, 3),
                                   root_quat_w=torch.tensor([[cos(pi/4), 0., 0., sin(pi/4)]]).repeat(2, 1))),
                 _contact_sensor=NS(data=NS(net_forces_w=forces)))
        reward = Reward(env)
        reward.step_up_guide = self.guide
        for _ in range(10):
            reward.accumulate_step_up_contact()
        self.assertFalse(self.guide.sources.any())  # Pure yaw cannot trigger step-up.
        env._commands[:, 0] = .5
        for _ in range(4):
            reward.accumulate_step_up_contact()
        torch.testing.assert_close(reward._reward_step_up_clearance(), torch.zeros(2))
        self.assertFalse(self.guide.sources.any())
        for _ in range(2):
            reward.accumulate_step_up_contact()
        self.assertTrue(self.guide.sources[:, 0].all())
        env._commands[:, 2] *= -1.
        reward.accumulate_step_up_contact()
        self.assertTrue(self.guide.sources[:, 0].all())  # Yaw no longer changes the detector.
        self.guide.bonus[:] = 1.
        # The env later multiplies reward scale by dt: one event pays scale * 1.
        torch.testing.assert_close(reward._reward_step_up_clearance() * env.dt, torch.ones(2))
        torch.testing.assert_close(reward._reward_step_up_clearance(), torch.zeros(2))


if __name__ == '__main__':
    unittest.main()
