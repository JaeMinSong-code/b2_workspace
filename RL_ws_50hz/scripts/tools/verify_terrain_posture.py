"""CPU checks for terrain posture rewards, without importing Isaac Sim."""

import ast
import importlib.util
from math import exp
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch


TASK = Path(__file__).resolve().parents[2] / "source/B2_Lab/B2_Lab/tasks/direct/b2_lab"
spec = importlib.util.spec_from_file_location("terrain_posture", TASK / "terrain_posture.py")
posture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(posture)
tree = ast.parse((TASK / "b2_lab_env_cfg.py").read_text())
cfg_node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "rewards")
namespace = {}
exec(compile(ast.Module(body=[cfg_node], type_ignores=[]), "reward_config", "exec"), namespace)
CFG = namespace["rewards"]
cost_cfg_node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "costs")
exec(compile(ast.Module(body=[cost_cfg_node], type_ignores=[]), "cost_config", "exec"), namespace)
COST_CFG = namespace["costs"]
cost_spec = importlib.util.spec_from_file_location("b2quad_cost", TASK / "b2quad_cost.py")
cost_module = importlib.util.module_from_spec(cost_spec)
cost_spec.loader.exec_module(cost_module)


def grid_config(names, proportions, rows=10, cols=20, curriculum=True):
    return NS(sub_terrains=dict(zip(names, [NS(proportion=p) for p in proportions])),
              num_rows=rows, num_cols=cols, curriculum=curriculum)


class TerrainPostureTests(unittest.TestCase):
    def test_training_columns_match_generator_boundaries(self):
        cfg = grid_config(["flat", "pyramid_stairs", "pyramid_stairs_inv"], [.2, .4, .4])
        grid = posture.terrain_kind_grid(cfg)
        np.testing.assert_array_equal(grid[:, :4], posture.FLAT)
        np.testing.assert_array_equal(grid[:, 4:], posture.STAIRS)
        cfg = grid_config(["flat", "boxes", "pyramid_stairs"], [2, 3, 5], cols=7)
        np.testing.assert_array_equal(posture.terrain_kind_grid(cfg)[0], [0, 0, 1, 1, 2, 2, 2])

    def test_play_rows_and_other_terrain(self):
        cfg = grid_config(["pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough",
                           "hf_pyramid_slope", "hf_pyramid_slope_inv", "flat"], [1]*7,
                          rows=7, cols=3, curriculum=False)
        grid = posture.terrain_kind_grid(cfg, by_row=True)
        np.testing.assert_array_equal(grid[:, 0], [2, 2, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(grid[:, 0], grid[:, 2])
        cfg.num_rows = 6
        with self.assertRaises(ValueError):
            posture.terrain_kind_grid(cfg, by_row=True)

    def test_random_layout_does_not_invent_labels(self):
        cfg = grid_config(["flat"], [1], curriculum=False)
        np.testing.assert_array_equal(posture.terrain_kind_grid(cfg), posture.FLAT)
        cfg = grid_config(["flat", "boxes"], [1, 1], curriculum=False)
        with self.assertRaises(ValueError):
            posture.terrain_kind_grid(cfg)

    def test_configuration_keeps_other_rewards(self):
        for name in ("pitch_orientation", "roll_orientation", "orientation", "terrain_orientation", "ang_vel_xy"):
            self.assertFalse(hasattr(CFG.scales, name))
        self.assertEqual(CFG.scales.foot_residual_orientation, -50.)
        self.assertEqual(CFG.scales.foot_residual_ang_vel_xy, -10.)
        self.assertEqual(CFG.scales.foot_residual_base_height, -20.)
        self.assertFalse(hasattr(CFG.scales, 'base_height'))
        self.assertEqual(CFG.scales.com_shift, -1.)
        self.assertEqual(CFG.scales.contact_vel_rough, -10.)
        self.assertEqual(CFG.scales.step_up_clearance, 1.)
        self.assertFalse(hasattr(CFG.scales, 'contact_vel'))
        self.assertFalse(hasattr(CFG.scales, 'liftoff_backward'))


class FootResidualOrientationTests(unittest.TestCase):
    def setUp(self):
        self.guide = posture.FootResidualOrientation(2, "cpu", .02, CFG)
        self.gravity = torch.tensor([[.3, .4, -.866]]).repeat(2, 1)

    def test_flat_support_ignores_high_swing_foot_and_rough_support_keeps_floors(self):
        self.guide.update(torch.tensor([[0., 0., .5, 1.], [0., 1., 2., 3.]]),
                          torch.tensor([[True, True, False, False], [True]*4]))
        cost = self.guide.cost(self.gravity)
        torch.testing.assert_close(cost, torch.tensor([.25, .2*.16 + .05*.09]))
        roll_only = self.gravity.clone()
        roll_only[:, 0] = 0.
        torch.testing.assert_close(self.guide.cost(roll_only), torch.tensor([.16, .2*.16]))

    def test_deadband_then_continuous_roll_and_pitch_relaxation(self):
        for height in (0., .01, .02, .07, .12, .22):
            self.guide.update(torch.tensor([[0., height, 0., 0.]]).repeat(2, 1),
                              torch.ones(2, 4, dtype=torch.bool))
            d = max(height - .02, 0.)
            roll_weight = .2 + .8*exp(-(d/.07)**2)
            pitch_weight = .05 + .95*exp(-(d/.0515)**2)
            torch.testing.assert_close(self.guide.cost(self.gravity),
                                       torch.full((2,), roll_weight*.16 + pitch_weight*.09))

    def test_twelve_cm_roll_and_pitch_penalties_relax_more_quickly(self):
        self.guide.update(torch.tensor([[0., .12, 0., 0.]]).repeat(2, 1),
                          torch.ones(2, 4, dtype=torch.bool))
        axis_gravity = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
        coefficients = CFG.scales.foot_residual_orientation * self.guide.cost(axis_gravity)
        self.assertAlmostEqual(coefficients[0].item(), -3.59, delta=.01)
        self.assertAlmostEqual(coefficients[1].item(), -15.20, delta=.01)

    def test_angular_velocity_uses_roll_x_pitch_y_and_ignores_yaw(self):
        self.guide.update(torch.tensor([[0., 0., 0., 0.], [0., .12, 0., 0.]]),
                          torch.ones(2, 4, dtype=torch.bool))
        velocity = torch.tensor([[2., 3., 100.], [2., 3., -100.]])
        roll_weight = .2 + .8*exp(-(.10/.07)**2)
        pitch_weight = .05 + .95*exp(-(.10/.0515)**2)
        expected = torch.tensor([13., roll_weight*4. + pitch_weight*9.])
        torch.testing.assert_close(self.guide.angular_velocity_cost(velocity), expected)
        velocity[:, 2] = 0.
        torch.testing.assert_close(self.guide.angular_velocity_cost(velocity), expected)
        self.guide.reset(torch.tensor([1]))
        torch.testing.assert_close(self.guide.angular_velocity_cost(velocity), torch.full((2,), 13.))

    def test_world_height_translation_does_not_change_cost(self):
        heights = torch.tensor([[0., .12, .3, .7]]).repeat(2, 1)
        support = torch.tensor([[True, True, False, False]]).repeat(2, 1)
        self.guide.update(heights, support)
        expected = self.guide.cost(self.gravity).clone()
        self.guide.update(heights + 50., support)
        torch.testing.assert_close(self.guide.cost(self.gravity), expected, atol=1e-6, rtol=1e-5)

    def test_missing_support_recovers_gradually_and_reset_is_per_env(self):
        self.guide.update(torch.tensor([[0., .22, 0., 0.]]).repeat(2, 1),
                          torch.ones(2, 4, dtype=torch.bool))
        before = self.guide.cost(self.gravity).clone()
        # One support and no support both lack enough height information.
        self.guide.update(torch.zeros(2, 4),
                          torch.tensor([[True, False, False, False], [False]*4]))
        self.assertTrue((self.guide.cost(self.gravity) > before).all())
        self.assertTrue((self.guide.cost(self.gravity) < .25).all())
        torch.testing.assert_close(self.guide.height_difference,
                                   torch.full((2,), .22*exp(-.02/.1)))
        self.guide.reset(torch.tensor([0]))
        self.assertEqual(self.guide.height_difference[0], 0.)
        self.assertGreater(self.guide.height_difference[1], 0.)
        for _ in range(100):
            self.guide.update(torch.zeros(2, 4), torch.zeros(2, 4, dtype=torch.bool))
        torch.testing.assert_close(self.guide.cost(self.gravity), torch.full((2,), .25))

    def test_invalid_foot_heights_do_not_corrupt_state(self):
        self.guide.update(torch.tensor([[0., .12, float('nan'), float('inf')],
                                       [0., float('nan'), float('inf'), float('-inf')]]),
                          torch.ones(2, 4, dtype=torch.bool))
        torch.testing.assert_close(self.guide.height_difference, torch.tensor([.12, 0.]))
        self.assertTrue(torch.isfinite(self.guide.cost(self.gravity)).all())

    def test_reward_uses_latest_positions_and_positive_vertical_support(self):
        reward_tree = ast.parse((TASK / "b2quad_reward.py").read_text())
        reward_cls = next(n for n in reward_tree.body if isinstance(n, ast.ClassDef))
        namespace = dict(torch=torch, quat_apply=lambda quat, vector: vector)
        exec(compile(ast.Module(body=[reward_cls], type_ignores=[]), "reward", "exec"), namespace)
        positions = torch.zeros(2, 4, 3)
        positions[:, 0, 0] = -.4
        positions[:, 1, 0] = .4
        positions[:, 1, 2] = .12
        positions[:, 2:, 2] = 1.  # elevated feet touching only vertical surfaces
        # Sensor IDs intentionally differ from foot body IDs.
        forces = torch.zeros(2, 4, 3)
        forces[:, [3, 0], 2] = 50.
        forces[:, [2, 1], 0] = 500.
        env = NS(num_envs=2, device="cpu", cfg=NS(commands=NS(zero_command_threshold=.05)),
                 _feet_ids=[0, 1, 2, 3], _feet_ids_contact=[3, 0, 2, 1],
                 foot_positions=torch.zeros_like(positions),  # stale pre-physics cache
                 _robot=NS(data=NS(body_pos_w=positions, body_com_pos_w=positions,
                                   root_quat_w=torch.zeros(2, 4), projected_gravity_b=self.gravity,
                                   root_ang_vel_b=torch.tensor([[2., 3., 100.]]).repeat(2, 1))),
                 _contact_sensor=NS(data=NS(net_forces_w=forces)),
                 _commands=torch.tensor([[.5, 0., 0.]]).repeat(2, 1),
                 episode_length_buf=torch.full((2,), 10),
                 reset_buf=torch.zeros(2, dtype=torch.bool))
        reward = namespace['B2quadReward'](env)
        reward.foot_residual_orientation = self.guide
        reward.com_shift_guide = posture.ComShiftGuide(torch.ones(2, 4), .02, CFG)
        reward.update_terrain_posture()
        torch.testing.assert_close(self.guide.height_difference, torch.full((2,), .12))
        torch.testing.assert_close(reward._reward_foot_residual_orientation(),
                                   torch.full((2,), (.2 + .8*exp(-(.10/.07)**2))*.16
                                              + (.05 + .95*exp(-(.10/.0515)**2))*.09))
        torch.testing.assert_close(reward._reward_foot_residual_ang_vel_xy(),
                                   torch.full((2,), (.2 + .8*exp(-(.10/.07)**2))*4.
                                              + (.05 + .95*exp(-(.10/.0515)**2))*9.))
        # The reward wrapper has neither a scanner nor terrain labels. Only the
        # current grounded feet determine the signed CoM target.
        torch.testing.assert_close(reward.com_shift_guide.target_offset,
                                   torch.full((2,), .03*(.12-.02)/(.15-.02)))


class GaitPatternFootResidualTests(unittest.TestCase):
    def make_cost(self, heights):
        num_envs = heights.shape[0]
        guide = posture.FootResidualOrientation(num_envs, "cpu", .02, CFG)
        forces = torch.zeros(num_envs, 3, 6, 3)
        foot_ids = [3, 0, 2, 1]
        forces[:, :, foot_ids, 2] = 10.
        env = NS(cfg=NS(rewards=CFG, costs=COST_CFG),
                 reward_container=NS(foot_residual_orientation=guide),
                 desired_contact_states=torch.tensor([[1., 0., 1., 0.]]).repeat(num_envs, 1),
                 _contact_sensor=NS(data=NS(net_forces_w_history=forces)),
                 _feet_ids_contact=foot_ids)
        guide.update(heights, forces[:, 0, foot_ids, 2] > 1.)
        return cost_module.B2quadCost(env), guide

    def test_deadband_then_exponential_gait_cost_relaxation_without_hard_cutoff(self):
        heights = torch.zeros(5, 4)
        heights[:, 1] = torch.tensor([0., .019, .02, .021, .15])
        cost, _ = self.make_cost(heights)
        torch.testing.assert_close(cost._cost_c5gait_pattern(), torch.full((5,), .5))
        expected = torch.tensor([.5, .5, .5, .5*exp(-(.001/.07)**2), .5*exp(-(.13/.07)**2)])
        residual = cost._cost_c5gait_pattern_foot_residual()
        torch.testing.assert_close(residual, expected)
        self.assertTrue((residual > 0.).all())
        self.assertGreater(residual[3], residual[4])

    def test_high_swing_feet_do_not_disable_gait_constraint(self):
        heights = torch.tensor([[0., 0., .5, 1.]])
        cost, guide = self.make_cost(heights)
        data = cost.env._contact_sensor.data
        data.net_forces_w_history[:, :, cost.env._feet_ids_contact[2:], 2] = 0.
        support = data.net_forces_w_history[:, 0, cost.env._feet_ids_contact, 2] > 1.
        guide.update(heights, support)
        torch.testing.assert_close(guide.height_difference, torch.zeros(1))
        torch.testing.assert_close(cost._cost_c5gait_pattern_foot_residual(),
                                   cost._cost_c5gait_pattern())
        self.assertGreater(cost._cost_c5gait_pattern_foot_residual().item(), 0.)

    def test_contact_loss_and_reset_share_orientation_height_state(self):
        cost, guide = self.make_cost(torch.tensor([[0., .15, 0., 0.]]))
        guide.update(torch.zeros(1, 4), torch.zeros(1, 4, dtype=torch.bool))
        expected = .5*exp(-((.15*exp(-.02/.1)-.02)/.07)**2)
        torch.testing.assert_close(cost._cost_c5gait_pattern_foot_residual(), torch.tensor([expected]))
        self.assertGreater(cost._cost_c5gait_pattern_foot_residual().item(), 0.)
        for _ in range(20):
            guide.update(torch.zeros(1, 4), torch.zeros(1, 4, dtype=torch.bool))
        torch.testing.assert_close(cost._cost_c5gait_pattern_foot_residual(), cost._cost_c5gait_pattern())
        guide.height_difference[:] = .15
        guide.reset(torch.tensor([0]))
        torch.testing.assert_close(cost._cost_c5gait_pattern_foot_residual(), cost._cost_c5gait_pattern())

    def test_new_gait_cost_replaces_the_fifth_cost_without_changing_dimensions(self):
        names = [name for name, value in vars(COST_CFG.scales).items()
                 if not name.startswith('_') and value != 0.]
        self.assertEqual(len(names), 6)
        self.assertEqual(names[4], 'c5gait_pattern_foot_residual')
        self.assertNotIn('c5gait_pattern', names)
        self.assertEqual(COST_CFG.scales.c5gait_pattern_foot_residual, 1.)


class ComShiftTests(unittest.TestCase):
    def setUp(self):
        self.cfg = NS(**{k: v for k, v in vars(CFG).items() if not k.startswith('_')})
        self.masses = torch.tensor([[1., 3.], [3., 1.]])
        self.guide = posture.ComShiftGuide(self.masses, .02, self.cfg)
        self.feet = torch.tensor([[[-.4, -.2, 0.], [-.4, .2, 0.], [.4, -.2, .3], [.4, .2, .3]]]*2)
        self.forces = torch.zeros(2, 4, 3)
        self.forces[..., 2] = 50.
        self.coms = torch.zeros(2, 2, 3)
        self.commands = torch.tensor([[.5, 0.], [.5, 0.]])
        self.valid = torch.ones(2, dtype=torch.bool)

    def update(self):
        self.guide.update(self.coms, self.feet, self.forces, self.commands, self.valid, .05)

    def test_mass_weighted_com_including_randomized_mass(self):
        self.coms[:, 1, 0] = .04
        self.update()
        torch.testing.assert_close(self.guide.cost[0], torch.tensor(0.))  # CoM .03
        expected = 1-exp(-(.01/.05)**2)  # CoM .01, target .03, deadband .01
        self.assertAlmostEqual(self.guide.cost[1].item(), expected, places=6)

    def test_uphill_downhill_and_reverse_direction(self):
        self.commands[1, 0] = -.5
        self.coms[..., 0] = .03  # Both should shift toward world +x (uphill).
        self.update()
        torch.testing.assert_close(self.guide.target_offset, torch.tensor([.03, -.03]))
        torch.testing.assert_close(self.guide.cost, torch.zeros(2))
        self.feet[..., 2] *= -1
        self.coms[..., 0] = -.03
        self.update()
        torch.testing.assert_close(self.guide.target_offset, torch.tensor([-.03, .03]))
        torch.testing.assert_close(self.guide.cost, torch.zeros(2))

    def test_sideways_height_difference_and_no_cross_direction_shift(self):
        self.feet[..., 2] = self.feet[..., 1] * .5
        self.commands[0] = torch.tensor([0., .5])
        self.update()
        torch.testing.assert_close(self.guide.target_offset, torch.tensor([.03, 0.]))
        self.assertEqual(self.guide.cost[1], 0.)

    def test_height_difference_ramp_and_cap(self):
        for height, expected in [(0., 0.), (.02, 0.), (.085, .015), (.15, .03), (.3, .03)]:
            self.feet[:, 2:, 2] = height
            self.update()
            torch.testing.assert_close(self.guide.target_offset, torch.full((2,), expected))

    def test_cost_prefers_target_and_ignores_lateral_displacement(self):
        self.coms[..., 0] = .03
        self.coms[..., 1] = 5.
        self.update()
        torch.testing.assert_close(self.guide.cost, torch.zeros(2))
        self.coms[..., 0] = -.03
        self.update()
        self.assertTrue((self.guide.cost > .5).all())
        self.assertTrue((self.guide.cost <= 1.).all())

    def test_only_positive_z_support_with_at_least_two_feet(self):
        self.forces[..., 2] = 0.
        self.forces[..., 0] = 500.
        self.forces[:, 0, 2] = 50.
        self.forces[:, 1, 2] = -50.
        self.update()
        self.assertFalse(self.guide.initialized.any())
        torch.testing.assert_close(self.guide.cost, torch.zeros(2))
        self.forces[:, 3, 2] = 50.  # diagonal support, mean xy = 0
        self.update()
        self.assertTrue(self.guide.initialized.all())
        torch.testing.assert_close(self.guide.support_center, torch.zeros(2, 2))

    def test_support_transition_is_smoothed(self):
        self.update()
        self.forces[:, [1, 3], 2] = 0.  # left supports still span front/rear
        self.update()
        expected = -.2 * (1-exp(-.02/.1))
        torch.testing.assert_close(self.guide.support_center[:, 1], torch.full((2,), expected))

    def test_partial_reset_and_reinitialization(self):
        self.update()
        self.guide.reset(torch.tensor([0]))
        self.assertEqual(self.guide.initialized.tolist(), [False, True])
        self.assertEqual(self.guide.cost[0], 0.)
        self.assertGreater(self.guide.cost[1], 0.)
        self.feet[0, :, 0] += 2.
        self.update()
        self.assertAlmostEqual(self.guide.support_center[0, 0].item(), 2.)
        self.assertEqual(self.guide.support_center[1, 0], 0.)

    def test_stop_reset_and_missing_support_clear_state(self):
        for condition in ("stop", "reset", "support"):
            self.setUp()
            self.update()
            if condition == "stop":
                self.commands[0] = 0.
            elif condition == "reset":
                self.valid[0] = False
            else:
                self.forces[0, :, 2] = 0.
            self.update()
            self.assertEqual(self.guide.initialized.tolist(), [False, True])
            self.assertEqual(self.guide.cost[0], 0.)
            torch.testing.assert_close(self.guide.support_center[0], torch.zeros(2))

    def test_flat_support_ignores_swing_foot_heights(self):
        self.feet[..., 2] = 0.
        self.feet[:, 1, 2] = .5
        self.forces[:, 1, 2] = 0.
        self.update()
        torch.testing.assert_close(self.guide.target_offset, torch.zeros(2))
        torch.testing.assert_close(self.guide.cost, torch.zeros(2))

    def test_same_height_rear_support_does_not_generate_backward_target(self):
        self.feet[:, :2, 2] = .15
        self.feet[:, 2:, 2] = 0.
        self.update()
        self.assertTrue((self.guide.target_offset < 0).all())
        self.forces[:, 2:, 2] = 0.  # front feet lose contact on the lower step
        self.update()
        self.assertFalse(self.guide.initialized.any())
        torch.testing.assert_close(self.guide.target_offset, torch.zeros(2))
        torch.testing.assert_close(self.guide.cost, torch.zeros(2))

    def test_nearly_lateral_pair_cannot_define_forward_height_difference(self):
        self.forces[:, [1, 2], 2] = 0.
        self.feet[:, 3, 0] = self.feet[:, 0, 0] + .01
        self.update()
        self.assertFalse(self.guide.initialized.any())
        torch.testing.assert_close(self.guide.cost, torch.zeros(2))

    def test_invalid_foot_positions_and_partial_support(self):
        self.update()
        self.feet[0] = torch.inf
        self.feet[1, 0] = torch.nan
        self.update()
        self.assertEqual(self.guide.initialized.tolist(), [False, True])
        self.assertEqual(self.guide.cost[0], 0.)
        torch.testing.assert_close(self.guide.target_offset[1], torch.tensor(.03))
        self.assertTrue(torch.isfinite(self.guide.cost).all())

    def test_height_direction_and_cost_are_translation_invariant(self):
        self.coms[..., 0] = .03
        self.update()
        expected_target = self.guide.target_offset.clone()
        expected_cost = self.guide.cost.clone()
        shift = torch.tensor([120., -80., 30.])
        self.feet += shift
        self.coms += shift
        self.guide.reset(torch.tensor([0, 1]))
        self.update()
        torch.testing.assert_close(self.guide.target_offset, expected_target)
        torch.testing.assert_close(self.guide.cost, expected_cost, atol=1e-7, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
