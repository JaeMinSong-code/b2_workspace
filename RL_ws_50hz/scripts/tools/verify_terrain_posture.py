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

    def test_orientation_weights_and_free_stair_pitch(self):
        gravity = torch.tensor([[.3, .4, -.866], [.3, .4, -.866], [.6, 0., -.8]])
        cost = posture.terrain_orientation_cost(gravity, torch.tensor([True, False, False]),
                                               CFG.terrain_orientation_nonflat_roll_weight)
        torch.testing.assert_close(CFG.scales.terrain_orientation * cost, torch.tensor([-12.5, -1.6, 0.]))

    def test_configuration_keeps_other_rewards(self):
        for name in ("pitch_orientation", "roll_orientation", "orientation"):
            self.assertFalse(hasattr(CFG.scales, name))
        self.assertEqual(CFG.scales.com_shift, -1.)
        self.assertEqual(CFG.scales.contact_vel, -10.)
        self.assertEqual(CFG.scales.liftoff_backward, -20.)
        self.assertEqual(CFG.scales.ang_vel_xy, -20.)


class ComShiftTests(unittest.TestCase):
    def setUp(self):
        self.cfg = NS(**{k: v for k, v in vars(CFG).items() if not k.startswith('_')})
        self.masses = torch.tensor([[1., 3.], [3., 1.]])
        self.guide = posture.ComShiftGuide(self.masses, .02, self.cfg)
        xy = torch.tensor([[-.5, -.5], [-.5, .5], [.5, -.5], [.5, .5]])
        self.hits = torch.cat((xy, .3*xy[:, :1]), dim=1).repeat(2, 1, 1)
        self.feet = torch.tensor([[[-.4, -.2, 0.], [-.4, .2, 0.], [.4, -.2, .3], [.4, .2, .3]]]*2)
        self.forces = torch.zeros(2, 4, 3)
        self.forces[..., 2] = 50.
        self.coms = torch.zeros(2, 2, 3)
        self.commands = torch.tensor([[.5, 0.], [.5, 0.]])
        self.stairs = torch.ones(2, dtype=torch.bool)
        self.valid = torch.ones(2, dtype=torch.bool)

    def update(self):
        self.guide.update(self.coms, self.feet, self.forces, self.hits, self.commands,
                          self.stairs, self.valid, .05)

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
        self.hits[..., 2] *= -1
        self.coms[..., 0] = -.03
        self.update()
        torch.testing.assert_close(self.guide.target_offset, torch.tensor([-.03, .03]))
        torch.testing.assert_close(self.guide.cost, torch.zeros(2))

    def test_sideways_and_cross_slope(self):
        self.hits[..., 2] = self.hits[..., 1] * .3
        self.commands[0] = torch.tensor([0., .5])
        self.update()
        torch.testing.assert_close(self.guide.target_offset, torch.tensor([.03, 0.]))
        self.assertEqual(self.guide.cost[1], 0.)

    def test_slope_ramp_and_cap(self):
        for slope, expected in [(0., 0.), (.05, 0.), (.175, .015), (.3, .03), (.8, .03)]:
            self.hits[..., 2] = self.hits[..., 0] * slope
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
        self.forces[:, :2, 2] = 0.
        self.update()
        expected = .4 * (1-exp(-.02/.1))
        torch.testing.assert_close(self.guide.support_center[:, 0], torch.full((2,), expected))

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

    def test_stop_flat_reset_and_missing_support_clear_state(self):
        for condition in ("stop", "flat", "reset", "support"):
            self.setUp()
            self.update()
            if condition == "stop":
                self.commands[0] = 0.
            elif condition == "flat":
                self.stairs[0] = False
            elif condition == "reset":
                self.valid[0] = False
            else:
                self.forces[0, :, 2] = 0.
            self.update()
            self.assertEqual(self.guide.initialized.tolist(), [False, True])
            self.assertEqual(self.guide.cost[0], 0.)
            torch.testing.assert_close(self.guide.support_center[0], torch.zeros(2))

    def test_invalid_scans_and_partial_finite_rays(self):
        self.update()
        self.hits[0] = torch.inf
        self.hits[1, 0] = torch.nan
        self.update()
        self.assertEqual(self.guide.initialized.tolist(), [False, True])
        self.assertEqual(self.guide.cost[0], 0.)
        torch.testing.assert_close(self.guide.target_offset[1], torch.tensor(.03))
        self.assertTrue(torch.isfinite(self.guide.cost).all())
        self.hits[1, :, 1] = 0.  # remaining rays are collinear
        self.update()
        self.assertFalse(self.guide.initialized.any())

    def test_fit_is_translation_invariant(self):
        self.hits += torch.tensor([120., -80., 30.])
        gradient, valid = posture.fit_terrain_gradient(self.hits)
        self.assertTrue(valid.all())
        torch.testing.assert_close(gradient, torch.tensor([[.3, 0.], [.3, 0.]]), atol=3e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
