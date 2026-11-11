"""CPU checks for stop, in-place yaw and ordinary command sampling."""

import ast
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

from verify_contact_liftoff import CFG, TASK


def torch_rand_float(low, high, shape, device):
    return low + (high-low)*torch.rand(shape, device=device)


tree = ast.parse((TASK / 'b2_lab_env.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'B2LabEnv')
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
           and n.name in {'_resample_commands', '_step_contact_targets'}]
partial = ast.ClassDef(name='CommandMethods', bases=[], keywords=[], body=methods, decorator_list=[])
cfg_tree = ast.parse((TASK / 'b2_lab_env_cfg.py').read_text())
command_cfg = next(n for n in ast.walk(cfg_tree) if isinstance(n, ast.ClassDef) and n.name == 'commands')
namespace = dict(torch=torch, np=np, torch_rand_float=torch_rand_float)
exec(compile(ast.fix_missing_locations(ast.Module(body=[partial, command_cfg], type_ignores=[])),
             'command_sampling', 'exec'), namespace)


class CommandEnv(namespace['CommandMethods']):
    def __init__(self, count):
        command_cfg = namespace['commands']
        self.cfg = NS(commands=NS(**{k: v for k, v in vars(command_cfg).items() if not k.startswith('_')}),
                      rewards=CFG, gait_frequency_hz=1.4, gait_stance_fraction=.6)
        self.command_ranges = {k: list(v) for k, v in vars(command_cfg.ranges).items() if not k.startswith('_')}
        self._commands = torch.full((count, 3), 99.)
        self._heading_cmd = torch.zeros(count)
        self.device = 'cpu'
        self.num_envs = count
        self.dt = .02
        self.gait_indices = torch.zeros(count)
        self.zero_hold_state = torch.zeros(count, 4, dtype=torch.bool)
        self.clock_inputs = torch.zeros(count, 4)

    def sample_all(self):
        self._resample_commands(torch.arange(self.num_envs))


class CommandSamplingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_default_mix_and_turn_yaw_bounds(self):
        env = CommandEnv(100000)
        env.sample_all()
        stop = (env._commands == 0.).all(1)
        turn = (env._commands[:, :2] == 0.).all(1) & ~stop
        mixed = ~stop & ~turn
        for mask, probability in [(stop, .05), (turn, .20), (mixed, .75)]:
            self.assertAlmostEqual(mask.float().mean().item(), probability, delta=.005)
        yaw = env._commands[turn, 2]
        self.assertTrue((yaw.abs() >= .05).all())
        self.assertTrue((yaw.abs() <= .5).all())
        self.assertAlmostEqual((yaw > 0.).float().mean().item(), .5, delta=.02)
        self.assertTrue((env._commands[:, 0].abs() <= 1.).all())
        self.assertTrue((env._commands[:, 1].abs() <= .5).all())
        self.assertTrue((env._commands[~stop].abs() >= .05).any(dim=1).all())

    def test_pure_turns_keep_gait_running_instead_of_zero_hold(self):
        env = CommandEnv(32)
        env.cfg.commands.zero_command_probability = 0.
        env.cfg.commands.in_place_turn_probability = 1.
        env.sample_all()
        env._step_contact_targets()
        self.assertFalse(env.zero_command.any())
        self.assertFalse(env.zero_hold_state.any())
        torch.testing.assert_close(env.gait_indices, torch.full((32,), .028))

    def test_all_stop_and_all_turn_categories(self):
        env = CommandEnv(100)
        env.cfg.commands.zero_command_probability = 1.
        env.cfg.commands.in_place_turn_probability = 0.
        env.sample_all()
        torch.testing.assert_close(env._commands, torch.zeros(100, 3))
        env.cfg.commands.zero_command_probability = 0.
        env.cfg.commands.in_place_turn_probability = 1.
        env.sample_all()
        self.assertTrue((env._commands[:, :2] == 0.).all())
        self.assertTrue((env._commands[:, 2].abs() >= .05).all())

    def test_disabling_turn_sampling_preserves_ordinary_commands(self):
        env = CommandEnv(10000)
        env.cfg.commands.in_place_turn_probability = 0.
        env.sample_all()
        stop = (env._commands == 0.).all(1)
        self.assertFalse((env._commands[~stop, :2] == 0.).all(1).any())
        self.assertAlmostEqual(stop.float().mean().item(), .05, delta=.01)

    def test_partial_reset_changes_only_requested_envs(self):
        env = CommandEnv(10)
        env.cfg.commands.zero_command_probability = 0.
        env.cfg.commands.in_place_turn_probability = 1.
        selected = torch.tensor([7, 1, 9])
        env._resample_commands(selected)
        untouched = torch.tensor([0, 2, 3, 4, 5, 6, 8])
        torch.testing.assert_close(env._commands[untouched], torch.full((7, 3), 99.))
        self.assertTrue((env._commands[selected, :2] == 0.).all())
        self.assertTrue((env._commands[selected, 2].abs() >= .05).all())

    def test_empty_subset_does_not_change_commands(self):
        env = CommandEnv(10)
        env._resample_commands(torch.empty(0, dtype=torch.long))
        torch.testing.assert_close(env._commands, torch.full((10, 3), 99.))

    def test_one_sided_yaw_ranges_keep_their_bounds(self):
        for low, high in [(0.1, .5), (-.5, -.1), (-.01, .4), (-.4, .01)]:
            with self.subTest(low=low, high=high):
                env = CommandEnv(1000)
                env.cfg.commands.zero_command_probability = 0.
                env.cfg.commands.in_place_turn_probability = 1.
                env.command_ranges['ang_vel_yaw'] = [low, high]
                env.sample_all()
                yaw = env._commands[:, 2]
                self.assertTrue(((yaw >= low) & (yaw <= high)).all())
                self.assertTrue((yaw.abs() >= .05).all())
                self.assertTrue((env._commands[:, :2] == 0.).all())

    def test_invalid_probabilities_and_unusable_turn_range_are_rejected(self):
        for stop, turn in [(-.1, .2), (.05, -.2), (.9, .2)]:
            env = CommandEnv(10)
            env.cfg.commands.zero_command_probability = stop
            env.cfg.commands.in_place_turn_probability = turn
            with self.assertRaises(ValueError):
                env.sample_all()
        env = CommandEnv(10)
        env.command_ranges['ang_vel_yaw'] = [-.01, .01]
        with self.assertRaises(ValueError):
            env.sample_all()

    def test_heading_mode_keeps_existing_heading_sampler(self):
        env = CommandEnv(10000)
        env.cfg.commands.heading_command = True
        env._commands[:, 2] = 0.
        env.sample_all()
        stop = (env._commands == 0.).all(1)
        self.assertAlmostEqual(stop.float().mean().item(), .05, delta=.01)
        self.assertFalse((env._commands[~stop, :2] == 0.).all(1).any())
        self.assertTrue((env._heading_cmd.abs() <= 3.14).all())


if __name__ == '__main__':
    unittest.main()
