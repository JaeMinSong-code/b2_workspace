"""CPU checks for phase rewards, old checkpoints and phase-aware expert routing."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/rsl_rl'))
sys.path.insert(0, str(ROOT / 'source/rsl_rl_multi_critic'))
spec = importlib.util.spec_from_file_location('gait', ROOT / 'source/B2_Lab/B2_Lab/tasks/direct/b2_biped_walk/gait.py')
gait = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gait)
from _support.gait_config import restore_gait
from _support.teachers import TeacherSet, BalancedReplay, build_actor, sha256
from _support.modes import initialize_biped_actor


class GaitTests(unittest.TestCase):
    def test_minimum_clearance_accepts_overshoot_but_rejects_drag_and_hops(self):
        active = torch.ones(5, dtype=torch.bool)
        target, swing = gait.reference(torch.full((5,), .25), active, height=.06)
        clearance = torch.tensor([[.06, 0.], [.12, 0.], [.03, 0.], [0., 0.], [.12, .06]])
        contact = torch.tensor([[False, True]] * 4 + [[False, False]])
        values = gait.scores(clearance, contact, contact.float()*500,
                             torch.zeros(5, 2, 2), torch.full((5,), 500.),
                             target, swing, active, height_mode='minimum')
        reward = values['gait_height']
        torch.testing.assert_close(reward[:2], torch.ones(2))
        self.assertGreater(reward[0], reward[2])
        self.assertGreater(reward[2], reward[3])
        self.assertLess(reward[4], reward[0])  # raising the stance foot is still wrong
        self.assertEqual(values['gait_flight'][-1].item(), 1.)
        # Stopping has no height reward even with clearance error.
        stopped = gait.scores(clearance, contact, contact.float()*500,
                               torch.zeros(5, 2, 2), torch.full((5,), 500.),
                               target, swing, ~active, height_mode='minimum')
        self.assertTrue(stopped['gait_height'].eq(0).all())

    def test_period_peak_alternation_and_double_support(self):
        phase = torch.tensor([0., .25, .5, .75, 1.])
        target, swing = gait.reference(phase, torch.ones(5, dtype=torch.bool))
        torch.testing.assert_close(target, torch.tensor([[0., 0.], [.12, 0.], [0., 0.], [0., .12], [0., 0.]]))
        self.assertFalse((swing.gt(0).sum(-1) > 1).any())
        phase = torch.arange(10000) / 10000
        target, _ = gait.reference(phase, torch.ones(10000, dtype=torch.bool))
        self.assertAlmostEqual(target.eq(0).all(-1).float().mean().item(), .1282, places=3)
        # 42 policy steps = .84 s; changing direction does not reset a cycle.
        end = (torch.tensor(.13) + 42 * .02 / .84) % 1
        self.assertAlmostEqual(end.item(), .13, places=6)

    def test_stop_yaw_and_rewards_reject_hop_drag_wrong_leg(self):
        commands = torch.tensor([[0., 0., 0.], [0., 0., .2], [0., 0., -.2], [.2, 0., 0.]])
        self.assertEqual(gait.motion_requested(commands, .05).tolist(), [False, True, True, True])
        self.assertTrue(gait.motion_requested(torch.tensor([[.05, 0., 0.], [0., 0., -.05]]), .01).all())
        active = torch.ones(5, dtype=torch.bool)
        target, swing = gait.reference(torch.full((5,), .25), active)
        clearance = torch.tensor([[.12, 0.], [0., 0.], [0., .12], [.12, .12], [.12, 0.]])
        contact = torch.tensor([[False, True], [True, True], [True, False], [False, False], [False, True]])
        force = contact.float() * 500
        velocity = torch.zeros(5, 2, 2)
        velocity[-1, 1, 0] = .5
        values = gait.scores(clearance, contact, force, velocity, torch.full((5,), 500.), target, swing, active)
        self.assertAlmostEqual(values['gait_height'][0].item(), 1.)
        self.assertTrue((values['gait_height'][1:4] < 0).all())
        self.assertEqual(values['gait_flight'].tolist(), [0., 0., 0., 1., 0.])
        self.assertEqual(values['gait_contact'][0].item(), 0.)
        self.assertLess(values['gait_contact'][2].item(), 0.)
        self.assertGreater(values['gait_swing_force'][1].item(), 0.)
        self.assertGreater(values['gait_stance_velocity'][-1].item(), 0.)
        stopped = torch.zeros(5, dtype=torch.bool)
        stopped_target, stopped_swing = gait.reference(torch.full((5,), .25), stopped)
        self.assertTrue(stopped_target.eq(0).all() and stopped_swing.eq(0).all())
        for value in gait.scores(clearance, contact, force, velocity, torch.full((5,), 500.),
                                 stopped_target, stopped_swing, stopped).values():
            self.assertTrue(value.eq(0).all())

    def test_legacy_and_new_checkpoint_contracts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model_0.pt'
            cfg = SimpleNamespace(gait_enabled=True, gait_period=.84, gait_height=.12,
                                  gait_bias_ratio=.2, gait_command_threshold=.05, gait_height_mode='minimum')
            torch.save({'model_state_dict': {'actor.0.weight': torch.zeros(4, 48)}}, path)
            restore_gait(cfg, path, 'biped')
            self.assertFalse(cfg.gait_enabled)
            self.assertEqual(cfg.observation_space, 48)
            torch.save({'model_state_dict': {'actor.0.weight': torch.zeros(4, 50)}}, path)
            with self.assertRaises(ValueError):
                restore_gait(cfg, path, 'biped')
            (Path(d) / 'params').mkdir()
            (Path(d) / 'params/env.yaml').write_text('gait_enabled: true\ngait_period: 0.84\ngait_height: 0.12\ngait_bias_ratio: 0.2\ngait_command_threshold: 0.05\n')
            restore_gait(cfg, path, 'biped')
            self.assertTrue(cfg.gait_enabled)
            self.assertEqual((cfg.observation_space, cfg.state_space), (50, 58))
            self.assertEqual(cfg.gait_height_mode, 'tracking')
            with (Path(d) / 'params/env.yaml').open('a') as f:
                f.write('gait_height_mode: minimum\n')
            restore_gait(cfg, path, 'biped')
            self.assertEqual(cfg.gait_height_mode, 'minimum')

    def test_clock_teacher_observation_mapping_and_replay(self):
        with tempfile.TemporaryDirectory() as d:
            entries = []
            for index, width in enumerate((52, 50, 52)):
                actor = build_actor([width, 12], 'elu')
                with torch.no_grad():
                    actor[0].weight.zero_()
                    actor[0].bias.zero_()
                    actor[0].weight[:, -2:] = torch.tensor([1., 2.])
                file = f'{index}.pt'
                torch.save(dict(dims=[width, 12], activation='elu', actor_state_dict=actor.state_dict()), Path(d) / file)
                entries.append(dict(file=file, sha256=sha256(Path(d) / file)))
            manifest = dict(teachers=entries, contract={'clip_actions': 100.}, gait={'gait_enabled': True})
            teachers = TeacherSet(d, manifest, 'cpu')
            obs = torch.zeros(3, 54)
            obs[:, 48:51] = torch.eye(3)
            obs[:, 51] = .4
            obs[:, 52:54] = torch.tensor([.6, -.8])
            expected = torch.tensor([.8, -1., 1.8])[:, None].expand(-1, 12)
            torch.testing.assert_close(teachers(obs), expected)
            replay = BalancedReplay('cpu', capacity=8, obs_width=54)
            replay.add(obs, expected)
            sample, labels, _ = replay.sample(2)
            self.assertEqual(sample.shape, (6, 54))
            torch.testing.assert_close(teachers(sample), labels)

    def test_actor_initialization_maps_clock_without_touching_critics(self):
        class Policy(torch.nn.Module):
            def __init__(self, width):
                super().__init__()
                self.actor = build_actor([width, 8, 12], 'elu')
                self.critic = torch.nn.Linear(width, 3)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model.pt'
            for source_width, width in ((48, 52), (50, 54), (50, 52)):
                source, target = Policy(source_width), Policy(width)
                critic = target.critic.weight.detach().clone()
                torch.save({'model_state_dict': source.state_dict()}, path)
                initialize_biped_actor(target, path)
                obs = torch.randn(4, width)
                features = obs[:, :48]
                if source_width == 50:
                    clock = obs[:, 52:54] if width == 54 else torch.zeros(4, 2)
                    features = torch.cat((features, clock), -1)
                torch.testing.assert_close(target.actor(obs), source.actor(features))
                torch.testing.assert_close(target.critic.weight, critic)


if __name__ == '__main__':
    unittest.main()
