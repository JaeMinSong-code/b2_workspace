"""CPU regression of actual mode readiness/hold methods without launching Isaac."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch

SOURCE = Path(__file__).resolve().parents[2] / 'source/B2_Lab/B2_Lab/tasks/direct/b2_modes/b2_modes_env.py'
module = ast.parse(SOURCE.read_text())
cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == 'B2ModesEnv')
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('_readiness', '_advance_modes')]
namespace = {'torch': torch}
exec(compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), 'exec'), namespace)


class HoldFixture:
    _readiness = namespace['_readiness']
    _advance_modes = namespace['_advance_modes']
    STAND_UP, WALK, QUAD = 1, 2, 3
    def __init__(self):
        self.cfg = SimpleNamespace(stand_ready_upright=.9, stand_ready_height=.75,
            quad_ready_upright=.9, quad_height=.58, quad_ready_height_tolerance=.1,
            automatic_mode_cycle=False, training_profile='modes', quad_stop_time_s=1.)
        data = SimpleNamespace(root_pos_w=torch.tensor([[0., 0., .85]]),
                               projected_gravity_b=torch.tensor([[-1., 0., 0.]]))
        self._robot = SimpleNamespace(data=data)
        self._terrain = SimpleNamespace(env_origins=torch.zeros(1, 3))
        self.contact = torch.tensor([[False, False, True, True, False, False]])
        self._front_foot_contact_ids, self._rear_foot_contact_ids = [0, 1], [2, 3]
        self._feet_contact_ids, self._base_contact_ids = [0, 1, 2, 3], [4, 5]
        self.mode = torch.ones(1, dtype=torch.long)
        self._requested_mode = self.mode.clone()
        for name in ('_ready_steps', '_quad_ready_steps', '_hold_steps'):
            setattr(self, name, torch.zeros(1, dtype=torch.long))
        for name in ('_quad_achieved', '_stand_achieved', '_hold_pending', '_hold_only'):
            setattr(self, name, torch.zeros(1, dtype=torch.bool))
        self._mode_elapsed = torch.zeros(1)
        self._mode_time_left = torch.ones(1)*10
        self.pose_blend = torch.ones(1)
        self._ready_steps_required, self._hold_steps_required = 2, 250
        self.step_dt = .02
        self._stand_stats = {key:torch.zeros((), dtype=torch.long) for key in
                            ('successes', 'hold_evaluated', 'hold_passed')}
    def _contacts(self): return self.contact
    def _update_pose_blend(self): pass
    def _refresh_commands(self): pass
    def _enter_mode(self, mode, ids):
        assert len(ids) == 0, 'stationary hold must not switch modes'
    def step(self): self._advance_modes(torch.ones(1, dtype=torch.bool))
    def enter_hold(self):
        for _ in range(self._ready_steps_required): self.step()
        assert self._stand_achieved.all()


class HoldTests(unittest.TestCase):
    def test_one_rear_foot_does_not_establish_entry(self):
        env = HoldFixture()
        env.contact[:, 2] = False
        for _ in range(300): env.step()
        self.assertFalse(env._stand_achieved.any())
        self.assertTrue(env._readiness(holding=True)[0].all())

    def test_alternating_rear_support_passes_five_seconds(self):
        env = HoldFixture()
        env.enter_hold()
        for i in range(250):
            env.contact[:, 2:4] = False
            env.contact[:, 2 + i % 2] = True
            env.step()
        self.assertEqual(env._stand_stats['hold_passed'].item(), 1)
        self.assertEqual(env._stand_stats['hold_evaluated'].item(), 1)
        self.assertTrue(env.mode.eq(1).all())

    def test_invalid_support_or_pose_still_fails(self):
        for condition in ('airborne', 'front', 'body', 'calf', 'low', 'tilted'):
            with self.subTest(condition=condition):
                env = HoldFixture()
                env.enter_hold()
                if condition == 'airborne': env.contact[:, 2:4] = False
                elif condition in ('front', 'body', 'calf'):
                    env.contact[:, {'front':0, 'body':4, 'calf':5}[condition]] = True
                elif condition == 'low': env._robot.data.root_pos_w[:, 2] = .7
                else: env._robot.data.projected_gravity_b[:, 0] = -.8
                env.step()
                self.assertEqual(env._stand_stats['hold_evaluated'].item(), 1)
                self.assertEqual(env._stand_stats['hold_passed'].item(), 0)
                self.assertFalse(env._hold_pending.any())


if __name__ == '__main__': unittest.main()
