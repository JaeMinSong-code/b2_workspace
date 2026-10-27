"""CPU tests for recovery boundaries and one-shot episode accounting."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from types import ModuleType
import unittest
import torch

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "source/B2_Lab/B2_Lab/tasks/direct/b2_quadruped/logic.py"
spec = importlib.util.spec_from_file_location("quadruped_logic", path)
logic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logic)
package = ModuleType("quadruped_cpu")
package.__path__ = [str(path.parent)]
sys.modules["quadruped_cpu"] = package
from quadruped_cpu.fallen_states import load_fallen_states


class RecoveryTests(unittest.TestCase):
    def test_readiness_requires_all_feet_clean_body_and_low_speed(self):
        n = 7
        cfg = SimpleNamespace(recovery_ready_upright=.9, quad_height=.58, recovery_height_tolerance=.1,
                              recovery_linear_speed=.2, recovery_angular_speed=.5)
        gravity = torch.tensor([[0., 0., -1.]]).repeat(n, 1)
        height = torch.full((n,), .58)
        feet = torch.ones(n, 4, dtype=torch.bool)
        forbidden = torch.zeros(n, dtype=torch.bool)
        linear = torch.zeros(n)
        angular = torch.zeros(n)
        feet[1, 0] = False
        forbidden[2] = True
        gravity[3] = torch.tensor([0., 1., 0.])
        height[4] = .2
        linear[5] = .3
        angular[6] = .6
        self.assertEqual(logic.ready_mask(gravity, height, feet, forbidden, linear, angular, cfg).tolist(),
                         [True, False, False, False, False, False, False])

    def test_success_and_hold_are_one_shot_and_hold_loss_is_not_retried(self):
        steps = torch.zeros(2, dtype=torch.long)
        achieved = torch.zeros(2, dtype=torch.bool)
        hold = steps.clone()
        pending = achieved.clone()
        counts = torch.zeros(3, 2, dtype=torch.long)
        for step in range(15):
            ready = torch.tensor([True, step != 3])
            steps, achieved, hold, pending, success, passed, lost = logic.recovery_events(
                ready, steps, achieved, hold, pending, 3, 3)
            counts += torch.stack((success, passed, lost))
        self.assertEqual(counts.tolist(), [[1, 1], [1, 0], [0, 1]])

    def test_consecutive_readiness_resets_on_interruption(self):
        result = (torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.bool),
                  torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.bool))
        successes = []
        for ready in (True, True, False, True, True, True):
            out = logic.recovery_events(torch.tensor([ready]), *result, 3, 3)
            result = out[:4]
            successes.append(out[4].item())
        self.assertEqual(successes, [False, False, False, False, False, True])

    def test_fall_labels_use_measured_gravity_and_reject_normal_standing(self):
        g = torch.tensor([[0., 1., 0.], [0., -1., 0.], [0., 0., -1.], [0., 0., 1.], [0., 0., -1.]])
        self.assertEqual(logic.classify_falls(g, torch.tensor([.3, .3, .2, .3, .58])).tolist(), [0, 1, 2, 3, -1])

    def test_bank_rejects_action_or_joint_order_mismatch(self):
        n = 256
        root = torch.zeros(n, 13)
        root[:, 3] = 1
        actions = torch.randn(n, 12)
        reference = torch.tensor([0.] * 4 + [.7732] * 4 + [-1.5] * 4)
        bank = dict(version=1, source_profile="fall_recovery", root_state=root,
                    joint_pos=torch.zeros(n, 12), joint_vel=torch.zeros(n, 12), actions=actions,
                    joint_target=reference + .25 * actions, labels=torch.arange(n) % 4,
                    joint_names=[str(i) for i in range(12)], step_dt=.02,
                    quad_reference=reference, action_scale=.25)
        with tempfile.TemporaryDirectory() as temp:
            filename = Path(temp) / "bank.pt"
            torch.save(bank, filename)
            self.assertEqual(len(load_fallen_states(filename, bank["joint_names"], .02)["root_state"]), n)
            with self.assertRaisesRegex(ValueError, "joint order"):
                load_fallen_states(filename, list(reversed(bank["joint_names"])), .02)
            with self.assertRaisesRegex(ValueError, "action scale"):
                load_fallen_states(filename, action_scale=.5)
            bank["joint_target"][0, 0] += 1
            torch.save(bank, filename)
            with self.assertRaisesRegex(ValueError, "delayed targets"):
                load_fallen_states(filename)


if __name__ == "__main__":
    unittest.main()
