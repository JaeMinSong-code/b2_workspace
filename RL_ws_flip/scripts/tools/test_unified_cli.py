"""CPU regression tests for profile isolation and merged export inference."""
import ast
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'rsl_rl'
sys.path.insert(0, str(SCRIPT))
from _support.biped import latest_checkpoint, BipedController
from _support.profiles import EXPERIMENTS, log_root
from _support.modes import configure_profile


class UnifiedTests(unittest.TestCase):
    def test_profile_paths_and_latest_model(self):
        self.assertEqual(len(set(log_root(p) for p in EXPERIMENTS)), len(EXPERIMENTS))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for run in ('2026-01-01', '2026-01-02', '2026-01-03'):
                (root / run).mkdir()
            for name in ('model_9.pt', 'model_100.pt', 'model_latest.pt'):
                (root / '2026-01-02' / name).touch()
            (root / '2026-01-01' / 'model_9999.pt').touch()
            self.assertEqual(latest_checkpoint(root), root / '2026-01-02/model_100.pt')
            with self.assertRaises(FileNotFoundError):
                latest_checkpoint(root / 'other_profile')

    def test_stand_hold_and_command_limits(self):
        cfg, agent = SimpleNamespace(), SimpleNamespace()
        configure_profile(cfg, agent, 'stand_hold')
        self.assertFalse(cfg.automatic_mode_cycle)
        self.assertFalse(cfg.command_resampling)
        self.assertEqual(agent.experiment_name, 'b2_stand_hold_multi_critic')
        ctrl = BipedController(SimpleNamespace(cmd_lin_vel_x=(-.3, .3), cmd_lin_vel_y=(-.2, .2), cmd_yaw=(-.3, .3)), 10, -10, 10)
        self.assertEqual(ctrl.command, [.3, -.2, .3])

    def test_both_deploy_encoders_match_training_inference(self):
        # Extract the pure module class, without launching Isaac or parsing CLI.
        import torch
        tree = ast.parse((SCRIPT / 'deploy.py').read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'B2DeploymentPolicy')
        actor = SimpleNamespace(actor=torch.nn.Linear(4 + 2 + 3, 12))
        aux = SimpleNamespace(velocity_estimator=torch.nn.Linear(8, 2), privileged_encoder=torch.nn.Linear(8, 3),
                              cenet_encoder=torch.nn.Linear(8, 5), cenet_mean_vel=torch.nn.Linear(5, 2), cenet_mean_latent=torch.nn.Linear(5, 3))
        history = torch.randn(7, 8)
        for encoder in ('history', 'cenet'):
            namespace = dict(torch=torch, copy=copy, args_cli=SimpleNamespace(encoder=encoder))
            exec(compile(ast.Module(body=[cls], type_ignores=[]), 'deploy_class', 'exec'), namespace)
            policy = namespace['B2DeploymentPolicy'](actor, aux, 4, 2)
            if encoder == 'history':
                vel, latent = aux.velocity_estimator(history), aux.privileged_encoder(history)
            else:
                hidden = aux.cenet_encoder(history)
                vel, latent = aux.cenet_mean_vel(hidden), aux.cenet_mean_latent(hidden)
            expected = actor.actor(torch.cat((history[:, -4:], vel, latent), dim=-1))
            torch.testing.assert_close(policy(history), expected)
            traced = torch.jit.trace(policy, history[:1])
            torch.testing.assert_close(traced(history), expected)


if __name__ == '__main__':
    unittest.main()
