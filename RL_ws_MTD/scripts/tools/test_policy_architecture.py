"""CPU checks for CENet/history selection, training and checkpoint compatibility."""

from copy import deepcopy
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rsl_rl"))
from policy_architecture import configure_policy_architecture
from test_history_scan import make_runner, update


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_selection_changes_only_architecture_fields(self):
        env = SimpleNamespace(num_proprio=49, num_vel_latent=3, num_priv_encoder_latent=32,
                              num_cenet_latent=16, num_actor_obs=84,
                              rewards={"terrain_orientation_use_scan_gate": True},
                              costs={"c1com_height": 1.0}, terrain={"curriculum": True})
        agent = SimpleNamespace(algorithm={"height_loss_coef": 0.5, "gamma": 0.99})
        env_before, agent_before = deepcopy(vars(env)), deepcopy(vars(agent))
        configure_policy_architecture(env, agent)
        self.assertEqual(agent.policy_architecture, "cenet")
        self.assertEqual(env.num_actor_obs, 68)
        configure_policy_architecture(env, agent, history_encoder=True)
        self.assertEqual(agent.policy_architecture, "history_encoder")
        self.assertEqual(vars(env), env_before)
        self.assertEqual(agent.algorithm, agent_before["algorithm"])

    def test_both_algorithms_update_and_resume(self):
        for architecture in ("cenet", "history_encoder"):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as directory:
                runner = make_runner(architecture=architecture)
                expected_module = "ppo_cnet" if architecture == "cenet" else "ppo_historyencoder"
                self.assertTrue(type(runner.alg).__module__.endswith(expected_module))
                self.assertEqual(runner.cfg["algorithm"]["class_name"], "PPO")
                before = {k: v.clone() for k, v in runner.aux_nets.state_dict().items()}
                losses = update(runner)
                self.assertTrue(all(math.isfinite(v) for v in losses.values()))
                if architecture == "cenet":
                    self.assertFalse(hasattr(runner.aux_nets, "height_decoder"))
                    self.assertGreater(losses["autoencoder"], 0)
                    key = "cenet_encoder.0.weight"
                else:
                    self.assertFalse(hasattr(runner.aux_nets, "cenet_encoder"))
                    self.assertGreater(losses["height_reconstruction"], 0)
                    key = "privileged_encoder.0.weight"
                self.assertFalse(torch.equal(before[key], runner.aux_nets.state_dict()[key]))
                path = str(Path(directory) / "model.pt")
                runner.save(path)
                restored = make_runner(architecture=architecture)
                restored.load(path)
                for key, value in runner.aux_nets.state_dict().items():
                    torch.testing.assert_close(value, restored.aux_nets.state_dict()[key])
                # Exercise the actual rollout/learn loop, as well as individual updates.
                restored.learn(num_learning_iterations=1)
                self.assertTrue(all(torch.isfinite(p).all() for p in restored.aux_nets.parameters()))

                checkpoint = torch.load(path, weights_only=False)
                checkpoint.pop("policy_architecture")  # legacy checkpoints lack this metadata
                torch.save(checkpoint, path)
                restored.load(path)

    def test_cross_architecture_resume_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.pt")
            make_runner(architecture="cenet").save(path)
            with self.assertRaisesRegex(ValueError, "Checkpoint architecture"):
                make_runner(architecture="history_encoder").load(path)


if __name__ == "__main__":
    unittest.main()
