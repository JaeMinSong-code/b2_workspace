"""CPU regression checks; run with a Python environment containing torch/tensorboard.

    python RL_ws_50hz/scripts/tools/test_history_scan.py -v
"""

import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/rsl_rl_constraints"))
from rsl_rl.runners.on_policy_runner import OnPolicyRunner

spec = importlib.util.spec_from_file_location(
    "terrain_posture", ROOT / "source/B2_Lab/B2_Lab/tasks/direct/b2_lab/terrain_posture.py"
)
posture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(posture)


class FakeEnv:
    num_envs = 4
    num_actions = 12

    def __init__(self, actor_dim=84):
        self.actor_dim = actor_dim

    def step(self, actions):
        _, extras = self.get_observations()
        extras["observations"]["prop_obs_clean"] = extras["observations"]["prop_obs"].clone()
        return {}, torch.randn(4), torch.rand(4, 6) * 0.01, torch.zeros(4, dtype=torch.bool), extras

    def get_observations(self):
        dims = dict(policy=self.actor_dim, critic_obs=12, prop_obs=49, prop_obs_history=490,
                    velocity_estimator_obs=490, velocity_estimator_target=3,
                    priv_obs=490, priv_obs_target=33, height_obs=121)
        obs = {key: torch.randn(self.num_envs, dim) * 0.1 for key, dim in dims.items()}
        obs["priv_obs"] = obs["velocity_estimator_obs"] = obs["prop_obs_history"]
        return obs["policy"], {"observations": obs}


def make_runner(coef=0.5, architecture="history_encoder"):
    return OnPolicyRunner(FakeEnv(actor_dim=68 if architecture == "cenet" else 84), {
        "policy_architecture": architecture,
        "num_cost": 6, "num_steps_per_env": 4, "save_interval": 50,
        "policy": {"actor_hidden_dims": [16], "critic_hidden_dims": [16]},
        "aux_network": {
            "velocity_estimator_output_dim": 3, "priv_encoder_output_dim": 32,
            "height_encoder_output_dim": 96, "velocity_estimator_hidden_dims": [16],
            "privileged_encoder_hidden_dims": [16], "height_encoder_hidden_dims": [16],
            "height_decoder_hidden_dims": [16],
        },
        "algorithm": {"class_name": "PPO", "height_loss_coef": coef,
                      "num_learning_epochs": 2, "num_mini_batches": 2},
    }, device="cpu")


def update(runner):
    alg = runner.alg
    with torch.inference_mode():
        for step in range(4):
            _, extras = runner.env.get_observations()
            obs = extras["observations"]
            alg.act(obs["prop_obs"], obs["prop_obs_history"], obs["critic_obs"],
                    obs["velocity_estimator_obs"], obs["velocity_estimator_target"],
                    obs["priv_obs"], obs["priv_obs_target"], obs["height_obs"])
            alg.transition.next_prop_observations = obs["prop_obs"].clone()
            alg.process_env_step(torch.randn(4), torch.rand(4, 6) * 0.01,
                                 torch.tensor([step == 2, False, False, False]), {})
        alg.compute_returns(obs["critic_obs"])
    return alg.update()[0]


class ScanGateTests(unittest.TestCase):
    def test_local_range_hysteresis_reset_and_invalid_rays(self):
        gate = posture.ScanRoughnessGate(2, "cpu", radius=0.6, enter=0.04, exit=0.03)
        hits = torch.tensor([[[-0.4, 0, 0], [0.4, 0, 0], [0, 0.2, 0], [1, 0, 9]]],
                            dtype=torch.float).repeat(2, 1, 1)
        base = torch.zeros(2, 3)
        gate.update(hits, base)
        self.assertEqual(gate.flat.tolist(), [True, True])  # far obstacle excluded
        hits[0, 1, 2] = 0.05
        gate.update(hits, base)
        self.assertEqual(gate.flat.tolist(), [False, True])
        hits[:, 1, 2] = 0.035
        gate.update(hits, base)
        self.assertEqual(gate.flat.tolist(), [False, True])  # retain prior regime
        gate.reset(torch.tensor([0]))
        gate.update(hits, base)
        self.assertEqual(gate.flat.tolist(), [True, True])  # no stale episode state
        hits[:, 1, 2] = 0.06
        gate.update(hits, base)
        gravity = torch.tensor([[0.3, 0.2, -0.9]]).repeat(2, 1)
        torch.testing.assert_close(posture.terrain_orientation_cost(gravity, gate.flat, 0.2),
                                   torch.full((2,), 0.008))  # only weak roll remains
        hits[:, 1, 2] = 0.02
        gate.update(hits, base)
        torch.testing.assert_close(posture.terrain_orientation_cost(gravity, gate.flat, 0.2),
                                   torch.full((2,), 0.13))
        hits[0, :3] = float("nan")
        hits[1, :2] = float("inf")
        gate.update(hits, base)
        self.assertEqual(gate.flat.tolist(), [False, False])
        self.assertTrue(torch.isfinite(gate.roughness).all())

    def test_slope_and_world_translation(self):
        gate = posture.ScanRoughnessGate(1, "cpu", radius=0.6, enter=0.04, exit=0.03)
        hits = torch.tensor([[[-0.4, 0, -0.04], [0.4, 0, 0.04], [0, 0.2, 0]]])
        shift = torch.tensor([[10.0, 20.0, 30.0]])
        gate.update(hits + shift[:, None], shift)
        self.assertFalse(gate.flat.item())
        self.assertAlmostEqual(gate.roughness.item(), 0.08, places=5)


class HistoryTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_reconstruction_updates_encoder_and_decoder(self):
        runner = make_runner()
        aux = runner.alg.aux_networks
        # Isolate the supervised gradient to verify it reaches the encoder.
        history = torch.randn(8, 490)
        aux.height_decoder(aux.infer_priv_latent(history)).square().mean().backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in aux.privileged_encoder.parameters()), 0)
        self.assertTrue(all(p.grad is None for p in runner.alg.actor.parameters()))
        before = aux.height_decoder[0].weight.detach().clone()
        losses = update(runner)  # real rollout, multiple minibatches/epochs, including done
        self.assertTrue(all(math.isfinite(v) for v in losses.values()))
        self.assertGreater(losses["height_reconstruction"], 0)
        self.assertFalse(torch.equal(before, aux.height_decoder[0].weight))
        self.assertEqual(aux.height_decoder(aux.infer_priv_latent(history)).shape, (8, 121))

        runner = make_runner(coef=0)
        before = runner.aux_nets.height_decoder[0].weight.detach().clone()
        self.assertEqual(update(runner)["height_reconstruction"], 0)
        torch.testing.assert_close(before, runner.aux_nets.height_decoder[0].weight, rtol=0, atol=0)

    def test_checkpoint_roundtrip_and_legacy_optimizer_migration(self):
        runner = make_runner()
        update(runner)
        runner.current_learning_iteration = 123
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.pt")
            runner.save(path)
            restored = make_runner()
            restored.load(path)
            for key, value in runner.aux_nets.state_dict().items():
                torch.testing.assert_close(value, restored.aux_nets.state_dict()[key])
            self.assertEqual(restored.current_learning_iteration, 123)
            self.assertTrue(all(math.isfinite(v) for v in update(restored).values()))

            old = torch.load(path, weights_only=False)
            old["aux_net_state_dict"] = {k: v for k, v in old["aux_net_state_dict"].items()
                                         if not k.startswith("height_decoder.")}
            optimizer = old["optimizer_state_dict"]
            n_decoder = len(list(runner.aux_nets.height_decoder.parameters()))
            ids = optimizer["param_groups"][0]["params"]
            for param_id in ids[-n_decoder:]:
                optimizer["state"].pop(param_id, None)
            del ids[-n_decoder:]
            del old["learning_rate"]  # exercise legacy LR fallback too
            optimizer["param_groups"][0]["lr"] = 2e-5
            torch.save(old, path)
            restored = make_runner()
            restored.load(path)
            self.assertEqual(restored.alg.learning_rate, 2e-5)
            new_state = restored.alg.actor_optimizer.state_dict()["state"]
            for param_id, state in optimizer["state"].items():
                torch.testing.assert_close(state["exp_avg"], new_state[param_id]["exp_avg"])
            self.assertTrue(all(math.isfinite(v) for v in update(restored).values()))

            old["aux_net_state_dict"].pop("privileged_encoder.0.weight")
            torch.save(old, path)
            with self.assertRaises(RuntimeError):
                make_runner().load(path, load_optimizer=False)


if __name__ == "__main__":
    unittest.main()
