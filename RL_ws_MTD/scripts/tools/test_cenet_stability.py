"""CPU regression checks for CENet overflow and checkpoint recovery."""

from pathlib import Path
import tempfile
import unittest

import torch

from test_history_scan import make_runner, update


class CENetStabilityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_extreme_logvariance_has_finite_samples_kl_and_gradients(self):
        aux = make_runner(architecture="cenet").aux_nets
        for bias in (-1000., 1000.):
            aux.zero_grad(set_to_none=True)
            with torch.no_grad():
                aux.cenet_logvar_latent.weight.zero_()
                aux.cenet_logvar_latent.bias.fill_(bias)
            out = aux.cenet_forward_train(torch.randn(8, 490))
            logvar = out["logvar_latent"]
            self.assertTrue((logvar.abs() <= 10.).all())
            kl = -.5 * (1. + logvar - out["mean_latent"].square() - logvar.exp()).mean()
            loss = out["recon"].square().mean() + kl
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in aux.parameters()
                                if p.grad is not None))

    def test_nonfinite_auxiliary_gradients_skip_step_without_poisoning_weights(self):
        runner = make_runner(architecture="cenet")
        before = {key: value.clone() for key, value in runner.aux_nets.state_dict().items()}
        param = next(runner.aux_nets.parameters())
        handle = param.register_hook(lambda grad: torch.full_like(grad, float("inf")))
        losses = update(runner)
        handle.remove()
        self.assertEqual(losses["aux_skipped_updates"], 4)
        self.assertFalse(runner.alg.aux_networks_optimizer.state)
        for key, expected in before.items():
            torch.testing.assert_close(runner.aux_nets.state_dict()[key], expected)
        self.assertTrue(all(torch.isfinite(p).all() for p in runner.alg.actor.parameters()))
        self.assertEqual(update(runner)["aux_skipped_updates"], 0)

    def test_nonfinite_auxiliary_loss_skips_step(self):
        runner = make_runner(architecture="cenet")
        original = runner.aux_nets.cenet_forward_train

        def invalid_reconstruction(obs):
            out = original(obs)
            out["recon"] = out["recon"] * float("nan")
            return out

        runner.aux_nets.cenet_forward_train = invalid_reconstruction
        losses = update(runner)
        self.assertEqual(losses["aux_skipped_updates"], 4)
        self.assertFalse(runner.alg.aux_networks_optimizer.state)
        self.assertTrue(all(torch.isfinite(p).all() for p in runner.aux_nets.parameters()))

    def test_resume_resets_corrupt_auxiliary_optimizer_only(self):
        runner = make_runner(architecture="cenet")
        update(runner)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.pt")
            runner.save(path)
            checkpoint = torch.load(path, weights_only=False)
            first_state = next(iter(checkpoint["aux_net_optimizer_state_dict"]["state"].values()))
            first_state["exp_avg_sq"].fill_(float("inf"))
            torch.save(checkpoint, path)
            restored = make_runner(architecture="cenet")
            restored.load(path)
            self.assertFalse(restored.alg.aux_networks_optimizer.state)
            self.assertTrue(restored.alg.actor_optimizer.state)
            for key, expected in runner.aux_nets.state_dict().items():
                torch.testing.assert_close(restored.aux_nets.state_dict()[key], expected)
            losses = update(restored)
            self.assertEqual(losses["aux_skipped_updates"], 0)
            self.assertTrue(restored.alg.aux_networks_optimizer.state)

    def test_resume_rejects_nonfinite_model_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.pt")
            runner = make_runner(architecture="cenet")
            runner.save(path)
            checkpoint = torch.load(path, weights_only=False)
            checkpoint["aux_net_state_dict"]["cenet_encoder.0.weight"][0, 0] = float("nan")
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "aux_net_state_dict has non-finite"):
                runner.load(path)


if __name__ == "__main__":
    unittest.main()
