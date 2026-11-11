"""CPU export checks: python RL_ws_50hz/scripts/tools/test_deployment_policy.py -v."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
sys.path.insert(0, str(ROOT / "source/rsl_rl_constraints"))
from deployment_policy import B2DeploymentPolicy, load_deployment_weights
from rsl_rl.modules import Actor, AuxiliaryNetworks


def networks(history_encoder):
    aux = AuxiliaryNetworks(
        490, 490, 121, 49, 490, 16,
        velocity_estimator_output_dim=3, priv_encoder_output_dim=32,
        height_encoder_output_dim=96,
        architecture="history_encoder" if history_encoder else "cenet",
    )
    actor = Actor(84 if history_encoder else 68, 12, actor_hidden_dims=[32, 16])
    return actor, aux


class DeploymentPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_both_architectures_match_inference_and_export(self):
        for history_encoder in (True, False):
            with self.subTest(history_encoder=history_encoder), tempfile.TemporaryDirectory() as directory:
                actor, aux = networks(history_encoder)
                policy = B2DeploymentPolicy(actor, aux, 49, 10, history_encoder=history_encoder).eval()
                self.assertFalse(any("decoder" in key or "height_encoder" in key for key in policy.state_dict()))
                example = torch.randn(1, 490)
                scripted = torch.jit.freeze(torch.jit.trace(policy, example).eval())
                jit_path = str(Path(directory) / "policy.pt")
                scripted.save(jit_path)
                scripted = torch.jit.load(jit_path)
                onnx_path = Path(directory) / "policy.onnx"
                torch.onnx.export(
                    policy, example, onnx_path, opset_version=11,
                    input_names=["prop_obs_history"], output_names=["actions"],
                    dynamic_axes={"prop_obs_history": {0: "batch_size"}, "actions": {0: "batch_size"}},
                    dynamo=False,
                )
                model = onnx.load(onnx_path)
                onnx.checker.check_model(model)
                exported = ReferenceEvaluator(model)
                for batch in (1, 4):
                    history = torch.randn(batch, 490)
                    with torch.inference_mode():
                        if history_encoder:
                            velocity = aux.infer_velocity(history)
                            latent = aux.infer_priv_latent(history)
                        else:
                            hidden = aux.cenet_encoder(history)
                            velocity = aux.cenet_mean_vel(hidden)
                            latent = aux.cenet_mean_latent(hidden)
                        expected = actor.act_inference(torch.cat([history[:, -49:], velocity, latent], -1))
                        torch.testing.assert_close(policy(history), expected)
                        torch.testing.assert_close(scripted(history), expected)
                        actual = exported.run(["actions"], {"prop_obs_history": history.numpy()})[0]
                        np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-5, atol=1e-6)

    def test_load_old_and_new_history_checkpoints(self):
        source_actor, source_aux = networks(True)
        for include_decoder in (True, False):
            with self.subTest(include_decoder=include_decoder):
                actor, aux = networks(True)
                state = {key: value for key, value in source_aux.state_dict().items()
                         if include_decoder or not key.startswith("height_decoder.")}
                checkpoint = {"model_state_dict": source_actor.state_dict(), "aux_net_state_dict": state}
                load_deployment_weights(actor, aux, checkpoint, history_encoder=True)
                history = torch.randn(4, 490)
                torch.testing.assert_close(aux.infer_velocity(history), source_aux.infer_velocity(history))
                torch.testing.assert_close(aux.infer_priv_latent(history), source_aux.infer_priv_latent(history))
                state.pop("privileged_encoder.0.weight")
                with self.assertRaisesRegex(RuntimeError, "Invalid history encoder deployment weights"):
                    load_deployment_weights(actor, aux, checkpoint, history_encoder=True)

    def test_cenet_weights_and_wrong_mode(self):
        actor, aux = networks(False)
        checkpoint = {"model_state_dict": actor.state_dict(), "aux_net_state_dict": aux.state_dict()}
        restored_actor, restored_aux = networks(False)
        load_deployment_weights(restored_actor, restored_aux, checkpoint)
        history = torch.randn(2, 490)
        torch.testing.assert_close(B2DeploymentPolicy(actor, aux, 49, 10)(history),
                                   B2DeploymentPolicy(restored_actor, restored_aux, 49, 10)(history))
        with self.assertRaisesRegex(RuntimeError, "history encoder deployment requires"):
            load_deployment_weights(actor, aux, checkpoint, history_encoder=True)


if __name__ == "__main__":
    unittest.main()
