"""Load and export parkour policies without starting Isaac Sim."""

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import torch

import runtime  # select the local rsl_rl package
from rsl_rl.modules import ActorCriticParkour, RecurrentDepthBackbone


def load_teacher(checkpoint, device="cpu"):
    checkpoint = Path(checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    if "model_state_dict" not in saved:
        raise ValueError("Expected a parkour teacher checkpoint containing model_state_dict")
    kwargs = {}
    config_path = checkpoint.parent / "params" / "agent.yaml"
    if config_path.is_file():
        import yaml
        config = yaml.safe_load(config_path.read_text())
        kwargs = dict(config["policy"])
        if kwargs.pop("class_name", "ActorCriticParkour") != "ActorCriticParkour":
            raise ValueError("Only ActorCriticParkour checkpoints are supported")
    if "obs_norm_state_dict" in saved:
        raise ValueError("Normalized checkpoints are not supported by this parkour export path")
    p, s = kwargs.get("num_prop", 49), kwargs.get("num_scan", 121)
    size = p + s + kwargs.get("num_priv", 3) + kwargs.get("num_priv_latent", 33) + kwargs.get("num_hist", 10) * p
    policy = ActorCriticParkour(size, size, 12, **kwargs).to(device)
    policy.load_state_dict(saved["model_state_dict"])
    return policy.eval()


@dataclass
class PolicyBundle:
    teacher: ActorCriticParkour
    depth: RecurrentDepthBackbone | None
    hist_encoding: bool
    model_path: Path


def load_policy_bundle(checkpoint=None, depth_checkpoint=None, *, device="cpu", hist_encoding=False):
    """Load the teacher/student pair once for playback or export."""
    saved_depth = None
    if depth_checkpoint is not None:
        model_path = runtime.resolve_checkpoint(depth_checkpoint)
        saved_depth = torch.load(model_path, map_location=device, weights_only=False)
        if checkpoint is None:
            checkpoint = saved_depth.get("teacher_checkpoint")
            if checkpoint is None:
                raise ValueError("This older depth checkpoint requires an explicit --checkpoint teacher path")
            stored_path = Path(checkpoint).expanduser()
            if not stored_path.is_absolute():
                checkpoint = model_path.parent / stored_path
    teacher_path = runtime.resolve_checkpoint(checkpoint)
    teacher = load_teacher(teacher_path, device)
    depth = None
    if saved_depth is not None:
        config = {"num_prop": teacher.num_prop, "scandots_latent_dim": teacher.scan_latent_dim}
        config.update(saved_depth.get("depth_config", {}))
        depth = RecurrentDepthBackbone(**config).to(device)
        depth.load_state_dict(saved_depth["depth_encoder"])
        depth.depth_near, depth.depth_far = saved_depth.get("depth_range", [0.05, 2.0])
        depth.eval()
        hist_encoding = hist_encoding or saved_depth.get("hist_encoding", False)
    else:
        model_path = teacher_path
    return PolicyBundle(teacher, depth, hist_encoding, model_path)


YAW_SLICE = slice(7, 9)


def replace_yaw(observations, yaw):
    """Replace only the two goal-yaw slots without mutating the source tensor."""
    return torch.cat([observations[:, :YAW_SLICE.start], yaw, observations[:, YAW_SLICE.stop:]], dim=-1)


class ParkourInference(torch.nn.Module):
    """Deterministic actor with its scan and privileged/history encoders."""

    def __init__(self, policy, hist_encoding=False):
        super().__init__()
        self.num_prop = policy.num_prop
        self.num_scan = policy.num_scan
        self.num_priv = policy.num_priv
        self.num_priv_latent = policy.num_priv_latent
        self.num_hist = policy.num_hist
        self.hist_encoding = hist_encoding
        self.scan_encoder = copy.deepcopy(policy.scan_encoder)
        self.priv_encoder = copy.deepcopy(policy.priv_encoder)
        self.history_encoder = copy.deepcopy(policy.history_encoder)
        self.actor = copy.deepcopy(policy.actor)

    def with_scan(self, observations, scan_latent):
        p, s, v = self.num_prop, self.num_scan, self.num_priv
        if self.hist_encoding:
            history = observations[:, -self.num_hist * p:].reshape(-1, self.num_hist, p)
            latent = self.history_encoder(history)
        else:
            latent = self.priv_encoder(observations[:, p+s+v:p+s+v+self.num_priv_latent])
        return self.actor(torch.cat([observations[:, :p], scan_latent, observations[:, p+s:p+s+v], latent], dim=-1))

    def forward(self, observations):
        scan = observations[:, self.num_prop:self.num_prop+self.num_scan]
        return self.with_scan(observations, self.scan_encoder(scan))


class VisionInference(torch.nn.Module):
    """Exportable student with an explicit GRU state input/output."""

    def __init__(self, policy, depth, hist_encoding=False):
        super().__init__()
        self.policy = ParkourInference(policy, hist_encoding)
        self.image_encoder = copy.deepcopy(depth.base_backbone)
        self.combination = copy.deepcopy(depth.combination)
        self.rnn = copy.deepcopy(depth.rnn)
        self.output_mlp = copy.deepcopy(depth.output_mlp)

    def forward(self, observations, depth_image, hidden_state):
        proprio = observations[:, :self.policy.num_prop]
        fused = self.combination(torch.cat([self.image_encoder(depth_image), proprio], dim=-1))
        recurrent, next_hidden = self.rnn(fused.unsqueeze(1), hidden_state)
        latent = self.output_mlp(recurrent.squeeze(1))
        # Same yaw replacement and observation layout as student training.
        student_obs = replace_yaw(observations, latent[:, -2:])
        return self.policy.with_scan(student_obs, latent[:, :-2]), next_hidden


def export_policy(policy, output_dir, *, hist_encoding=False, depth=None, onnx=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    size = policy.num_prop + policy.num_scan + policy.num_priv + policy.num_priv_latent + policy.num_hist * policy.num_prop
    wrapper = ParkourInference(policy, hist_encoding) if depth is None else VisionInference(policy, depth, hist_encoding)
    wrapper = wrapper.cpu().eval()
    inputs = (torch.randn(1, size),)
    input_names, output_names = ["observations"], ["actions"]
    if depth is not None:
        inputs += (torch.rand(1, depth.depth_height, depth.depth_width), torch.zeros(1, 1, depth.rnn_hidden_dim))
        input_names += ["depth_image", "hidden_state"]
        output_names += ["next_hidden_state"]
    with torch.inference_mode():
        traced = torch.jit.trace(wrapper, inputs)
        traced.save(str(output_dir / "policy.pt"))
        for batch in (1, 3):
            test_inputs = (torch.randn(batch, size),)
            if depth is not None:
                test_inputs += (torch.rand(batch, depth.depth_height, depth.depth_width), torch.randn(1, batch, depth.rnn_hidden_dim))
            expected, actual = wrapper(*test_inputs), traced(*test_inputs)
            if depth is None:
                torch.testing.assert_close(actual, expected)
            else:
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b)
    if onnx:
        axes = {name: {1 if "hidden" in name else 0: "batch"} for name in input_names + output_names}
        torch.onnx.export(wrapper, inputs, str(output_dir / "policy.onnx"), opset_version=17,
                          input_names=input_names, output_names=output_names, dynamic_axes=axes, dynamo=False)
    contract = {
        "task": runtime.TASK,
        "mode": "vision" if depth is not None else "teacher",
        "hist_encoding": hist_encoding,
        "observation_dim": size,
        "layout": {"proprio": policy.num_prop, "scandots": policy.num_scan,
                   "explicit_velocity": policy.num_priv, "privileged": policy.num_priv_latent,
                   "history": policy.num_hist * policy.num_prop},
        "inputs": input_names, "outputs": output_names,
        "action_dim": 12,
        "action_contract": "Raw policy actions; apply the environment's clipping, joint order, default positions and action scales before motor control.",
        "requires": "Full observation layout. History encoding replaces the privileged latent only; explicit base velocity is still required.",
    }
    if depth is not None:
        contract.update(depth_shape=[depth.depth_height, depth.depth_width], hidden_shape=[1, "batch", depth.rnn_hidden_dim],
                        depth_range_m=[depth.depth_near, depth.depth_far], depth_normalization="clip then scale to [0, 1]",
                        hidden_reset="Zero hidden state for each reset environment.")
    (output_dir / "policy.json").write_text(json.dumps(contract, indent=2) + "\n")
    return output_dir
