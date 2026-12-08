"""Load and wrap the elevation policy without starting Isaac Sim."""

import copy
from pathlib import Path

import torch
import yaml

import common  # noqa: F401  (puts the local rsl_rl on sys.path)
from rsl_rl.modules import ActorCriticElevation


def observation_dim(policy):
    return (policy.num_prop + policy.num_scan + policy.num_priv + policy.num_priv_latent
            + policy.num_hist * policy.num_prop)


def load_policy(checkpoint, device="cpu"):
    """Rebuild ActorCriticElevation from model_*.pt and the run's params/agent.yaml."""
    checkpoint = Path(checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    if "model_state_dict" not in saved:
        raise ValueError(f"Not a training checkpoint (no model_state_dict): {checkpoint}")
    if "obs_norm_state_dict" in saved:
        raise ValueError("Checkpoints trained with empirical normalization are not supported")
    kwargs = {}
    config_path = checkpoint.parent / "params" / "agent.yaml"
    if config_path.is_file():
        kwargs = dict(yaml.safe_load(config_path.read_text())["policy"])
        if kwargs.pop("class_name", "ActorCriticElevation") != "ActorCriticElevation":
            raise ValueError("Only ActorCriticElevation checkpoints are supported")
    else:
        print(f"[WARN] {config_path} not found; assuming the default network layout")
    layout = dict(num_prop=49, num_scan=187, num_priv=3, num_priv_latent=33, num_hist=10)
    layout.update({name: kwargs[name] for name in layout if name in kwargs})
    size = (layout["num_prop"] + layout["num_scan"] + layout["num_priv"] + layout["num_priv_latent"]
            + layout["num_hist"] * layout["num_prop"])
    policy = ActorCriticElevation(size, size, 12, **kwargs).to(device)
    policy.load_state_dict(saved["model_state_dict"])
    return policy.eval()


class ElevationInference(torch.nn.Module):
    """Deployable deterministic actor: observations -> actions.

    The privileged latent is estimated from the proprio history, so the
    privileged slice of the observation is ignored (fill it with zeros).
    """

    def __init__(self, policy):
        super().__init__()
        self.num_prop, self.num_scan, self.num_priv = policy.num_prop, policy.num_scan, policy.num_priv
        self.num_hist = policy.num_hist
        self.scan_encoder = copy.deepcopy(policy.scan_encoder)
        self.history_encoder = copy.deepcopy(policy.history_encoder)
        self.actor = copy.deepcopy(policy.actor)

    def forward(self, observations):
        p, s, v = self.num_prop, self.num_scan, self.num_priv
        history = observations[:, -self.num_hist * p:].reshape(-1, self.num_hist, p)
        return self.actor(torch.cat([
            observations[:, :p],
            self.scan_encoder(observations[:, p:p + s]),
            observations[:, p + s:p + s + v],
            self.history_encoder(history),
        ], dim=-1))
