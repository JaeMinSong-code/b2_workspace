"""Load and wrap the elevation policy without starting Isaac Sim."""

import copy
from pathlib import Path

import torch
import yaml

import common  # noqa: F401  (puts the local rsl_rl on sys.path)
from rsl_rl.modules import Actor, ActorCriticElevation, AuxiliaryNetworks


def observation_dim(policy):
    return (policy.num_prop + policy.num_scan + policy.num_priv + policy.num_priv_latent
            + policy.num_hist * policy.num_prop)


class ConstraintInference(torch.nn.Module):
    """History PPO actor with the same 762-slot external observation as legacy bundles."""

    num_prop, num_scan, num_priv, num_priv_latent, num_hist = 49, 187, 3, 33, 10

    def __init__(self, cfg, saved):
        super().__init__()
        aux_cfg = cfg["aux_network"]
        history_dim = self.num_hist * self.num_prop
        current_dim = self.num_prop + self.num_scan
        aux = AuxiliaryNetworks(history_dim, history_dim, self.num_scan, current_dim, history_dim,
                                cfg["cenet_latent_dim"], architecture="history_encoder", **aux_cfg)
        aux.load_state_dict(saved["aux_net_state_dict"])
        self.velocity = aux.velocity_estimator
        self.history = aux.privileged_encoder
        actor_dim = current_dim + aux_cfg["velocity_estimator_output_dim"] + aux_cfg["priv_encoder_output_dim"]
        actor = Actor(actor_dim, 12, **cfg["policy"])
        actor.load_state_dict(saved["model_state_dict"])
        self.actor = actor.actor

    def forward(self, observations):
        history = observations[:, -(self.num_prop * self.num_hist):]
        current = observations[:, :self.num_prop + self.num_scan]
        return self.actor(torch.cat((current, self.velocity(history), self.history(history)), dim=-1))

    def act_inference(self, observations, hist_encoding=True):
        if not hist_encoding:
            raise ValueError("Constraint PPO uses the history encoder in training and deployment")
        return self(observations)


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
    if "cost_names" in saved:
        if not config_path.is_file():
            raise ValueError(f"Missing constraint policy configuration: {config_path}")
        return ConstraintInference(yaml.safe_load(config_path.read_text()), saved).to(device).eval()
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
