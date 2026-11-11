"""Simulator-independent policy assembly for B2 deployment exports."""

from __future__ import annotations

import copy

import torch


def _inference_modules(history_encoder: bool) -> tuple[str, ...]:
    if history_encoder:
        return ("velocity_estimator", "privileged_encoder")
    return ("cenet_encoder", "cenet_mean_vel", "cenet_mean_latent")


def load_deployment_weights(actor, auxiliary_networks, checkpoint_data, *, history_encoder=False):
    """Load inference weights strictly; training-only heads are irrelevant to export."""
    names = _inference_modules(history_encoder)
    mode = "history encoder" if history_encoder else "CENet"
    for name in names:
        if not hasattr(auxiliary_networks, name):
            raise RuntimeError(f"{mode} deployment requires auxiliary module {name}; check network configuration")
    actor.load_state_dict(checkpoint_data["model_state_dict"])
    auxiliary_state = checkpoint_data["aux_net_state_dict"]
    for name in names:
        prefix = name + "."
        state = {key[len(prefix):]: value for key, value in auxiliary_state.items() if key.startswith(prefix)}
        try:
            getattr(auxiliary_networks, name).load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise RuntimeError(f"Invalid {mode} deployment weights for {name}: {error}") from error


class B2DeploymentPolicy(torch.nn.Module):
    """Flattened oldest-to-newest history -> deterministic action mean."""

    def __init__(self, actor, auxiliary_networks, frame_dim, history_length, *, history_encoder=False):
        super().__init__()
        self.actor = copy.deepcopy(actor.actor).cpu()
        self.history_encoder = history_encoder
        for name in _inference_modules(history_encoder):
            setattr(self, name, copy.deepcopy(getattr(auxiliary_networks, name)).cpu())
        self.frame_dim = int(frame_dim)
        self.history_length = int(history_length)

    def forward(self, prop_obs_history: torch.Tensor) -> torch.Tensor:
        newest_start = (self.history_length - 1) * self.frame_dim
        newest_end = self.history_length * self.frame_dim
        prop_obs = prop_obs_history[:, newest_start:newest_end]
        if self.history_encoder:
            velocity = self.velocity_estimator(prop_obs_history)
            latent = self.privileged_encoder(prop_obs_history)
        else:
            hidden = self.cenet_encoder(prop_obs_history)
            velocity = self.cenet_mean_vel(hidden)
            latent = self.cenet_mean_latent(hidden)
        return self.actor(torch.cat([prop_obs, velocity, latent], dim=-1))
