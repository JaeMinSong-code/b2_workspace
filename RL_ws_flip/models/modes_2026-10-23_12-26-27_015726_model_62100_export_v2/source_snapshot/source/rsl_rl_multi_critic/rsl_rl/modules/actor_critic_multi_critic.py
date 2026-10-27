# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Multi-critic actor-critic: 하나의 actor 와 N 개의 독립 critic(reward-group 별) 을 가진다.
# 친구(RBQ) 구현의 ActorCriticMultiCritic 알고리즘을 rsl_rl 2.3.3 의 plain-tensor API 로 재구현한 것.
# - TensorDict/obs_groups 대신 (actor_obs, critic_obs) 두 텐서만 사용한다.
# - evaluate() 는 critic 이름→value(…,1) dict 가 아니라 [*, num_critics] 텐서를 반환한다
#   (storage/ppo 가 critic 축을 마지막 차원으로 다룬다).

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation


def _build_mlp(input_dim: int, output_dim: int, hidden_dims: list[int], activation: nn.Module) -> nn.Sequential:
    layers = [nn.Linear(input_dim, hidden_dims[0]), activation]
    for i in range(len(hidden_dims)):
        if i == len(hidden_dims) - 1:
            layers.append(nn.Linear(hidden_dims[i], output_dim))
        else:
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(activation)
    return nn.Sequential(*layers)


class ActorCriticMultiCritic(nn.Module):
    """단일 actor + 다중 critic.

    critic 들은 이름(list_of_critics)으로 식별되며 모두 같은 critic_obs 를 입력받아
    각자 scalar value 를 출력한다. evaluate() 는 이들을 마지막 축으로 쌓아
    [*, num_critics] 텐서로 돌려준다. critic 순서는 list_of_critics 순서와 동일하다.
    """

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        list_of_critics: list[str] = ["critic"],
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCriticMultiCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        activation = resolve_nn_activation(activation)

        self.critic_names: list[str] = list(list_of_critics)
        self.num_critics: int = len(self.critic_names)

        # Policy (actor)
        self.actor = _build_mlp(num_actor_obs, num_actions, actor_hidden_dims, activation)
        print(f"Actor MLP: {self.actor}")

        # Critics (reward-group 별 독립 MLP)
        self.critics = nn.ModuleDict()
        for name in self.critic_names:
            self.critics[name] = _build_mlp(num_critic_obs, 1, critic_hidden_dims, activation)
        print(f"Critic MLPs ({self.num_critics}): {list(self.critic_names)}")

        # Action noise
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)

    @staticmethod
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def _std(self):
        if self.noise_std_type == "scalar":
            return self.std
        return torch.exp(self.log_std)

    def update_distribution(self, observations):
        mean = self.actor(observations)
        std = self._std().expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        """critic_obs → [*, num_critics] value 텐서 (critic 순서 = self.critic_names)."""
        values = [self.critics[name](critic_observations) for name in self.critic_names]  # 각 [*,1]
        return torch.cat(values, dim=-1)  # [*, num_critics]

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True
