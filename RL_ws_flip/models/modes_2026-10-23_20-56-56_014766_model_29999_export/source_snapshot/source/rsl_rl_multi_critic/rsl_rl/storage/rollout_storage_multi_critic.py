# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Multi-critic rollout storage (feedforward 전용, no RND / no recurrent / no distillation).
# 친구(RBQ) RolloutStorageMultiCritic 를 plain-tensor 로 재구현: critic 축(C=num_critics)을
# 마지막 차원으로 갖는 rewards/values/returns/advantages [T,N,C] 를 저장하고,
# per-sample critic 혼합 가중치 weights [T,N,C] 도 함께 저장한다.

from __future__ import annotations

import torch


class RolloutStorageMultiCritic:
    class Transition:
        def __init__(self):
            self.observations = None
            self.privileged_observations = None
            self.actions = None
            self.rewards = None          # [N, C]
            self.dones = None            # [N]
            self.values = None           # [N, C]
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
            self.weights = None          # [N, C]

        def clear(self):
            self.__init__()

    def __init__(
        self,
        num_envs,
        num_transitions_per_env,
        obs_shape,
        privileged_obs_shape,
        actions_shape,
        num_critics,
        device="cpu",
    ):
        self.device = device
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        self.obs_shape = obs_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.actions_shape = actions_shape
        self.num_critics = num_critics

        T, N, C = num_transitions_per_env, num_envs, num_critics

        # Core
        self.observations = torch.zeros(T, N, *obs_shape, device=device)
        if privileged_obs_shape is not None:
            self.privileged_observations = torch.zeros(T, N, *privileged_obs_shape, device=device)
        else:
            self.privileged_observations = None
        self.actions = torch.zeros(T, N, *actions_shape, device=device)
        self.dones = torch.zeros(T, N, 1, device=device).byte()

        # Per-critic quantities
        self.rewards = torch.zeros(T, N, C, device=device)
        self.values = torch.zeros(T, N, C, device=device)
        self.returns = torch.zeros(T, N, C, device=device)
        self.advantages = torch.zeros(T, N, C, device=device)
        self.weights = torch.zeros(T, N, C, device=device)

        # PPO actor stats
        self.actions_log_prob = torch.zeros(T, N, 1, device=device)
        self.mu = torch.zeros(T, N, *actions_shape, device=device)
        self.sigma = torch.zeros(T, N, *actions_shape, device=device)

        self.step = 0

    def add_transitions(self, transition: "RolloutStorageMultiCritic.Transition"):
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! You should call clear() before adding new transitions.")

        self.observations[self.step].copy_(transition.observations)
        if self.privileged_observations is not None:
            self.privileged_observations[self.step].copy_(transition.privileged_observations)
        self.actions[self.step].copy_(transition.actions)
        self.dones[self.step].copy_(transition.dones.view(-1, 1))

        self.rewards[self.step].copy_(transition.rewards.view(self.num_envs, self.num_critics))
        self.values[self.step].copy_(transition.values.view(self.num_envs, self.num_critics))
        self.weights[self.step].copy_(transition.weights.view(self.num_envs, self.num_critics))

        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)

        self.step += 1

    def clear(self):
        self.step = 0

    def compute_returns(self, last_values, gamma, lam, normalize_advantage: bool = True):
        """critic 별 독립 GAE. last_values: [N, C]."""
        C = self.num_critics
        for c in range(C):
            advantage = 0
            for step in reversed(range(self.num_transitions_per_env)):
                if step == self.num_transitions_per_env - 1:
                    next_values = last_values[:, c].unsqueeze(-1)
                else:
                    next_values = self.values[step + 1, :, c].unsqueeze(-1)
                next_is_not_terminal = 1.0 - self.dones[step].float()
                delta = self.rewards[step, :, c].unsqueeze(-1) + next_is_not_terminal * gamma * next_values - self.values[step, :, c].unsqueeze(-1)
                advantage = delta + next_is_not_terminal * gamma * lam * advantage
                self.returns[step, :, c] = (advantage + self.values[step, :, c].unsqueeze(-1)).squeeze(-1)

        self.advantages = self.returns - self.values
        if normalize_advantage:
            # critic 별로 (T*N) 전체에 대해 정규화
            flat = self.advantages.reshape(-1, C)
            mean = flat.mean(dim=0, keepdim=True)
            std = flat.std(dim=0, keepdim=True)
            self.advantages = ((flat - mean) / (std + 1e-8)).reshape(self.num_transitions_per_env, self.num_envs, C)

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        observations = self.observations.flatten(0, 1)
        if self.privileged_observations is not None:
            privileged_observations = self.privileged_observations.flatten(0, 1)
        else:
            privileged_observations = observations
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)            # [B, C]
        returns = self.returns.flatten(0, 1)          # [B, C]
        advantages = self.advantages.flatten(0, 1)    # [B, C]
        weights = self.weights.flatten(0, 1)          # [B, C]
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]

                yield (
                    observations[batch_idx],
                    privileged_observations[batch_idx],
                    actions[batch_idx],
                    values[batch_idx],
                    advantages[batch_idx],
                    returns[batch_idx],
                    old_actions_log_prob[batch_idx],
                    old_mu[batch_idx],
                    old_sigma[batch_idx],
                    weights[batch_idx],
                )
