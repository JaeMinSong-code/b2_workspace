# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Multi-critic PPO. 친구(RBQ) ppo_multi_critic_rbq_260525.py 의 핵심 알고리즘을
# rsl_rl 2.3.3 plain-tensor API 로 재구현.
#
# 핵심:
#  - critic 마다 독립적으로 GAE/advantage 를 계산한다 (storage.compute_returns).
#  - policy surrogate loss 는 critic 별 advantage 를 per-sample 가중치로 섞는다:
#       L_pi = Σ_c ( w[:,c] * max(-adv_c*ratio, -adv_c*clip(ratio)) ).mean()
#    여기서 w[:,c] 는 env 가 매 스텝 공급하는 [N, C] 가중치 (모드/복구 정도에 따라 결정).
#  - value loss 는 critic 별 clipped value loss 의 평균.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCriticMultiCritic
from rsl_rl.storage import RolloutStorageMultiCritic


class PPOMultiCritic:
    policy: ActorCriticMultiCritic

    def __init__(
        self,
        policy,
        num_learning_epochs=5,
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.005,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        multi_gpu_cfg: dict | None = None,
    ):
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND/Symmetry 는 미지원 (멀티크리틱 태스크에 불필요). runner 호환을 위해 속성만 둔다.
        self.rnd = None

        self.policy = policy
        self.policy.to(self.device)
        self.num_critics = self.policy.num_critics
        self.critic_names = self.policy.critic_names

        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.storage: RolloutStorageMultiCritic = None  # type: ignore
        self.transition = RolloutStorageMultiCritic.Transition()

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        # Optional frozen teacher regularizer. PPO rollouts remain student-only.
        self.teacher_anchor = None

    def init_storage(self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape):
        self.storage = RolloutStorageMultiCritic(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            self.num_critics,
            self.device,
        )

    def act(self, obs, critic_obs):
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(critic_obs).detach()  # [N, C]
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        self.transition.observations = obs
        self.transition.privileged_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
        # rewards: [N, C] (critic_names 순서). weights 는 infos["critic_weights"] ([N, C]).
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # time-out bootstrapping (critic 별)
        if "time_outs" in infos:
            time_outs = infos["time_outs"].to(self.device).float().unsqueeze(-1)  # [N,1]
            self.transition.rewards += self.gamma * self.transition.values * time_outs

        weights = infos.get("critic_weights", None)
        if weights is None:
            # 가중치가 없으면 모든 critic 동일 가중
            weights = torch.ones_like(self.transition.rewards)
        self.transition.weights = weights.to(self.device).view(-1, self.num_critics)

        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, last_critic_obs):
        last_values = self.policy.evaluate(last_critic_obs).detach()  # [N, C]
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def update(self):  # noqa: C901
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_teacher_loss = 0.0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,   # [B, C]
            advantages_batch,      # [B, C]
            returns_batch,         # [B, C]
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            weights_batch,         # [B, C]
        ) in generator:

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    mean = advantages_batch.mean(dim=0, keepdim=True)
                    std = advantages_batch.std(dim=0, keepdim=True)
                    advantages_batch = (advantages_batch - mean) / (std + 1e-8)

            self.policy.act(obs_batch)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(critic_obs_batch)  # [B, C]
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy

            # KL adaptive LR
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Weighted multi-critic surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))  # [B]
            surrogate_loss = 0.0
            for c in range(self.num_critics):
                adv = advantages_batch[:, c]
                w = weights_batch[:, c]
                surrogate = -adv * ratio
                surrogate_clipped = -adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                per_sample = torch.max(surrogate, surrogate_clipped)
                surrogate_loss = surrogate_loss + (w * per_sample).mean()

            # Multi-critic value loss (critic 별 clipped value loss 평균)
            value_loss = 0.0
            for c in range(self.num_critics):
                vb = value_batch[:, c]
                tvb = target_values_batch[:, c]
                rb = returns_batch[:, c]
                if self.use_clipped_value_loss:
                    v_clipped = tvb + (vb - tvb).clamp(-self.clip_param, self.clip_param)
                    v_losses = (vb - rb).pow(2)
                    v_losses_clipped = (v_clipped - rb).pow(2)
                    value_loss = value_loss + torch.max(v_losses, v_losses_clipped).mean()
                else:
                    value_loss = value_loss + (vb - rb).pow(2).mean()
            value_loss = value_loss / self.num_critics

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()
            if self.teacher_anchor is not None:
                teacher_loss = self.teacher_anchor.loss(obs_batch, mu_batch)
                loss = loss + self.teacher_anchor.coefficient * teacher_loss
                mean_teacher_loss += teacher_loss.detach().item()

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        self.storage.clear()

        result = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.teacher_anchor is not None:
            result['teacher_mse'] = mean_teacher_loss / num_updates
            result['teacher_coefficient'] = self.teacher_anchor.coefficient
            self.teacher_anchor.updates += 1
        return result

    def broadcast_parameters(self):
        model_params = [self.policy.state_dict()]
        torch.distributed.broadcast_object_list(model_params, src=0)
        self.policy.load_state_dict(model_params[0])

    def reduce_parameters(self):
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        offset = 0
        for param in self.policy.parameters():
            if param.grad is not None:
                numel = param.numel()
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                offset += numel
