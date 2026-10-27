# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# 멀티크리틱 PPO 러너 설정. isaaclab_rl 의 configclass 에 의존하지 않도록(2.0.2 호환)
# 평범한 dataclass 로 두고, train 스크립트에서 __dict__ 로 꺼내 쓴다.
# list_of_critics 순서는 b2_standup_env.CRITIC_NAMES 와 반드시 일치해야 한다.

from dataclasses import dataclass, field


@dataclass
class B2StandupPPORunnerCfg:
    experiment_name: str = "b2_standup_multi_critic"
    num_steps_per_env: int = 24
    max_iterations: int = 100000
    save_interval: int = 100
    empirical_normalization: bool = False
    logger: str = "tensorboard"
    clip_actions: float = 100.0

    policy: dict = field(
        default_factory=lambda: dict(
            class_name="ActorCriticMultiCritic",
            init_noise_std=1.0,
            noise_std_type="scalar",
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
            # 순서는 b2_standup_env.CRITIC_NAMES 와 반드시 동일해야 함
            list_of_critics=["quad_static", "recovery", "stand_up", "biped_loco", "safety"],
        )
    )

    algorithm: dict = field(
        default_factory=lambda: dict(
            class_name="PPOMultiCritic",
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
            normalize_advantage_per_mini_batch=False,
        )
    )

    def to_dict(self) -> dict:
        return {
            "experiment_name": self.experiment_name,
            "num_steps_per_env": self.num_steps_per_env,
            "save_interval": self.save_interval,
            "empirical_normalization": self.empirical_normalization,
            "logger": self.logger,
            "policy": dict(self.policy),
            "algorithm": dict(self.algorithm),
        }
