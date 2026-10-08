# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# 멀티크리틱 전용 VecEnv 래퍼. cost 없는 4-튜플 (obs_dict, rewards[N,C], dones, infos) 을 돌려준다.
# obs_dict 는 {"observations": {"policy":..., "critic":...}} 형태(runner 가 이 키로 접근).
# infos 는 env.step 의 extras 를 그대로 전달하며 "critic_weights"([N,C]) 와 "time_outs" 를 포함한다.

import gymnasium as gym
import torch
from rsl_rl.env import VecEnv
from isaaclab.envs import DirectRLEnv


class RslRlMultiCriticVecEnvWrapper(VecEnv):
    def __init__(self, env, clip_actions: float | None = None):
        if not isinstance(env.unwrapped, DirectRLEnv):
            raise ValueError(f"The environment must be a DirectRLEnv. Got: {type(env)}")
        self.env = env
        self.clip_actions = clip_actions
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length
        self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)
        self.num_obs = gym.spaces.flatdim(self.unwrapped.single_observation_space["policy"])
        self.env.reset()

    @property
    def cfg(self):
        return self.unwrapped.cfg

    @property
    def render_mode(self):
        return self.env.render_mode

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def episode_length_buf(self):
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1):
        return self.unwrapped.seed(seed)

    def _obs_wrap(self, obs_dict):
        return {"observations": obs_dict}

    def get_observations(self):
        obs_dict = self.unwrapped._get_observations()
        return obs_dict["policy"], self._obs_wrap(obs_dict)

    def reset(self):
        obs_dict, _ = self.env.reset()
        return obs_dict["policy"], self._obs_wrap(obs_dict)

    def step(self, actions):
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        obs_dict, rewards, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).to(dtype=torch.long)
        extras["observations"] = obs_dict
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated
        return self._obs_wrap(obs_dict), rewards, dones, extras

    def close(self):
        return self.env.close()
