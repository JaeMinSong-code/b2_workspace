import gymnasium as gym
import torch
from rsl_rl.env import VecEnv
from isaaclab.envs import DirectRLEnv


class RslRlVecEnvWrapper(VecEnv):
    def __init__(self, env: DirectRLEnv, clip_actions: float | None = None):
        if not isinstance(env.unwrapped, DirectRLEnv):
            raise ValueError(f"Expected a direct environment, received {type(env)}")
        self.env = env
        self.clip_actions = clip_actions
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length
        self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)
        self.num_obs = gym.spaces.flatdim(self.unwrapped.single_observation_space["policy"])
        self.num_privileged_obs = self.num_obs  # symmetric critic
        self._modify_action_space()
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

    def get_observations(self):
        obs_dict = self.unwrapped._get_observations()
        return obs_dict["policy"], {"observations": obs_dict}

    @property
    def episode_length_buf(self):
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1):
        return self.unwrapped.seed(seed)

    def reset(self):
        obs_dict, _ = self.env.reset()
        return obs_dict["policy"], {"observations": obs_dict}

    def step(self, actions):
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).to(dtype=torch.long)
        obs = obs_dict["policy"]
        extras["observations"] = obs_dict
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated
        return obs, rew, dones, extras

    def close(self):
        return self.env.close()

    def _modify_action_space(self):
        if self.clip_actions is None:
            return
        self.env.unwrapped.single_action_space = gym.spaces.Box(
            low=-self.clip_actions, high=self.clip_actions, shape=(self.num_actions,)
        )
        self.env.unwrapped.action_space = gym.vector.utils.batch_space(
            self.env.unwrapped.single_action_space, self.num_envs
        )


class ConstraintTrainingWrapper(RslRlVecEnvWrapper):
    """Translate the flat deployment observation to the history PPO feed dictionary."""

    def _training_inputs(self, obs):
        policy, critic = obs["policy"], obs["critic_obs"]
        history = policy[:, 272:]
        return {
            "policy": policy,
            "critic_obs": critic,
            "prop_obs": policy[:, :236],           # current proprio + noisy elevation scan
            "prop_obs_clean": critic[:, :236],     # next-frame target (unused by history PPO)
            "prop_obs_history": history,           # ten proprio frames only
            "velocity_estimator_obs": history,
            "velocity_estimator_target": self.unwrapped._robot.data.root_lin_vel_b,
            "priv_obs": history,
            "priv_obs_target": critic[:, 239:272],
            "height_obs": critic[:, 49:236],       # clean reconstruction target
        }

    def get_observations(self):
        policy, extras = super().get_observations()
        extras["observations"] = self._training_inputs(extras["observations"])
        return policy, extras

    def step(self, actions):
        obs, reward, dones, extras = super().step(actions)
        extras["observations"] = self._training_inputs(extras["observations"])
        return obs, reward, extras["costs"], dones, extras
