"""Select network configuration without changing rewards or environment dynamics."""


def configure_policy_architecture(env_cfg, agent_cfg, *, history_encoder=False):
    agent_cfg.policy_architecture = "history_encoder" if history_encoder else "cenet"
    agent_cfg.cenet_latent_dim = env_cfg.num_cenet_latent
    latent_dim = env_cfg.num_priv_encoder_latent if history_encoder else env_cfg.num_cenet_latent
    env_cfg.num_actor_obs = env_cfg.num_proprio + env_cfg.num_vel_latent + latent_dim
