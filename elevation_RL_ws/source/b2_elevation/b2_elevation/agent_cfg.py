"""PPO and policy settings for B2 elevation-map locomotion."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class ElevationActorCriticCfg:
    """Policy cfg consumed by rsl_rl_2.3.3 OnPolicyRunner -> ActorCriticElevation."""

    class_name: str = "ActorCriticElevation"
    init_noise_std: float = 1.0
    noise_std_type: str = "scalar"
    actor_hidden_dims: list = [512, 256, 128]
    critic_hidden_dims: list = [512, 256, 128]
    activation: str = "elu"
    # observation layout (must match B2ElevationEnvCfg / env._get_observations)
    num_prop: int = 49
    num_scan: int = 187
    num_priv: int = 3
    num_priv_latent: int = 33
    num_hist: int = 10
    # encoder dims
    scan_encoder_dims: list = [128, 64, 32]
    priv_encoder_dims: list = [64, 20]


@configclass
class B2ElevationPPORunnerCfg(RslRlOnPolicyRunnerCfg):

    experiment_name: str = "b2_elevation"
    num_steps_per_env: int = 24
    max_iterations: int = 100000
    save_interval: int = 100
    log_interval: int = 10
    empirical_normalization: bool = False
    clip_actions: float = 10.0

    policy = ElevationActorCriticCfg()

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
