"""B2 walking from an upright, rear-foot-supported reset pose."""

import gymnasium as gym

gym.register(
    id="B2-Biped-Walk-MultiCritic",
    entry_point=f"{__name__}.b2_biped_walk_env:B2BipedWalkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.b2_biped_walk_env_cfg:B2BipedWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:B2BipedWalkPPORunnerCfg",
    },
)
