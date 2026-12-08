"""Unitree B2 elevation-map locomotion task for Isaac Lab."""

import gymnasium as gym

TASK = "B2-Elevation"

gym.register(
    id=TASK,
    entry_point=f"{__name__}.env:B2ElevationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:B2ElevationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:B2ElevationPPORunnerCfg",
    },
)
