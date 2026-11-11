"""Register the single B2 parkour task."""

import gymnasium as gym

gym.register(
    id="B2-Parkour",
    entry_point=f"{__name__}.b2_lab_env:B2LabEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.b2_lab_env_cfg:B2LabEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:B2LabPPORunnerCfg",
    },
)
