"""Stand up, walk on rear feet, and return to stationary four-foot support."""

import gymnasium as gym

gym.register(
    id="B2-Modes-MultiCritic",
    entry_point=f"{__name__}.b2_modes_env:B2ModesEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.b2_modes_env_cfg:B2ModesEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:B2ModesPPORunnerCfg",
    },
)

gym.register(
    id="B2-Quad-Return-MultiCritic",
    entry_point=f"{__name__}.quad_return_env:B2QuadReturnEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.quad_return_env:B2QuadReturnEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:B2ModesPPORunnerCfg"},
)
