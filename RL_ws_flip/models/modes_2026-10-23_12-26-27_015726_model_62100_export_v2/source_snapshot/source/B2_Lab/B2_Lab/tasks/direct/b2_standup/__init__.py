# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# B2 두발서기 + 넘어짐 복구 (멀티크리틱 PPO) 태스크 등록.

import gymnasium as gym

from . import agents

gym.register(
    id="B2-Standup-MultiCritic",
    entry_point=f"{__name__}.b2_standup_env:B2StandupEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.b2_standup_env_cfg:B2StandupEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:B2StandupPPORunnerCfg",
    },
)
