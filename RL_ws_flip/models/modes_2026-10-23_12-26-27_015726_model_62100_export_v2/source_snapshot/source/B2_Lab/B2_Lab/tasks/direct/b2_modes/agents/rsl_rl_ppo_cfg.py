from dataclasses import dataclass

from ...b2_biped_walk.agents.rsl_rl_ppo_cfg import B2BipedWalkPPORunnerCfg


@dataclass
class B2ModesPPORunnerCfg(B2BipedWalkPPORunnerCfg):
    experiment_name: str = "b2_modes_multi_critic"
