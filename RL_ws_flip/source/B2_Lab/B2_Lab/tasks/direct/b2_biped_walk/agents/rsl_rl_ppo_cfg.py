from dataclasses import dataclass

from ...b2_standup.agents.rsl_rl_ppo_cfg import B2StandupPPORunnerCfg


@dataclass
class B2BipedWalkPPORunnerCfg(B2StandupPPORunnerCfg):
    experiment_name: str = "b2_biped_walk_multi_critic"
    max_iterations: int = 10000

    def __post_init__(self):
        self.policy["list_of_critics"] = ["posture", "locomotion", "safety"]
