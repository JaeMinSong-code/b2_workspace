"""Independent quadruped walking and fallen-state recovery teachers."""
import gymnasium as gym

for name, cfg in (("Quad-Walk", "B2QuadWalkEnvCfg"), ("Fall-Recovery", "B2FallRecoveryEnvCfg")):
    gym.register(
        id=f"B2-{name}-MultiCritic",
        entry_point=f"{__name__}.quadruped_env:B2QuadrupedEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.quadruped_env_cfg:{cfg}",
            "rsl_rl_cfg_entry_point": "B2_Lab.tasks.direct.b2_biped_walk.agents.rsl_rl_ppo_cfg:B2BipedWalkPPORunnerCfg",
        },
    )
