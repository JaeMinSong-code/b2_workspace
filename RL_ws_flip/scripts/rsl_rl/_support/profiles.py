"""Profile registry; importing it never starts Isaac Sim."""
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPT_DIR.parents[1]
EXPERIMENTS = {
    "modes": "b2_modes_multi_critic",
    "quad_return": "b2_quad_return_multi_critic",
    "stand_hold": "b2_stand_hold_multi_critic",
    "biped": "b2_biped_walk_multi_critic",
    "standup": "b2_standup_multi_critic",
    "b2": "b2_constraints",
    "quad_walk": "b2_quad_walk_multi_critic",
    "fall_recovery": "b2_fall_recovery_multi_critic",
}


def log_root(profile, library="constraints"):
    name = f"b2_{library}" if profile == "b2" else EXPERIMENTS[profile]
    return SCRIPT_DIR / "logs/rsl_rl" / name


def configure_imports(args):
    import sys
    library = ("rsl_rl_constraints" if args.rsl_rl_type == "constraints" else "rsl_rl_2.3.3") if args.training_profile == "b2" else "rsl_rl_multi_critic"
    sys.path.insert(0, str(REPO_ROOT / "source" / library))
    sys.path.insert(0, str(REPO_ROOT / "source/B2_Lab"))


def configuration(args, play=False):
    # Isaac imports must follow AppLauncher and configure_imports.
    profile = args.training_profile
    if profile in ("quad_walk", "fall_recovery"):
        from B2_Lab.tasks.direct.b2_quadruped.quadruped_env_cfg import B2QuadWalkEnvCfg, B2FallRecoveryEnvCfg
        from B2_Lab.tasks.direct.b2_biped_walk.agents.rsl_rl_ppo_cfg import B2BipedWalkPPORunnerCfg
        cfg = B2FallRecoveryEnvCfg() if profile == "fall_recovery" else B2QuadWalkEnvCfg()
        agent = B2BipedWalkPPORunnerCfg()
        agent.experiment_name = EXPERIMENTS[profile]
        task = "B2-Fall-Recovery-MultiCritic" if profile == "fall_recovery" else "B2-Quad-Walk-MultiCritic"
        cfg.recovery_states_path = str(args.state_bank or "")
    elif profile == "quad_return":
        from B2_Lab.tasks.direct.b2_modes.quad_return_env import B2QuadReturnEnvCfg
        from B2_Lab.tasks.direct.b2_modes.agents.rsl_rl_ppo_cfg import B2ModesPPORunnerCfg
        cfg, agent, task = B2QuadReturnEnvCfg(), B2ModesPPORunnerCfg(), "B2-Quad-Return-MultiCritic"
        agent.experiment_name = EXPERIMENTS[profile]
        cfg.standing_states_path = str(args.state_bank or "")
    elif profile in ("modes", "stand_hold"):
        from B2_Lab.tasks.direct.b2_modes.b2_modes_env_cfg import B2ModesEnvCfg
        from B2_Lab.tasks.direct.b2_modes.agents.rsl_rl_ppo_cfg import B2ModesPPORunnerCfg
        from .modes import configure_profile
        cfg, agent, task = B2ModesEnvCfg(), B2ModesPPORunnerCfg(), "B2-Modes-MultiCritic"
        configure_profile(cfg, agent, profile)
        if play:
            cfg.automatic_mode_cycle = False
            cfg.play_start_quad = True
    elif profile == "biped":
        from B2_Lab.tasks.direct.b2_biped_walk.b2_biped_walk_env_cfg import B2BipedWalkEnvCfg
        from B2_Lab.tasks.direct.b2_biped_walk.agents.rsl_rl_ppo_cfg import B2BipedWalkPPORunnerCfg
        cfg, agent, task = B2BipedWalkEnvCfg(), B2BipedWalkPPORunnerCfg(), "B2-Biped-Walk-MultiCritic"
        cfg.standing_states_path = str(args.state_bank or "")
    elif profile == "standup":
        from B2_Lab.tasks.direct.b2_standup.b2_standup_env_cfg import B2StandupEnvCfg
        from B2_Lab.tasks.direct.b2_standup.agents.rsl_rl_ppo_cfg import B2StandupPPORunnerCfg
        cfg, agent, task = B2StandupEnvCfg(), B2StandupPPORunnerCfg(), "B2-Standup-MultiCritic"
    else:
        from B2_Lab.tasks.direct.b2_lab.b2_lab_env_cfg import B2LabFlatEnvCfg
        from B2_Lab.tasks.direct.b2_lab.agents.rsl_rl_ppo_cfg import B2LabFlatPPORunnerCfg
        cfg, agent, task = B2LabFlatEnvCfg(), B2LabFlatPPORunnerCfg(), "B2"
        if play:
            from B2_Lab.terrains.custom_terrains import PLAY_TERRAINS_CFG
            cfg.terrain.terrain_generator = PLAY_TERRAINS_CFG
            cfg.terrain.max_init_terrain_level = 0
            cfg.terrain_curriculum = False
            cfg.commands.heading_command = False
    cfg.scene.num_envs, cfg.sim.device = args.num_envs, args.device
    cfg.seed = args.seed
    if play and profile != "b2":
        cfg.events = None
        if hasattr(cfg, "command_resampling"):
            cfg.command_resampling = False
    if profile == "b2":
        from B2_Lab.tasks.direct.b2_lab.agents.vecenv_wrapper import RslRlVecEnvWrapper as Wrapper
    else:
        from B2_Lab.tasks.direct.b2_standup.agents.vecenv_wrapper import RslRlMultiCriticVecEnvWrapper as Wrapper
    return cfg, agent, task, Wrapper
