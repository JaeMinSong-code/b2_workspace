# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import math
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg


def add_rsl_rl_args(parser: argparse.ArgumentParser):
    """Add RSL-RL arguments to the parser.

    Args:
        parser: The parser to add the arguments to.
    """
    # create a new argument group
    arg_group = parser.add_argument_group("rsl_rl", description="Arguments for RSL-RL agent.")
    # -- experiment arguments
    arg_group.add_argument(
        "--experiment_name", type=str, default=None, help="Name of the experiment folder where logs will be stored."
    )
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")
    # -- load arguments
    arg_group.add_argument("--resume", action="store_true", default=False, help="Whether to resume from a checkpoint.")
    arg_group.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to resume from.")
    # -- logger arguments
    arg_group.add_argument(
        "--logger", type=str, default=None, choices={"wandb", "tensorboard", "neptune"}, help="Logger module to use."
    )
    arg_group.add_argument(
        "--log_project_name", type=str, default=None, help="Name of the logging project when using wandb or neptune."
    )


def parse_rsl_rl_cfg(task_name: str, args_cli: argparse.Namespace) -> RslRlOnPolicyRunnerCfg:
    """Parse configuration for RSL-RL agent based on inputs.

    Args:
        task_name: The name of the environment.
        args_cli: The command line arguments.

    Returns:
        The parsed configuration for RSL-RL agent based on inputs.
    """
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    # load the default configuration
    rslrl_cfg: RslRlOnPolicyRunnerCfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")
    rslrl_cfg = update_rsl_rl_cfg(rslrl_cfg, args_cli)
    return rslrl_cfg


def update_rsl_rl_cfg(agent_cfg: RslRlOnPolicyRunnerCfg, args_cli: argparse.Namespace):
    """Update configuration for RSL-RL agent based on inputs.

    Args:
        agent_cfg: The configuration for RSL-RL agent.
        args_cli: The command line arguments.

    Returns:
        The updated configuration for RSL-RL agent based on inputs.
    """
    # override the default configuration with CLI arguments
    if hasattr(args_cli, "seed") and args_cli.seed is not None:
        # randomly sample a seed if seed = -1
        if args_cli.seed == -1:
            args_cli.seed = random.randint(0, 10000)
        agent_cfg.seed = args_cli.seed
    if args_cli.resume is not None:
        agent_cfg.resume = args_cli.resume
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.checkpoint
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger

    return agent_cfg


def unified_parser(training=False):
    """Single CLI contract for all simulation profiles."""
    from _support.profiles import EXPERIMENTS
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description="Train B2 policies" if training else "Play B2 policies")
    parser.add_argument("--training_profile", choices=tuple(EXPERIMENTS), default="modes")
    parser.add_argument("--num_envs", type=int, default=4096 if training else 4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_root", help="Override this profile's experiment directory.")
    parser.add_argument("--rsl_rl_type", choices=("constraints", "original"), default="constraints", help="Legacy b2 library only.")
    parser.add_argument("--state_bank", help="biped/quad_return: standing bank; fall_recovery: settled fallen-state bank (.pt).")
    if training:
        parser.add_argument("--stand_checkpoint", help="biped/quad_return source stand_hold checkpoint, or latest (default).")
        parser.add_argument("--max_iterations", type=int, default=10000)
        init = parser.add_mutually_exclusive_group()
        init.add_argument("--resume_path", help="Same-profile checkpoint, including optimizer.")
        init.add_argument("--init_biped", help="modes/stand_hold actor initialization: path or latest.")
        init.add_argument("--distill_teachers", action="store_true", help="modes: distill three frozen experts, then train with PPO.")
        parser.add_argument("--teacher_stand", default="latest", help="stand_hold teacher checkpoint.")
        parser.add_argument("--teacher_biped", default="latest", help="biped teacher checkpoint.")
        parser.add_argument("--teacher_return", default="latest", help="quad_return teacher checkpoint.")
        parser.add_argument("--distill_iterations", type=int, default=2000, help="Imitation updates before PPO; additional to max_iterations.")
        parser.add_argument("--teacher_anchor_coef", type=float, default=1.0)
        parser.add_argument("--teacher_anchor_iterations", type=int, default=2000, help="PPO updates over which teacher loss decays to zero.")
        parser.add_argument("--integration_eval_steps", type=int, default=1500, help="Diagnostic rollout steps for teachers and distilled student (0 skips).")
    else:
        parser.add_argument("--checkpoint", help="Default: latest model in the selected profile.")
        parser.add_argument("--mode", choices=(1, 2, 3), type=int, default=None, help="modes: 1 rise/hold, 2 walk, 3 quad hold; default 3.")
        for name in ("vx", "vy", "wz"):
            parser.add_argument(f"--{name}", type=float, default=0.0)
        parser.add_argument("--steps", type=int, default=0, help="0: run until window closes.")
        parser.add_argument("--real-time", action="store_true")
        parser.add_argument("--evaluate", action="store_true", help="Fixed-seed per-command or per-fall-class evaluation.")
        parser.add_argument("--evaluation_seconds", type=float, default=15.0)
        parser.add_argument("--evaluation_output", help="Evaluation JSON output.")
        parser.add_argument("--onnx", help="Play an exported ONNX model instead of a checkpoint.")
        parser.add_argument("--record_csv", help="Stream environment 0 state/action data to this CSV.")
        parser.add_argument("--plot", action="store_true", help="Legacy b2 state plots on exit.")
        parser.add_argument("--encoder", choices=("history", "cenet"), default="history", help="Legacy b2 checkpoint inference architecture.")
    AppLauncher.add_app_launcher_args(parser)
    return parser


def validate_unified_args(parser, args, training=False):
    if args.num_envs < 1:
        parser.error("--num_envs must be positive")
    if args.state_bank and args.training_profile not in ("quad_return", "biped", "fall_recovery"):
        parser.error("--state_bank requires biped, quad_return, or fall_recovery")
    if training:
        if args.stand_checkpoint and args.training_profile not in ("quad_return", "biped"):
            parser.error("--stand_checkpoint requires --training_profile biped or quad_return")
        if args.training_profile in ("quad_return", "biped", "fall_recovery") and args.resume_path and (args.state_bank or args.stand_checkpoint):
            parser.error("Resume uses its original reset states; omit --state_bank/--stand_checkpoint")
        if args.stand_checkpoint and args.state_bank:
            parser.error("Choose --state_bank or --stand_checkpoint")
        if args.max_iterations < 1:
            parser.error("--max_iterations must be positive")
        if args.init_biped and args.training_profile not in ("modes", "stand_hold"):
            parser.error("--init_biped is only valid for modes/stand_hold")
        if args.distill_teachers and args.training_profile != "modes":
            parser.error("--distill_teachers requires --training_profile modes")
        if any(getattr(args, name) != "latest" for name in ("teacher_stand", "teacher_biped", "teacher_return")) and not args.distill_teachers:
            parser.error("Teacher paths require --distill_teachers; resume uses saved teachers")
        if args.distill_iterations < 1 or args.teacher_anchor_iterations < 1 or not math.isfinite(args.teacher_anchor_coef) or args.teacher_anchor_coef < 0 or args.integration_eval_steps < 0:
            parser.error("Invalid distillation iteration/coefficient/evaluation settings")
    else:
        if args.steps < 0 or args.evaluation_seconds <= 0:
            parser.error("--steps must be nonnegative and --evaluation_seconds positive")
        if args.evaluate and args.training_profile not in ("biped", "quad_return", "quad_walk", "fall_recovery"):
            parser.error("--evaluate requires biped, quad_return, quad_walk, or fall_recovery")
        if args.plot and args.training_profile != "b2":
            parser.error("--plot requires --training_profile b2")
        if args.mode is not None and args.training_profile not in ("modes", "standup"):
            parser.error("--mode applies to modes or legacy standup; stand_hold always holds mode 1")
        if args.training_profile == "quad_return" and args.onnx and not args.state_bank:
            parser.error("quad_return ONNX requires --state_bank")
        if args.training_profile in ("quad_walk", "fall_recovery") and args.onnx:
            parser.error("Quadruped teachers currently require a checkpoint with saved task settings")
        if args.onnx and args.checkpoint:
            parser.error("Choose --onnx or --checkpoint, not both")
        if args.evaluate and (args.record_csv or args.plot):
            parser.error("--evaluate writes metrics via --evaluation_output; record a separate play run")
