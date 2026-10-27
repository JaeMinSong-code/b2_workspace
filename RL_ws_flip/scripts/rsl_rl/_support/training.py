"""Shared training lifecycle; algorithms and task reward functions stay unchanged."""
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path


def train(args):
    import gymnasium as gym
    import torch
    import B2_Lab.tasks  # noqa: F401
    from isaaclab.utils.io import dump_yaml
    from rsl_rl.runners import OnPolicyRunner
    from .profiles import configuration, log_root
    from .biped import latest_checkpoint
    from .modes import initialize_biped_actor

    cfg, agent, task, Wrapper = configuration(args)
    agent.max_iterations = args.max_iterations
    if hasattr(agent, "seed"):
        agent.seed = args.seed
    root = Path(args.log_root) if args.log_root else log_root(args.training_profile, args.rsl_rl_type)
    run = Path(args.prepared_run) if getattr(args, "prepared_run", None) else root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    resume_integration = None
    if args.resume_path:
        if args.training_profile in ("quad_walk", "fall_recovery"):
            from .quadruped import restore_configuration
            restore_configuration(cfg, agent, args.resume_path, args.training_profile)
        from .gait_config import restore_gait
        restore_gait(cfg, args.resume_path, args.training_profile)
        resume_integration = torch.load(args.resume_path, map_location='cpu', weights_only=False).get('integration')
    integrated = args.distill_teachers or resume_integration is not None
    if integrated and args.training_profile != 'modes':
        raise ValueError('Multi-teacher checkpoints must resume with training_profile modes')
    if integrated:
        from .teachers import prepare_teachers
        from .multi_teacher import MultiTeacherRunner
        manifest = prepare_teachers(args, run, cfg, agent, resume_integration)
        settings = resume_integration['settings'] if resume_integration else dict(
            distill_iterations=args.distill_iterations, anchor_coefficient=args.teacher_anchor_coef,
            anchor_iterations=args.teacher_anchor_iterations, evaluation_steps=args.integration_eval_steps)
    source = latest_checkpoint() if args.init_biped == "latest" else args.init_biped
    if source and args.training_profile == "modes":
        from .gait_config import restore_gait, apply_gait, gait_settings
        restore_gait(cfg, source, "biped")
        apply_gait(cfg, gait_settings(cfg.to_dict()), modes=True)
    env = Wrapper(gym.make(task, cfg=cfg), agent.clip_actions)
    runner = None
    try:
        dump_yaml(str(run / "params/env.yaml"), cfg)
        dump_yaml(str(run / "params/agent.yaml"), asdict(agent) if is_dataclass(agent) else agent.to_dict())
        dump_yaml(str(run / "params/initialization.yaml"), {"profile": args.training_profile, "biped_actor": str(source) if source else None, "resume": args.resume_path, "standing_states": getattr(cfg, "standing_states_path", None)})
        if args.training_profile in ("quad_walk", "fall_recovery"):
            from .quadruped import write_contract
            write_contract(run, cfg, agent, env.unwrapped)
        if integrated:
            runner = MultiTeacherRunner(env, agent.to_dict(), log_dir=str(run), device=env.device,
                                        manifest=manifest, settings=settings)
            if not args.resume_path:
                runner.initialize_student()
            dump_yaml(str(run / 'params/integration.yaml'), settings)
        else:
            Runner = OnPolicyRunner
            if args.training_profile in ("quad_walk", "fall_recovery"):
                from .quadruped import runner_class
                Runner = runner_class()
            runner = Runner(env, agent.to_dict(), log_dir=str(run), device=env.device)
        if hasattr(runner, "add_git_repo_to_log"):
            runner.add_git_repo_to_log(__file__)
        if source:
            initialize_biped_actor(runner.alg.policy, str(source))
            print(f"[INFO] Initialized actor from {source}; critics/optimizer start fresh.")
        elif args.resume_path:
            runner.load(args.resume_path)
        print(f"[INFO] Profile={args.training_profile}, log={run.resolve()}", flush=True)
        runner.learn(args.max_iterations, init_at_random_ep_len=args.training_profile not in ("quad_return", "fall_recovery") and not integrated)
        print("[TRAIN COMPLETE] Checkpoint saved.", flush=True)
    finally:
        if runner is not None and getattr(runner, "writer", None) is not None:
            runner.writer.flush()
            runner.writer.close()
        env.close()
