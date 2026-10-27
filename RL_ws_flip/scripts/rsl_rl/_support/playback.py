"""Shared simulation playback, optional ONNX inference and recording."""
import json
from pathlib import Path
from types import SimpleNamespace
import time
import torch
from .biped import BipedController, latest_checkpoint
from .modes import ModesController
from .profiles import configuration, log_root


def play(args, app):
    import gymnasium as gym
    import B2_Lab.tasks  # noqa: F401
    from rsl_rl.runners import OnPolicyRunner

    profile = args.training_profile
    checkpoint = None if args.onnx else Path(args.checkpoint) if args.checkpoint else latest_checkpoint(args.log_root or log_root(profile, args.rsl_rl_type))
    if profile == "quad_return" and not args.state_bank:
        from .quad_return import bank_for_checkpoint
        args.state_bank = str(bank_for_checkpoint(checkpoint))
    if profile == "biped" and checkpoint is not None and not args.state_bank:
        from .quad_return import biped_bank_for_checkpoint
        bank = biped_bank_for_checkpoint(checkpoint)
        args.state_bank = str(bank) if bank else None
    if profile == "fall_recovery" and not args.state_bank:
        from .quadruped import bank_for_checkpoint
        args.state_bank = str(bank_for_checkpoint(checkpoint))
    cfg, agent, task, Wrapper = configuration(args, play=True)
    if checkpoint is not None:
        if profile in ("quad_walk", "fall_recovery"):
            from .quadruped import restore_configuration
            restore_configuration(cfg, agent, checkpoint, profile)
        from .gait_config import restore_gait
        restore_gait(cfg, checkpoint, profile)
    if profile == "fall_recovery":
        # Manual playback also covers every fall class, regardless of training stage.
        cfg.recovery_curriculum = False
    wrapped = Wrapper(gym.make(task, cfg=cfg), agent.clip_actions)
    env = wrapped.unwrapped
    subscription = None
    recorder = logger = None
    try:
        if args.onnx:
            import onnxruntime as ort
            session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
            input_meta = session.get_inputs()[0]
            expected = cfg.num_proprio * cfg.num_history_len if profile == "b2" else wrapped.num_obs
            if len(session.get_inputs()) != 1 or len(input_meta.shape) != 2 or input_meta.shape[1] != expected:
                raise ValueError(f"ONNX input must be [batch,{expected}] for profile {profile}, got {input_meta.shape}")

            def policy(obs):
                return torch.as_tensor(session.run(None, {input_meta.name: obs.cpu().numpy()})[0], device=env.device)
            runner = None
        else:
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=env.device)
            runner.load(str(checkpoint), load_optimizer=False)
            policy = runner.get_inference_policy(device=env.device)
        print(f"[INFO] Profile={profile}, model={Path(args.onnx or checkpoint).resolve()}", flush=True)
        if args.evaluate:
            if profile in ("quad_walk", "fall_recovery"):
                from .quadruped import evaluate
                results = evaluate(wrapped, policy, args.evaluation_seconds, args.seed)
            elif profile == "quad_return":
                from .quad_return import evaluate
                results = evaluate(wrapped, policy, args.evaluation_seconds)
            else:
                from .evaluation import evaluate
                results = evaluate(env, policy, args.evaluation_seconds)
            result = {"model": str(args.onnx or checkpoint), "profile": profile, "results": results}
            if args.evaluation_output:
                out = Path(args.evaluation_output)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result, indent=2))
            print("[EVALUATION COMPLETE] Profile evaluation finished.", flush=True)
            return

        mode = args.mode if args.mode is not None else 3
        if profile in ("modes", "stand_hold", "quad_return", "standup"):
            ctrl_cfg = cfg if profile != "standup" else SimpleNamespace(
                cmd_lin_vel_x=cfg.cmd_lin_vel_x, cmd_lin_vel_y=cfg.cmd_lin_vel_y,
                cmd_yaw=cfg.cmd_yaw, training_profile="standup")
            ctrl = ModesController(ctrl_cfg, 1 if profile == "stand_hold" else mode, args.vx, args.vy, args.wz)
            if profile in ("stand_hold", "quad_return"):
                ctrl.command = [0.0, 0.0, 0.0]
        else:
            ctrl_cfg = cfg
            if profile == "fall_recovery":
                ctrl_cfg = SimpleNamespace(cmd_lin_vel_x=(0, 0), cmd_lin_vel_y=(0, 0), cmd_yaw=(0, 0))
            if profile == "b2":
                ctrl_cfg = SimpleNamespace(cmd_lin_vel_x=cfg.commands.ranges.lin_vel_x,
                                           cmd_lin_vel_y=cfg.commands.ranges.lin_vel_y,
                                           cmd_yaw=cfg.commands.ranges.ang_vel_yaw)
            ctrl = BipedController(ctrl_cfg, args.vx, args.vy, args.wz)
        if profile == "b2":
            # Commands are supplied manually; never resample them inside step().
            def resample(ids):
                env._commands[ids] = torch.tensor(ctrl.command, device=env.device)
            env._resample_commands = resample
            _, extras = wrapped.get_observations()
            b2_obs = extras["observations"]
        if not args.headless:
            import carb
            import omni.appwindow
            iface = carb.input.acquire_input_interface()
            keyboard = omni.appwindow.get_default_app_window().get_keyboard()
            subscription = iface.subscribe_to_keyboard_events(keyboard, ctrl.on_key)
        if profile == "fall_recovery":
            print("[INFO] fall_recovery: recover to four feet and hold; velocity commands fixed at zero.")
        elif profile in ("quad_walk", "biped", "b2"):
            print("[INFO] W/S A/D Q/E: velocity, X: zero.")
        else:
            print("[INFO] W/S A/D Q/E: velocity, X: zero. modes: 1=rise/hold, 2=walk, 3=quad hold.")
        if profile == "stand_hold":
            print("[INFO] stand_hold: mode 1 fixed, commands zero.")
        if profile == "quad_return":
            print("[INFO] quad_return: learned standing reset, mode 3 fixed, commands zero.")
        if args.record_csv:
            from .recording import Recorder
            recorder = Recorder(args.record_csv, env)
        if args.plot:
            from .plotting import PlayLogger
            logger = PlayLogger(env)
        with torch.inference_mode():
            step = 0
            while app.is_running() and (args.steps == 0 or step < args.steps):
                started = time.monotonic()
                if profile in ("modes", "stand_hold", "quad_return"):
                    if ctrl.mode_dirty:
                        env.set_mode(ctrl.mode)
                        ctrl.mode_dirty = False
                    env.set_commands(ctrl.command)
                elif profile == "standup":
                    env.is_standing[:] = float(ctrl.mode != 3)
                    env.commands[:] = torch.tensor(ctrl.command if ctrl.mode == 2 else [0, 0, 0], device=env.device)
                elif profile in ("biped", "quad_walk", "fall_recovery"):
                    env.set_commands(ctrl.command)
                else:
                    env._commands[:] = torch.tensor(ctrl.command, device=env.device)
                    # Do not call _get_observations twice: it pushes B2 history.
                    # Refresh only the command features of the latest sample.
                    cmd = env._commands * env.commands_scale
                    b2_obs["prop_obs"][:, 6:9] = cmd
                    b2_obs["prop_obs_history"][:, -cfg.num_proprio + 6:-cfg.num_proprio + 9] = cmd
                    env.obs_history_buf[:, -1, 6:9] = cmd
                if profile == "b2":
                    history = b2_obs["prop_obs_history"]
                    if args.onnx:
                        actions = policy(history)
                    else:
                        aux = runner.alg.aux_networks
                        if args.encoder == "cenet":
                            velocity, latent = aux.cenet_infer(history)
                        else:
                            velocity = aux.infer_velocity(history)
                            latent = aux.infer_priv_latent(history)
                        actions = policy(torch.cat((b2_obs["prop_obs"], velocity, latent), dim=-1))
                else:
                    obs, _ = wrapped.get_observations()
                    actions = policy(obs)
                # Record the pre-action state so terminal resets do not mix episodes.
                if recorder:
                    recorder.record(step, env, ctrl.command, actions)
                if logger:
                    logger.log_step(step * env.step_dt, b2_obs["prop_obs"], actions)
                result = wrapped.step(actions)
                done = result[-2]
                if profile == "b2":
                    b2_obs = result[-1]["observations"]
                elif profile in ("modes", "stand_hold", "quad_return"):
                    reset_ids = done.nonzero(as_tuple=False).flatten()
                    if len(reset_ids):
                        env.set_mode(ctrl.mode, reset_ids)
                step += 1
                if args.real_time:
                    time.sleep(max(0.0, env.step_dt - (time.monotonic() - started)))
        print(f"[PLAY COMPLETE] Profile={profile}, steps={step}", flush=True)
    finally:
        if subscription is not None:
            iface.unsubscribe_to_keyboard_events(keyboard, subscription)
        if recorder:
            recorder.close()
        if logger:
            logger.save(str(Path(args.onnx or checkpoint).parent / "play_plots"))
        wrapped.close()
