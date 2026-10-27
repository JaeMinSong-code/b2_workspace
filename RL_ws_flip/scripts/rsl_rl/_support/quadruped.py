"""Quadruped teacher preparation, checkpoint contracts, and episode-aware evaluation."""
from datetime import datetime
from pathlib import Path
import json
import shutil
import subprocess
import sys

PROFILES = ("quad_walk", "fall_recovery")


def bank_for_checkpoint(checkpoint):
    path = Path(checkpoint).resolve().parent / "params/fallen_states.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Recovery checkpoint requires its original bank: {path}")
    return path


def prepare_training(args):
    from .profiles import log_root, SCRIPT_DIR
    root = Path(args.log_root) if args.log_root else log_root(args.training_profile)
    run = root.resolve() / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    output = run / "params/fallen_states.pt"
    output.parent.mkdir(parents=True)
    source = bank_for_checkpoint(args.resume_path) if args.resume_path else Path(args.state_bank).resolve() if args.state_bank else None
    if source:
        shutil.copy2(source, output)
        if source.with_suffix(".json").is_file():
            shutil.copy2(source.with_suffix(".json"), output.with_suffix(".json"))
    else:
        result = subprocess.run([sys.executable, "-u", "-m", "_support.collect_fallen_states", "--output", str(output),
                                 "--device", args.device, "--seed", str(args.seed), "--headless"], cwd=SCRIPT_DIR)
        if result.returncode or not output.is_file():
            raise RuntimeError("Fallen-state collection failed; training was not started")
    # Validate before loading another simulator, including banks supplied by the user.
    import torch
    bank = torch.load(output, map_location="cpu", weights_only=False)
    if bank.get("source_profile") != "fall_recovery":
        raise ValueError("Expected a fallen-state bank")
    args.state_bank, args.prepared_run = str(output), str(run)


def restore_configuration(cfg, agent, checkpoint, profile):
    """Same-profile checkpoints restore task tuning; reject a changed control contract."""
    from .teachers import read_config, contract, assert_contract, sha256
    directory = Path(checkpoint).resolve().parent / "params"
    saved, saved_agent = read_config(directory / "env.yaml"), read_config(directory / "agent.yaml")
    if saved.get("training_profile") != profile:
        raise ValueError(f"Checkpoint profile {saved.get('training_profile')} differs from {profile}")
    assert_contract(contract(saved, saved_agent), contract(cfg.to_dict(), dict(agent.to_dict(), clip_actions=agent.clip_actions)), profile)
    for key, value in saved.items():
        if (key.startswith(("quad_", "recovery_")) and key not in ("recovery_states_path", "recovery_collect")) or key in (
            "episode_length_s", "linear_tracking_variance", "yaw_tracking_variance", "command_resampling_time", "zero_cmd_prob",
            "cmd_lin_vel_x", "cmd_lin_vel_y", "cmd_yaw", "lin_vel_scale", "yaw_rate_scale", "fail_duration_s", "failure_scale",
            "joint_torque_scale", "joint_accel_scale", "action_rate_scale", "joint_pos_limit_scale", "joint_vel_limit_scale",
            "joint_torque_limit_scale", "base_contact_scale", "undesired_contact_scale", "safety_weight", "contact_force_threshold"):
            if not hasattr(cfg, key):
                raise ValueError(f"Unknown saved quadruped setting: {key}")
            setattr(cfg, key, value)
    agent.policy = saved_agent["policy"]
    agent.algorithm = saved_agent["algorithm"]
    agent.num_steps_per_env = saved_agent["num_steps_per_env"]
    if saved.get("gait_enabled") or saved["observation_space"] != 48:
        raise ValueError("Quadruped teacher must use the common 48-observation contract")
    manifest = directory / "teacher_contract.json"
    if profile == "fall_recovery" and manifest.is_file():
        expected_hash = json.loads(manifest.read_text())["fallen_states_sha256"]
        if sha256(cfg.recovery_states_path) != expected_hash:
            raise ValueError("Fallen-state bank differs from the checkpoint's recorded SHA256")


def runner_class():
    from rsl_rl.runners import OnPolicyRunner

    class QuadrupedRunner(OnPolicyRunner):
        def save(self, path, infos=None):
            super().save(path, {"quadruped_teacher": self.env.unwrapped.teacher_state(),
                                "quadruped_learning_rate": self.alg.learning_rate})

        def load(self, path, load_optimizer=True):
            infos = super().load(path, load_optimizer=load_optimizer)
            if infos and "quadruped_teacher" in infos:
                self.env.unwrapped.restore_teacher_state(infos["quadruped_teacher"])
            if load_optimizer:
                # Base runner stores the last completed iteration, not the next one.
                self.current_learning_iteration += 1
                if infos and "quadruped_learning_rate" in infos:
                    self.alg.learning_rate = infos["quadruped_learning_rate"]
                else:
                    self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
                # Wrapper construction resets before load; resample with the restored curriculum.
                self.env.reset()
            return infos

    return QuadrupedRunner


def write_contract(run, cfg, agent, env):
    """Record actual action and observation references, not only nominal config names."""
    from .teachers import contract, sha256
    from importlib.metadata import version, PackageNotFoundError
    data = contract(cfg.to_dict(), dict(agent.to_dict(), clip_actions=agent.clip_actions))
    data.update(profile=cfg.training_profile, actor_width=48, critic_width=56,
                action_reference=env._quad_pose[0].cpu().tolist(),
                observation_joint_reference=env._robot.data.default_joint_pos[0].cpu().tolist(),
                observation_fields=["angular_velocity*0.25", "projected_gravity", "q-observation_reference", "qd*0.05",
                                    "previous_action", "alpha,beta,is_standing", "vx,vy,wz_command"],
                velocity_frame="body x,y; body z yaw", pose_blend=False)
    data["python_version"] = sys.version
    data["package_versions"] = {}
    for package in ("torch", "isaaclab", "isaacsim", "gymnasium", "numpy"):
        try:
            data["package_versions"][package] = version(package)
        except PackageNotFoundError:
            data["package_versions"][package] = None
    if cfg.training_profile == "fall_recovery":
        data["fallen_states_sha256"] = sha256(cfg.recovery_states_path)
    from .profiles import REPO_ROOT
    directories = ["source/B2_Lab/B2_Lab/tasks/direct/b2_quadruped", "scripts/rsl_rl/_support",
                   "source/rsl_rl_multi_critic/rsl_rl"]
    files = [p for name in directories for p in (REPO_ROOT / name).rglob("*.py")]
    files += [REPO_ROOT / name for name in (
        "scripts/rsl_rl/cli_args.py", "scripts/rsl_rl/train_modes.py", "scripts/rsl_rl/play_modes.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_standup/b2_standup_env.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_standup/b2_standup_env_cfg.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_standup/agents/vecenv_wrapper.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_standup/agents/rsl_rl_ppo_cfg.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_biped_walk/b2_biped_walk_env.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_biped_walk/b2_biped_walk_env_cfg.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_biped_walk/gait.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_biped_walk/agents/rsl_rl_ppo_cfg.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_modes/standing_states.py",
        "source/B2_Lab/B2_Lab/tasks/direct/b2_lab/mdp_events.py",
        "source/B2_Lab/B2_Lab/robots/B2_robot.py")]
    hashes = {}
    for source in files:
        relative = source.relative_to(REPO_ROOT)
        destination = Path(run) / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        hashes[str(relative)] = sha256(destination)
    data["source_sha256"] = hashes
    destination = Path(run) / "params/teacher_contract.json"
    destination.write_text(json.dumps(data, indent=2))


def evaluate(wrapped, policy, seconds, seed=42):
    """One fixed-seed trial per robot/case; exclude all post-reset samples."""
    import torch
    env = wrapped.unwrapped
    from B2_Lab.tasks.direct.b2_quadruped.logic import FALL_CLASSES
    cases = ([(name, None) for name in FALL_CLASSES] if env.recovery else [
        ("stop", [0, 0, 0]), ("forward", [.2, 0, 0]), ("backward", [-.2, 0, 0]),
        ("left", [0, .2, 0]), ("right", [0, -.2, 0]), ("turn_left", [0, 0, .2]), ("turn_right", [0, 0, -.2])])
    results = {}
    original = env._get_rewards
    old_curriculum, old_resampling = env.cfg.recovery_curriculum, env.cfg.command_resampling
    env.cfg.recovery_curriculum = env.cfg.command_resampling = False
    try:
        with torch.inference_mode():
            for case, (name, command) in enumerate(cases):
                env._evaluation_class = case if env.recovery else None
                torch.manual_seed(seed)
                wrapped.reset()
                alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
                succeeded, held = torch.zeros_like(alive), torch.zeros_like(alive)
                times = torch.zeros(env.num_envs, device=env.device)
                failures = failures_before_recovery = timeouts = samples = 0
                sums = {k: 0.0 for k in env._metric_sums}

                def collect():
                    nonlocal samples
                    reward = original()
                    # Rewards run before auto-reset, so terminal states are included.
                    for key in sums:
                        sums[key] += env._last_metrics[key][alive].sum().item()
                    samples += int(alive.sum())
                    newly = alive & env._new_success
                    succeeded[newly] = True
                    times[newly] = env._elapsed[newly]
                    held[alive & env._new_hold] = True
                    return reward

                env._get_rewards = collect
                steps = max(1, round(seconds / env.step_dt))
                if env.recovery:
                    steps = max(steps, env.max_episode_length)
                for _ in range(steps):
                    env.set_commands(command if command is not None else [0, 0, 0])
                    wrapped.step(policy(wrapped.get_observations()[0]))
                    failures += int((alive & env.reset_terminated).sum())
                    failures_before_recovery += int((alive & env.reset_terminated & ~succeeded).sum())
                    timeouts += int((alive & env.reset_time_outs).sum())
                    alive &= ~env.reset_buf
                    if not alive.any():
                        break
                result = {"trials": env.num_envs, "samples": samples, "failures": failures,
                          "episode_timeouts": timeouts, "censored_trials": int(alive.sum()),
                          **{key: value / max(1, samples) for key, value in sums.items()}}
                if env.recovery:
                    result.update(successes=int(succeeded.sum()), success_rate=float(succeeded.float().mean()),
                                  failures_before_recovery=failures_before_recovery,
                                  mean_recovery_time=float(times[succeeded].mean()) if succeeded.any() else None,
                                  hold_passed=int(held.sum()), hold_rate_per_success=float(held.sum() / succeeded.sum()) if succeeded.any() else None)
                else:
                    result["command"] = command
                results[name] = result
                print(f"[EVALUATION] {name}: {json.dumps(result)}", flush=True)
    finally:
        env._get_rewards = original
        env._evaluation_class = None
        env.cfg.recovery_curriculum, env.cfg.command_resampling = old_curriculum, old_resampling
    return results
