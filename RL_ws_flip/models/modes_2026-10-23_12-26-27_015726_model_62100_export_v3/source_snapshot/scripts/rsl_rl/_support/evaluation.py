"""Separate-axis biped evaluation, including terminal-state metrics."""
import json
import torch

@torch.inference_mode()
def evaluate(env, policy, seconds):
    cases = [("stop", [0, 0, 0]), ("forward", [.2, 0, 0]), ("backward", [-.2, 0, 0]),
             ("left", [0, .2, 0]), ("right", [0, -.2, 0]), ("turn_left", [0, 0, .2]), ("turn_right", [0, 0, -.2])]
    results = {}
    for name, command in cases:
        env.reset()
        total = {key: 0.0 for key in env._metric_sums}
        samples, failures, gait_samples, moving_samples = 0, 0, 0, 0
        # Capture terminal-state metrics before auto-reset clears episode sums.
        original = env._get_rewards

        def collect():
            nonlocal samples, gait_samples, moving_samples
            previous = {k: v.clone() for k, v in env._metric_sums.items()}
            reward = original()
            for k in total:
                total[k] += (env._metric_sums[k] - previous[k]).sum().item()
            samples += env.num_envs
            moving_samples += int((env.commands.norm(dim=-1) > 1e-3).sum().item())
            if env.cfg.gait_enabled:
                gait_samples += int(env._gait_active().sum().item())
            return reward

        env._get_rewards = collect
        try:
            with torch.inference_mode():
                for _ in range(max(1, round(seconds / env.step_dt))):
                    env.set_commands(command)
                    obs = env._get_observations()["policy"]
                    _, _, failed, _, _ = env.step(policy(obs))
                    failures += failed.sum().item()
        finally:
            env._get_rewards = original
        averages = {k: v / max(1, gait_samples if k.startswith('gait_') else
                             moving_samples if k.startswith('moving_') else samples)
                    for k, v in total.items()}
        results[name] = {"command": command, "failures": failures,
                         "samples": samples, "gait_samples": gait_samples, **averages}
        print(f"[EVALUATION] {name}: {json.dumps(results[name])}", flush=True)
    return results
