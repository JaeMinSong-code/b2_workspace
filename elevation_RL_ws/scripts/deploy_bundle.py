"""ONNX deployment bundle for the elevation policy (schema pkiro_b2_elevation).

Layout:
    policy.onnx          50 Hz actor:  observations[1,762] -> actions[1,12]
    policy.pt            same network as TorchScript
    obs_mean.txt/obs_std.txt   identity normalization (disabled)
    params/env.yaml      deployment contract + training environment snapshot
    params/agent.yaml    PPO runner config of the run
    golden.npz           reference observations/actions for C++ parity tests
"""

from datetime import datetime, timezone
from pathlib import Path
import re
import shutil

import numpy as np
import torch
import yaml

from policy_io import ConstraintInference, ElevationInference, observation_dim


# Isaac articulation order of b2_flatten.usd (type-major); play.py asserts this
# against the live articulation.
JOINT_ORDER = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
]


class _TagTolerantLoader(yaml.SafeLoader):
    """Read IsaacLab env.yaml dumps that contain !!python/* tags."""


def _construct_tagged(loader, suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


_TagTolerantLoader.add_multi_constructor("tag:yaml.org,2002:python/", _construct_tagged)


def load_env_yaml(path):
    return yaml.load(Path(path).read_text(), Loader=_TagTolerantLoader)


def _joint_value(patterns, name):
    for pattern, value in patterns.items():
        if re.fullmatch(pattern, name):
            return float(value)
    raise KeyError(f"No default joint position pattern matches {name}")


def height_scan_contract(env, offset, size):
    """Describe the simulated height scan so an elevation map can reproduce it."""
    scanner = env["height_scanner"]
    pattern = scanner["pattern_cfg"]
    scan = env.get("scan") or {}
    resolution = float(pattern["resolution"])
    extent = [float(v) for v in pattern["size"]]
    ordering = pattern.get("ordering", "xy")
    counts = [round(e / resolution) + 1 for e in extent]
    if counts[0] * counts[1] != size:
        raise ValueError(f"height_scanner grid {counts} does not match the policy scan size {size}")
    fast, slow = ("x", "y") if ordering == "xy" else ("y", "x")
    return {
        "name": "height_scan", "offset": offset, "size": size,
        "frame": "origin at base_link, x/y rotated by base yaw only (gravity-aligned)",
        "grid": {"resolution_m": resolution, "size_m": extent, "points": counts,
                 "x_m": [-extent[0] / 2, extent[0] / 2], "y_m": [-extent[1] / 2, extent[1] / 2]},
        "order": f"row-major, {fast} fastest: index = i_{slow} * {counts[0 if fast == 'x' else 1]} + i_{fast}; "
                 "both axes ascend from the negative edge",
        "value": "clip(base_link_z - ground_z - 0.5, -1, 1) with world z in metres",
        "sampling": "nearest 5 cm map cell at the latest base pose, every policy step; base z from the "
                    "odometry the map was built with",
        "unobserved_cells": "fill each connected unobserved region with the lowest height on its border, "
                            "on the 5 cm grid, before taking every second point",
        "noise_in_training": dict(scan) if scan.get("enabled") else "none",
        "reference": "docs/height_scan_model.md",
    }


def deployment_contract(env, policy, source):
    p = policy.num_prop
    scan_off = p
    vel_off = scan_off + policy.num_scan
    priv_off = vel_off + policy.num_priv
    hist_off = priv_off + policy.num_priv_latent
    size = hist_off + policy.num_hist * p
    if int(env["num_proprio"]) != p or int(env["num_observations"]) != size:
        raise ValueError("env.yaml observation layout does not match the policy")
    defaults = [_joint_value(env["robot"]["init_state"]["joint_pos"], n) for n in JOINT_ORDER]
    scale = [env["action_scale"] * (env["hip_roll_action_scale_factor"] if "_hip_" in n else 1.0)
             for n in JOINT_ORDER]
    physics_dt = float(env["sim"]["dt"])
    decimation = int(env["decimation"])
    actuator = env["robot"]["actuators"]["legs"]
    commands = env["commands"]
    gait = env["gait"]
    return {
        "schema": "pkiro_b2_elevation",
        "schema_version": 1,
        "source": dict(source, exported_at_utc=datetime.now(timezone.utc).isoformat()),
        "model": {"file": "policy.onnx", "inputs": ["observations"], "outputs": ["actions"],
                  "latent": ("velocity and latent estimated from proprio_history" if isinstance(policy, ConstraintInference)
                             else "privileged latent is estimated from proprio_history inside the model")},
        "control": {"policy_dt": physics_dt * decimation, "physics_dt": physics_dt, "decimation": decimation},
        "observation": {
            "dim": size,
            "proprio_dim": p,
            "layout": [
                {"name": "base_angular_velocity", "offset": 0, "size": 3, "scale": 0.25, "frame": "body"},
                {"name": "projected_gravity", "offset": 3, "size": 3, "scale": 1.0, "frame": "body"},
                {"name": "velocity_command", "offset": 6, "size": 3, "scale": 1.0, "frame": "body",
                 "note": "[vx m/s, vy m/s, wz rad/s]"},
                {"name": "joint_position_relative", "offset": 9, "size": 12, "scale": 1.0},
                {"name": "joint_velocity", "offset": 21, "size": 12, "scale": 0.05},
                {"name": "previous_action", "offset": 33, "size": 12, "scale": 1.0,
                 "note": "raw policy output after clip"},
                {"name": "gait_clock", "offset": 45, "size": 4,
                 "note": "[FL, FR, RL, RR], see the gait section"},
                height_scan_contract(env, scan_off, policy.num_scan),
                {"name": "base_linear_velocity", "offset": vel_off, "size": policy.num_priv, "scale": 2.0,
                 "frame": "body", "source": "ignored; fill zeros" if isinstance(policy, ConstraintInference) else "state estimator"},
                {"name": "privileged", "offset": priv_off, "size": policy.num_priv_latent, "fill": 0.0,
                 "note": "ignored by the exported model"},
                {"name": "proprio_history", "offset": hist_off, "size": policy.num_hist * p,
                 "length": policy.num_hist, "order": "oldest_to_newest",
                 "reset": "fill every slot with the current proprio frame on RL entry"},
            ],
        },
        "action": {
            "dimension": 12,
            "joint_order": JOINT_ORDER,
            "clip": 10.0,
            "scale": scale,
            "default_joint_position": defaults,
            "use_default_offset": True,
            "stiffness": float(actuator["stiffness"]),
            "damping": float(actuator["damping"]),
        },
        "gait": {
            "frequency_hz": float(gait["frequency_hz"]),
            "stance_fraction": float(gait["stance_fraction"]),
            "phase_offsets": [float(v) for v in gait["phase_offset"]],
            "foot_order": ["FL", "FR", "RL", "RR"],
            "zero_command_threshold": float(gait["zero_command_threshold"]),
            "update": "before building each observation: t=(t+dt*frequency_hz)%1; phase_i=(t+offset_i)%1; "
                      "standing = all(|cmd| < zero_command_threshold); "
                      "latch_i = standing and (latch_i or phase_i < 0.05); if latch_i: phase_i=0. Reset: t=0, latch=false",
            "clock": "s = stance_fraction; w = phase*0.5/s if phase < s else 0.5 + (phase-s)*0.5/(1-s); clock_i = sin(2*pi*w)",
        },
        "command": {"mode": "body_velocity",
                    "range": {name: [float(v) for v in commands[name]] for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z")},
                    "note": "Commands outside the ranges are out of distribution."},
        "normalization": {"enabled": False, "mean_file": "obs_mean.txt", "std_file": "obs_std.txt"},
    }


def export_deploy_bundle(policy, output_dir, env_yaml, *, checkpoint=None, golden_steps=30):
    """Write the bundle and return (directory, max |ONNX - PyTorch| over the golden set)."""
    import onnxruntime as ort

    policy = policy.cpu().eval()
    output_dir = Path(output_dir)
    (output_dir / "params").mkdir(parents=True, exist_ok=True)
    env = load_env_yaml(env_yaml)
    contract = deployment_contract(env, policy, {"checkpoint": str(checkpoint or ""), "env_yaml": str(env_yaml)})

    size = observation_dim(policy)
    model = policy if isinstance(policy, ConstraintInference) else ElevationInference(policy).eval()
    example = torch.zeros(1, size)
    with torch.inference_mode():
        torch.jit.trace(model, example).save(str(output_dir / "policy.pt"))
    torch.onnx.export(model, (example,), str(output_dir / "policy.onnx"), opset_version=17,
                      input_names=["observations"], output_names=["actions"],
                      dynamic_axes={"observations": {0: "batch"}, "actions": {0: "batch"}},
                      do_constant_folding=True, dynamo=False)

    # Golden set + parity against the training network's deployment path.
    observations = torch.randn(golden_steps, size, generator=torch.Generator().manual_seed(3)) * 0.5
    with torch.inference_mode():
        expected = policy.act_inference(observations, hist_encoding=True).numpy()
    session = ort.InferenceSession(str(output_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
    actual = np.concatenate([session.run(None, {"observations": row[None]})[0] for row in observations.numpy()])
    error = float(np.abs(actual - expected).max())
    if error > 1e-4:
        raise RuntimeError(f"ONNX parity failed: max_abs_error={error}")
    np.savez_compressed(output_dir / "golden.npz", observations=observations.numpy(), actions=expected)

    config = {"deployment": contract,
              "actions": {"joint_pos": {"joint_order": JOINT_ORDER, "use_default_offset": True}},
              "training_environment": env}
    (output_dir / "params" / "env.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    agent_yaml = Path(env_yaml).with_name("agent.yaml")
    if agent_yaml.is_file():
        shutil.copyfile(agent_yaml, output_dir / "params" / "agent.yaml")
    for name, value in (("obs_mean.txt", 0.0), ("obs_std.txt", 1.0)):
        (output_dir / name).write_text("".join(f"{value:.18e}\n" for _ in range(size)))
    return output_dir, error
