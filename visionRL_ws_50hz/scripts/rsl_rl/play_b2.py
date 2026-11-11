"""Play a B2 parkour teacher, depth student, or exported teacher ONNX policy."""

import argparse
import sys
import time

import runtime
from isaaclab.app import AppLauncher
import cli_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=None,
                    help="Default 1; on --terrain defaults to 20 so every terrain type is visible.")
parser.add_argument("--terrain", action=argparse.BooleanOptionalAction, default=True,
                    help="Curriculum obstacle terrain (default). Use --no-terrain for a plain plane.")
parser.add_argument("--real-time", action="store_true")
parser.add_argument("--plot", action="store_true", help="Save robot-state plots beside the model.")
parser.add_argument("--plot-env", type=int, default=0, help="Environment index to record with --plot (default: 0).")
parser.add_argument("--hist_encoding", action="store_true")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--depth_checkpoint", default=None, help="Depth student .pt; --checkpoint selects its teacher.")
mode.add_argument("--onnx", default=None, help="Exported teacher policy.onnx path.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
if args_cli.depth_checkpoint:
    args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab_tasks.utils.hydra import hydra_task_config
import B2_Lab.tasks  # noqa: F401
from B2_Lab.tasks.direct.b2_lab.agents.vecenv_wrapper import RslRlVecEnvWrapper
from hydra_output import ModelHydraOutput
from policy_io import load_policy_bundle, replace_yaw


# ---- waypoint-goal visualization (Extreme-Parkour style) -------------------
GOAL_MARKER_Z_OFFSET = 0.25   # lift spheres above ground for visibility


def make_goal_markers():
    """Three sphere prototypes: reached (green), current target (red), pending (blue)."""
    cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/parkour_goals",
        markers={
            "reached": sim_utils.SphereCfg(
                radius=0.10,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.7, 0.1)),
            ),
            "current": sim_utils.SphereCfg(
                radius=0.16,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.15, 0.15)),
            ),
            "pending": sim_utils.SphereCfg(
                radius=0.10,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.35, 0.9)),
            ),
        },
    )
    return VisualizationMarkers(cfg)


def spread_envs_over_terrain(base_env):
    """Place envs across the full (difficulty x type) terrain grid so every terrain
    type is visible. Default IsaacLab curriculum assignment only shows type 0 (parkour)
    when num_envs < num_cols — e.g. nothing but parkour at num_envs=1."""
    ti = getattr(base_env, "_terrain", None)
    if ti is None or getattr(ti, "terrain_goals", None) is None or getattr(ti, "terrain_origins", None) is None:
        return
    n = base_env.num_envs
    num_rows, num_cols = ti.terrain_origins.shape[:2]
    idx = torch.arange(n, device=base_env.device)
    ti.terrain_types = (idx % num_cols).to(torch.long)                       # one per type, cycling
    ti.terrain_levels = (torch.div(idx, num_cols, rounding_mode="floor") % num_rows).to(torch.long)
    ti.env_origins[:] = ti.terrain_origins[ti.terrain_levels, ti.terrain_types]
    base_env._reset_idx(torch.arange(n, device=base_env.device))
    base_env.scene.write_data_to_sim()
    base_env.sim.forward()


def update_goal_markers(markers, base_env):
    # goal_positions: [N, G, 3] world; cur_goal_idx: [N]
    goals = base_env.goal_positions
    cur = base_env.cur_goal_idx
    n_envs, n_goals, _ = goals.shape
    translations = goals.reshape(-1, 3).clone()
    translations[:, 2] += GOAL_MARKER_Z_OFFSET
    gidx = torch.arange(n_goals, device=goals.device).unsqueeze(0).expand(n_envs, n_goals)
    # 0 = reached (passed), 1 = current target, 2 = pending
    marker_indices = torch.where(
        gidx < cur.unsqueeze(1), 0,
        torch.where(gidx == cur.unsqueeze(1), 1, 2),
    ).reshape(-1)
    markers.visualize(translations=translations, marker_indices=marker_indices)


def resolve_model(agent_cfg):
    if args_cli.onnx:
        return args_cli.onnx
    if args_cli.depth_checkpoint:
        return args_cli.depth_checkpoint
    return runtime.resolve_checkpoint(args_cli.checkpoint, args_cli.experiment_name,
                                      args_cli.load_run or agent_cfg.load_run, agent_cfg.load_checkpoint)


hydra_output = ModelHydraOutput("play_b2", resolve_model)


@hydra_task_config(runtime.TASK, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    model_path = hydra_output.model_path(agent_cfg)
    if args_cli.num_envs is None:
        # on terrain (teacher), show every type (num_cols=10) plus a couple of difficulty
        # levels; keep it at 1 for depth playback to avoid 20 cameras' memory cost.
        args_cli.num_envs = 20 if (args_cli.terrain and not args_cli.depth_checkpoint) else 1
    if args_cli.plot and not 0 <= args_cli.plot_env < args_cli.num_envs:
        parser.error(f"--plot-env must be in [0, {args_cli.num_envs})")
    env_cfg = runtime.configure_env(env_cfg, args_cli, depth=bool(args_cli.depth_checkpoint))
    env_cfg.terrain_curriculum = False
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    device = env_cfg.sim.device
    depth, session, teacher = None, None, None
    hist_encoding = args_cli.hist_encoding
    if args_cli.onnx:
        import onnxruntime as ort
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        if len(session.get_inputs()) != 1:
            raise ValueError("For vision playback, use --checkpoint and --depth_checkpoint instead of --onnx")
    else:
        bundle = load_policy_bundle(
            args_cli.checkpoint if args_cli.depth_checkpoint else model_path,
            model_path if args_cli.depth_checkpoint else None,
            device=device,
            hist_encoding=hist_encoding,
        )
        teacher, depth, hist_encoding = bundle.teacher, bundle.depth, bundle.hist_encoding
        if depth is not None:
            env_cfg.depth_height, env_cfg.depth_width = depth.depth_height, depth.depth_width
            env_cfg.depth_camera.height, env_cfg.depth_camera.width = depth.depth_height, depth.depth_width
            env_cfg.depth_near, env_cfg.depth_far = depth.depth_near, depth.depth_far
    env = RslRlVecEnvWrapper(gym.make(runtime.TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    logger = None
    try:
        goal_markers = make_goal_markers()
        if args_cli.terrain:
            spread_envs_over_terrain(env.unwrapped)
        if args_cli.plot:
            from play_logger import PlayLogger
            logger = PlayLogger(env.unwrapped, env_idx=args_cli.plot_env)
        _, extras = env.get_observations()
        step = 0
        while simulation_app.is_running():
            start = time.time()
            observations = extras["observations"]
            obs = observations["policy"]
            with torch.inference_mode():
                if session is not None:
                    actions = torch.from_numpy(session.run(None, {session.get_inputs()[0].name: obs.cpu().numpy()})[0]).to(device)
                elif depth is not None:
                    latent = depth(observations["depth"], observations["prop_obs"])
                    student_obs = replace_yaw(obs, latent[:, -2:])
                    actions = teacher.act_inference(student_obs, hist_encoding=hist_encoding, scan_latent=latent[:, :-2])
                else:
                    actions = teacher.act_inference(obs, hist_encoding=hist_encoding)
                _, _, dones, extras = env.step(actions)
                if depth is not None:
                    depth.reset(dones)
            update_goal_markers(goal_markers, env.unwrapped)
            step += 1
            if logger is not None:
                logger.log_step(step * env.unwrapped.step_dt, dones=dones)
            if args_cli.real_time:
                time.sleep(max(0.0, env.unwrapped.step_dt - (time.time() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if logger is not None:
                saved_dir = logger.save(str(model_path.parent), target_height=env_cfg.target_height)
                if saved_dir is not None:
                    print(f"[INFO] Playback plots and data: {saved_dir}")
        finally:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
