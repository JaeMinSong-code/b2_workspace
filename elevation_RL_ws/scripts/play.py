"""Play a trained B2 elevation policy (checkpoint or exported ONNX) in Isaac Sim."""

import argparse
from pathlib import Path
import time

import common
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=None,
                    help="Default: a small terrain with one tile per type on 5 levels and one robot per tile "
                         "(1 robot on a plane). Giving a number keeps the full training terrain.")
parser.add_argument("--level", type=int, choices=range(10), default=None,
                    help="Pin every terrain to difficulty level 0..9 (default: spread over levels).")
parser.add_argument("--cmd", type=float, nargs=3, default=None, metavar=("VX", "VY", "WZ"),
                    help="Fixed velocity command [m/s, m/s, rad/s] (default: random commands as in training).")
parser.add_argument("--real-time", action="store_true")
parser.add_argument("--seconds", type=float, default=None, help="Stop after this much simulated time (default: run until closed).")
parser.add_argument("--plot", action="store_true", help="Save robot-state plots beside the model.")
parser.add_argument("--plot-env", type=int, default=0, help="Environment index to record with --plot (default: 0).")
parser.add_argument("--latent", choices=("history", "privileged"), default="history",
                    help="history: deployable path (history encoder, default). privileged: training path (priv encoder).")
parser.add_argument("--onnx", default=None, help="Exported policy.onnx; overrides --checkpoint.")
parser.add_argument("--cam-env", type=int, default=0,
                    help="GUI: env the camera starts on. Keys N/B next/prev env, R re-centre, V overview; mouse stays free.")
parser.add_argument("--cam-offset", type=float, nargs=3, default=(-6.0, -5.0, 4.0),
                    help="Camera position relative to the selected robot root, world axes [m].")
common.add_run_args(parser)
common.add_env_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from b2_elevation.agent_cfg import B2ElevationPPORunnerCfg
from b2_elevation.env_cfg import B2ElevationEnvCfg
from b2_elevation.vecenv_wrapper import RslRlVecEnvWrapper
from deploy_bundle import JOINT_ORDER
from policy_io import load_policy


class EnvCamera:
    """Jump the viewport to one robot on key press, then leave the mouse camera free (no tracking).

    Keys: N / B = next / previous env, R = re-centre on the current env, V = overview.
    """

    def __init__(self, base_env, env_index, eye):
        self.env = base_env
        self.index = env_index % base_env.num_envs
        self.eye = tuple(eye)
        self._subscription = None
        if not base_env.sim.has_gui():
            return
        controller = getattr(base_env, "viewport_camera_controller", None)
        if controller is not None:
            # Stop Isaac Lab's own per-frame camera updates; the user owns the camera.
            controller.update_view_to_world()
        self.jump()
        import carb
        import omni.appwindow
        self._input = carb.input.acquire_input_interface()
        keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._subscription = self._input.subscribe_to_keyboard_events(keyboard, self._on_key)
        print(f"[INFO] Camera at env {self.index}/{base_env.num_envs - 1}. "
              "Keys: N next, B previous, R re-centre, V overview (mouse camera stays free)", flush=True)

    def jump(self):
        root = self.env._robot.data.root_pos_w[self.index].tolist()
        eye = [root[i] + self.eye[i] for i in range(3)]
        self.env.sim.set_camera_view(eye=eye, target=root)

    def _on_key(self, event, *args):
        import carb
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return True
        key, keys = event.input, carb.input.KeyboardInput
        if key in (keys.N, keys.B):
            self.index = (self.index + (1 if key == keys.N else -1)) % self.env.num_envs
            self.jump()
            print(f"[INFO] Camera -> env {self.index}", flush=True)
        elif key == keys.R:
            self.jump()
        elif key == keys.V:
            origins = self.env._robot.data.root_pos_w[:, :3]
            centre = origins.mean(dim=0).tolist()
            span = float((origins[:, :2].max(dim=0).values - origins[:, :2].min(dim=0).values).max()) + 10.0
            self.env.sim.set_camera_view(eye=[centre[0] - span, centre[1] - span, centre[2] + span], target=centre)
        return True


LEVELS_SHOWN = 5  # default number of difficulty levels on screen


def main():
    env_cfg = B2ElevationEnvCfg()
    levels_per_type = None
    if args_cli.num_envs is None and args_cli.terrain:
        # Default view: build only one tile column per terrain type, LEVELS_SHOWN difficulty rows
        # (easiest to hardest), and put one robot on each tile. With --level the 10 training
        # rows are kept so the number means the same as in training, one robot per type.
        types = common.terrain_type_count(env_cfg)
        levels_per_type = 1 if args_cli.level is not None else LEVELS_SHOWN
        env_cfg.terrain.terrain_generator = env_cfg.terrain.terrain_generator.replace(
            num_cols=types, **({} if args_cli.level is not None else {"num_rows": LEVELS_SHOWN}))
        args_cli.num_envs = types * levels_per_type
    elif args_cli.num_envs is None:
        args_cli.num_envs = 1
    if args_cli.plot and not 0 <= args_cli.plot_env < args_cli.num_envs:
        parser.error(f"--plot-env must be in [0, {args_cli.num_envs})")
    env_cfg = common.configure_env(env_cfg, args_cli)
    env_cfg.terrain_curriculum = False  # keep the displayed levels across resets
    if args_cli.cmd is not None:
        commands = env_cfg.commands
        commands.lin_vel_x, commands.lin_vel_y, commands.ang_vel_z = ((v, v) for v in args_cli.cmd)
        commands.zero_command_probability = 0.0
    agent_cfg = common.update_agent_cfg(B2ElevationPPORunnerCfg(), args_cli)
    device = env_cfg.sim.device
    if args_cli.onnx:
        import onnxruntime as ort
        model_path = Path(args_cli.onnx).expanduser().resolve()
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name

        def act(obs):
            return torch.from_numpy(session.run(None, {input_name: obs.cpu().numpy()})[0]).to(device)
    else:
        model_path = common.resolve_checkpoint(args_cli.checkpoint, args_cli.experiment_name, args_cli.load_run)
        policy = load_policy(model_path, device)
        hist_encoding = args_cli.latent == "history"

        def act(obs):
            return policy.act_inference(obs, hist_encoding=hist_encoding)
    print(f"[INFO] Model: {model_path} (latent: {'onnx/history' if args_cli.onnx else args_cli.latent})", flush=True)
    env = RslRlVecEnvWrapper(gym.make(common.TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    if list(env.unwrapped._robot.joint_names) != JOINT_ORDER:
        raise RuntimeError(f"Articulation joint order changed; update deploy_bundle.JOINT_ORDER: {env.unwrapped._robot.joint_names}")
    logger = None
    try:
        if args_cli.terrain:
            common.spread_over_terrain(env.unwrapped, level=args_cli.level, levels_per_type=levels_per_type)
        camera = EnvCamera(env.unwrapped, args_cli.cam_env, args_cli.cam_offset)  # noqa: F841  keep: owns the key subscription
        if args_cli.plot:
            from play_logger import PlayLogger
            logger = PlayLogger(env.unwrapped, env_idx=args_cli.plot_env)
        obs, _ = env.get_observations()
        step = 0
        max_steps = None if args_cli.seconds is None else round(args_cli.seconds / env.unwrapped.step_dt)
        while simulation_app.is_running() and (max_steps is None or step < max_steps):
            start = time.time()
            with torch.inference_mode():
                obs, _, dones, _ = env.step(act(obs))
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
                saved_dir = logger.save(str(model_path.parent))
                if saved_dir is not None:
                    print(f"[INFO] Playback plots and data: {saved_dir}")
        finally:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
