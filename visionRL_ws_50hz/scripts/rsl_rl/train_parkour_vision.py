"""Extreme Parkour — Phase 2 (vision student distillation).

Loads the Phase-1 teacher (ActorCriticParkour trained with `train_b2.py`)
and distills it into a depth-based student: a CNN+GRU depth backbone predicts the
teacher's scandots latent (+ yaw) from the forward depth image, and the student
actor is trained to match the teacher's actions.

Losses (per Cheng et al., "Extreme Parkour with Legged Robots"):
  * action distillation : MSE(student_action, teacher_action)
  * scandots-latent      : MSE(depth_scan_latent, teacher_scan_latent)
  * yaw prediction       : MSE(depth_yaw, [delta_yaw, delta_next_yaw])

Run (cameras must be enabled for the depth sensor):
  python train_parkour_vision.py --num_envs 256 --enable_cameras \
      --teacher_ckpt /path/to/phase1/model_XXXX.pt

NOTE: This trains from `num_envs` parallel envs. Depth rendering is expensive, so
use far fewer envs than Phase 1 (e.g. 128-256). See EXTREME_PARKOUR_PLAN.md for validation status.
"""

import argparse
import runtime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Extreme Parkour vision student distillation.")
parser.add_argument("--num_envs", type=int, default=256, help="Number of environments (keep small; depth is costly).")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--teacher_ckpt", type=str, help="Required: phase-1 teacher checkpoint (.pt).")
parser.add_argument("--max_iterations", type=int, default=5000)
parser.add_argument("--num_steps_per_env", type=int, default=24)
parser.add_argument("--num_pretrain_iter", type=int, default=0,
                    help="Iterations to roll out with TEACHER actions before switching to student.")
parser.add_argument("--lr", type=float, default=1.0e-3)
parser.add_argument("--log_interval", type=int, default=10, help="Print losses every N iterations.")
parser.add_argument("--hist_encoding", action="store_true",
                    help="Use the history (RMA) encoder for the priv latent in the student "
                         "(requires a phase-1 RMA-trained history encoder).")
parser.add_argument("--terrain", action=argparse.BooleanOptionalAction, default=True,
                    help="Use the obstacle-terrain env (default; match a terrain-trained teacher). "
                         "Use --no-terrain only for a plane teacher.")
parser.add_argument("--run_name", default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if min(args_cli.num_envs, args_cli.max_iterations, args_cli.num_steps_per_env, args_cli.log_interval) < 1:
    parser.error("Environment, iteration, step and log interval counts must be positive")
if not args_cli.teacher_ckpt:
    parser.error("--teacher_ckpt is required")
args_cli.teacher_ckpt = str(runtime.resolve_checkpoint(args_cli.teacher_ckpt))
# Depth camera needs the RTX sensor pipeline.
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import torch.nn.functional as F
import gymnasium as gym

from rsl_rl.modules import RecurrentDepthBackbone
from policy_io import YAW_SLICE, load_teacher, replace_yaw

from B2_Lab.tasks.direct.b2_lab.agents.rsl_rl_ppo_cfg import B2LabPPORunnerCfg
from B2_Lab.tasks.direct.b2_lab.b2_lab_env_cfg import B2LabEnvCfg
from B2_Lab.tasks.direct.b2_lab.agents.vecenv_wrapper import RslRlVecEnvWrapper
import B2_Lab.tasks  # noqa: F401


def main():
    device = args_cli.device or "cuda:0"
    agent_cfg = B2LabPPORunnerCfg()
    agent_cfg.seed = args_cli.seed

    env_cfg = runtime.configure_env(B2LabEnvCfg(), args_cli, depth=True)
    agent_cfg.device = device

    env = gym.make(runtime.TASK, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    try:
        # --- teacher (frozen) -------------------------------------------------
        teacher = load_teacher(args_cli.teacher_ckpt, device)
        for p in teacher.parameters():
            p.requires_grad_(False)

        # --- student depth backbone ------------------------------------------
        depth_config = {
            "num_prop": teacher.num_prop,
            "scandots_latent_dim": teacher.scan_latent_dim,
            "depth_height": env_cfg.depth_height,
            "depth_width": env_cfg.depth_width,
        }
        depth = RecurrentDepthBackbone(**depth_config).to(device)
        depth.depth_near, depth.depth_far = env_cfg.depth_near, env_cfg.depth_far
        optimizer = torch.optim.Adam(depth.parameters(), lr=args_cli.lr)

        log_dir = runtime.new_run_dir("b2_parkour_vision", args_cli.run_name)
        runtime.save_run_config(log_dir, env_cfg, agent_cfg, args_cli)
        print(f"[INFO] logging to {log_dir}")

        _, extras = env.get_observations()
        obs_dict = extras["observations"]

        for it in range(args_cli.max_iterations):
            loss_totals = torch.zeros(3, device=device)
            for _ in range(args_cli.num_steps_per_env):
                policy_obs = obs_dict["policy"].to(device)
                proprio = obs_dict["prop_obs"].to(device)
                depth_img = obs_dict["depth"].to(device)

                with torch.no_grad():
                    teacher_scan_latent = teacher.infer_scandots_latent(policy_obs)
                    teacher_action = teacher.act_inference(policy_obs)

                # Student depth encoder -> predicted scan latent + yaw.
                depth_out = depth(depth_img, proprio)
                scan_latent_pred = depth_out[:, :-2]
                yaw_pred = depth_out[:, -2:]

                # Student actor: teacher backbone fed with the predicted scan latent
                # and proprio whose yaw slots are replaced by the predicted yaw.
                obs_student = replace_yaw(policy_obs, yaw_pred.detach())
                student_action = teacher.act_inference(
                    obs_student, hist_encoding=args_cli.hist_encoding, scan_latent=scan_latent_pred
                )

                # Losses.
                yaw_target = policy_obs[:, YAW_SLICE]
                loss_action = F.mse_loss(student_action, teacher_action)
                loss_scan = F.mse_loss(scan_latent_pred, teacher_scan_latent)
                loss_yaw = F.mse_loss(yaw_pred, yaw_target)
                loss = loss_action + loss_scan + loss_yaw

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(depth.parameters(), 1.0)
                optimizer.step()

                # Which actions to actually execute in the env.
                if it < args_cli.num_pretrain_iter:
                    step_action = teacher_action.detach()
                else:
                    step_action = student_action.detach()

                _, _, dones, extras = env.step(step_action)
                obs_dict = extras["observations"]

                # Truncated BPTT: detach GRU state, and clear it for envs that reset.
                depth.detach_hidden_states()
                depth.reset(dones)

                loss_totals += torch.stack((loss_action, loss_scan, loss_yaw)).detach()

            n = args_cli.num_steps_per_env
            if it % args_cli.log_interval == 0 or it + 1 == args_cli.max_iterations:
                action_loss, scan_loss, yaw_loss = (loss_totals / n).tolist()
                print(f"[it {it:04d}] action={action_loss:.4f} scan={scan_loss:.4f} yaw={yaw_loss:.4f}")
            if (it + 1) % 100 == 0 or it + 1 == args_cli.max_iterations:
                path = log_dir / f"depth_{it+1}.pt"
                torch.save({
                    "depth_encoder": depth.state_dict(),
                    "depth_config": depth_config,
                    "depth_range": [depth.depth_near, depth.depth_far],
                    "teacher_checkpoint": args_cli.teacher_ckpt,
                    "hist_encoding": args_cli.hist_encoding,
                    "iteration": it + 1,
                }, path)
                print(f"[INFO] saved {path}")

    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
