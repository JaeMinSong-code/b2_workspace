# elevation_RL_ws — notes for AI agents

B2 quadruped velocity-command locomotion over curriculum terrain, trained with PPO in Isaac Lab. The
policy consumes a height scan that the real robot rebuilds from an elevation map, so there is no depth
student / distillation stage: one PPO-trained network is exported directly. Originally forked from
`../visionRL_ws_50hz`, but the Extreme Parkour terrain, waypoint goals and STL courses are gone. Do not
import from or edit sibling workspaces.

## Environment

- Conda env: `elevation_rl` (built by `./setup_env.sh`; Isaac Sim 5.1 pip, torch 2.7.0+cu128, Isaac Lab 2.3.2 editable from `~/IsaacLab_50gpu`).
- Run from the workspace root: `conda activate elevation_rl && python scripts/<name>.py ...`
- Scripts prepend `source/b2_elevation` and `source/rsl_rl_2.3.3` to `sys.path`, so local sources always win.
- Start only one Isaac Sim process at a time (30 GB RAM machine).
- When piping output to a file set `PYTHONUNBUFFERED=1`; Kit's shutdown drops buffered stdout.

## Commands

| Task | Command |
| --- | --- |
| Train | `python scripts/train.py --num_envs 4096 --headless` |
| Resume | `python scripts/train.py --resume [--checkpoint <pt>] --headless` |
| Quick smoke run | `python scripts/train.py --num_envs 64 --max_iterations 3 --headless` |
| Play | `python scripts/play.py [--checkpoint <pt>] [--cmd VX VY WZ] [--level N] [--seconds S] [--plot] [--onnx <onnx>]` |
| Per-terrain falls / tracking error | `python scripts/evaluate.py --headless [--only <terrain>] [--level N]` |
| Export bundle (no sim) | `python scripts/export.py [--checkpoint <pt>]` |

Outputs: `logs/b2_elevation/<timestamp>[_run_name]/{model_*.pt, params/{env,agent,args}.yaml}`.

## Layout

- `scripts/common.py` — paths, shared CLI args, `configure_env`, checkpoint resolution, run-config dump, `spread_over_terrain`.
- `scripts/policy_io.py` — `load_policy`, `ElevationInference` (deploy path). `scripts/deploy_bundle.py` — ONNX + contract (schema `pkiro_b2_elevation`).
- `source/b2_elevation/b2_elevation/` — `env.py` (`B2ElevationEnv`, DirectRLEnv with its own `step()`), `env_cfg.py`, `rewards.py` (`Rewards`), `scan_model.py` (`TerrainMap`, `ScanModel`), `terrains.py` (`TERRAINS_CFG`), `agent_cfg.py`, `robots/`. Gym id `B2-Elevation`.
- `source/rsl_rl_2.3.3/` — vendored rsl_rl 2.3.3, PPO only; policy class `ActorCriticElevation`.

## Facts that are easy to get wrong

- Observation (762) = `[proprio 49 | height scan 187 | base lin vel 3 | privileged 33 | history 10×49]`. Height scan = 17×11 points, 0.1 m pitch, 1.6×1.0 m. Changing a size means editing `env_cfg.py`, `agent_cfg.py`, `policy_io.py` and `deploy_bundle.py` together.
- Proprioception noise and the scan model are ON by default in every script (`--no-noise`, `--no-scan-noise` turn them off). With the scan model on, the policy scan comes from `ScanModel.step()` and the critic keeps the clean `height_scanner` scan; with it off both see the clean scan.
- `TerrainMap` ray-casts the whole terrain once at startup into a 2.5 cm grid (about 0.3 GB of GPU memory with the default 10×20 tiles). It is always built because the `feet_edge` reward reads its edge mask; `ScanModel` is not created with `--no-scan-noise`.
- Proprio (49) = ang vel 3, gravity 3, command `[vx, vy, wz]` 3, joint pos 12, joint vel 12, last action 12, gait clock 4.
- PPO rollouts use the privileged encoder; the history encoder is trained only by `adaptation_loss` (MSE to the detached privileged latent). Deployment, `export.py` and default `play.py` use the history encoder.
- Commands `[vx, vy, wz]` are sampled uniformly every `resampling_time`; 5% of samples are a full stop.
- Terrain is Isaac Lab's `TerrainGeneratorCfg` (curriculum mode) with four equally weighted tile types in `terrains.py`. The flat, pyramid stair (down) and inverted stair (up) tiles have random ±1..2 cm roughness per 10 cm pixel. The mesh box grid has 45 cm cells, a difficulty-dependent height amplitude of 8..14 cm, and a 2 m central platform. `slope_threshold=0.25` makes height jumps above 2.5 cm vertical. The `feet_edge` reward is switched off (scale 0, suspected of keeping the robot off up-stairs); if it comes back, `rewards.feet_edge_height` must stay above twice the largest roughness amplitude. Rows = level, columns split by `proportion` in dict order. `env.terrain_column_names` / `env.on_flat` replicate that column mapping; an env's column never changes during training.
- Curriculum (`_update_terrain_levels`): up if the robot ends farther than half a tile (4 m) from its spawn, down if it covered less than half the commanded distance.
- Terminated = torso contact only. Time-out = episode length or leaving the terrain border.
- `orientation` reward applies on flat tiles only; `lin_vel_z` is halved off flat tiles.
- `base_height` penalises (height − 0.55 m)², where height is base z minus the mean of the clean height scan under the body (relative to local ground, not world z). With action 0 the robot sags to about 0.40 m (Kp 160, 74.6 kg), so the default pose is not what zero action gives.
- Locomotion terms use Walk These Ways aggregation. The full reward is `positive * exp(negative / sigma_rew_neg) + joint_limits`, with all terms scaled by dt and the signed joint-limit terms accumulated separately. Setting `sigma_rew_neg = None` gives a plain sum.
- Gait reference (`env._update_gait`, `env_cfg.gait`) is the RL_ws_50hz scheme: fixed-frequency trot, one warped-sine clock per foot in the observation, smooth `desired_contact_states`, feet latch into stance on a zero command. Rewards `tracking_contacts_shaped_force` / `_vel` (Walk These Ways formulas, sign flipped: positive penalty with a negative scale) and `foot_clearance` (RL_ws_50hz c4, lower bound only, clearance measured against `TerrainMap.cell_height`) use it. The deploy side must reproduce the clock; the formula is in the bundle's `deployment.gait`.
- Foot velocity near the ground is penalised by two terms ported from RL_ws_50hz `contact_vel`, both gated by sole clearance above `TerrainMap.foot_patch_height`: `low_foot_xy_speed` (horizontal speed, only while the foot is rising = lift-off) and `low_foot_down_speed` (**squared** downward speed = touchdown impact; a linear cost integrates to the same value per touchdown whatever the landing speed, so it gave no signal). Penalising horizontal speed in both directions made the policy slam its feet down to buy time; do not remove the rising gate without the descent term.
- Joint limits are barrier rewards standing in for the RL_ws_50hz constraints: `dof_vel_limits` and `dof_pos_limits` are, per joint, `progress ** joint_barrier_power` with progress running 0→1 from the start point (calf 12, hip/thigh 20 rad/s; 0.15 rad before a position limit) to the limit (calf 14, hip/thigh 23 rad/s, which PhysX also enforces as a hard cap), exactly 0 below and 1 beyond. Scale -10 at 50 Hz deducts 0.2 per saturated joint per limit term. General slowness is `dof_vel`'s job, not theirs.
- `B2ElevationEnv.step()` is overridden, so Isaac Lab's `observation_noise_model` has no effect; noise lives in `env_cfg.noise` and, for the height scan, `env_cfg.scan`.
- `commands`, `rewards`, `noise`, `scan` in the env cfg are plain nested classes, not configclasses; `common.save_run_config` writes them into `params/env.yaml` explicitly.

## Conventions

- Docs: `README.md` (Korean, for people), this file, and design notes in `docs/`. `docs/height_scan_model.md` explains why and how the simulated height scan imitates the real elevation map (`scan_model.py`); read it before touching the height scan or its deploy contract. `docs/deploy_handoff.md` is the hand-off to `~/ros2_ws/src/b2_deploy_ws` (observation layout, clock, scan convention, what the deploy side still has to build); update it when the observation or the contract changes.
- Keep it small: one reward file, one terrain file, no multi-stage training machinery unless asked.
