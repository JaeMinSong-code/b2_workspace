# B2 Extreme Parkour — implementation and status

This workspace now contains one B2 parkour pipeline: a height-scan PPO teacher
and a depth-image student. The old velocity-tracking/CENet task, constraint costs,
and library-selection branches have been removed.

## Code layout

```text
source/B2_Lab/B2_Lab/tasks/direct/b2_lab/
├── __init__.py                  # registers B2-Parkour
├── b2_lab_env.py                # B2LabEnv, directly inherits DirectRLEnv
├── b2_lab_env_cfg.py            # B2LabEnvCfg + obstacle-terrain variant
├── b2quad_reward.py             # B2Reward: parkour rewards only
└── agents/
    ├── rsl_rl_ppo_cfg.py        # B2LabPPORunnerCfg + ParkourActorCriticCfg
    └── vecenv_wrapper.py       # standard RSL-RL observation/reward/done/extras

scripts/rsl_rl/
├── train_b2.py                  # Phase 1 teacher PPO
├── train_parkour_vision.py      # Phase 2 depth distillation
├── play_b2.py                   # teacher, student, or teacher ONNX playback
├── deploy.py                    # TorchScript / optional ONNX export, no simulator
├── policy_io.py                 # checkpoint loading and inference/export modules
├── runtime.py                   # shared workspace paths and configuration helpers
├── cli_args.py                  # shared CLI options
├── hydra_output.py              # Hydra records beside the model
└── play_logger.py               # optional robot-state plots
```

The only task ID is `B2-Parkour`. All scripts use the local
`source/rsl_rl_2.3.3` library. `--parkour`, `--task B2`, and `--rsl_rl_type` are
no longer needed or accepted. The old `play_onnx.py`, `data_save_play.py`, and
CENet exporters have been removed; their applicable playback/export operations
are handled by `play_b2.py` and `deploy.py`.

## Observation and action contracts

The teacher policy and critic both receive 696 values:

```text
proprio(49) | scandots(121) | explicit velocity(3) | privileged(33) | history(490)
```

- Proprioception: angular velocity ×0.25, projected gravity,
  `(speed, delta_yaw, delta_next_yaw)`, joint-position offsets,
  joint velocity ×0.05, previous action, and four gait-clock values.
- Scandots: an 11×11 height grid; the ray pattern includes its endpoints.
- Explicit velocity: body-frame base linear velocity ×2.
- Privileged features: foot contacts, friction, actuator gains, and CoM height.
- History: ten proprioception frames. There is only one history buffer.
- Depth: normalized to [0, 1] after clipping to [0.05, 2.0] meters, shape 58×87.
  The depth network replaces proprioception yaw slots `[7:9]` for student actions.

The refactor preserves the effective parkour observation construction (clean
proprioception). The old noisy CENet observations were unused by the parkour
policy and have been removed, along with their duplicate buffers.

The actor outputs 12 raw actions. The environment clips them and applies the
existing joint-position action scale: 0.25, with a ×0.5 factor for hip joints.
The physics step is 200 Hz and the policy step is 50 Hz.

The environment now returns `(observations, reward, terminated, truncated, extras)`;
the RSL-RL wrapper returns `(observations, reward, dones, extras)`. Cost values
are neither calculated nor passed through PPO.

## Running

Activate the existing `env_parkour_50gpu` environment. Examples below run from
the workspace root; output paths are independent of the current directory.

```bash
# Teacher: plane by default; add --terrain for obstacle curriculum.
python scripts/rsl_rl/train_b2.py --num_envs 4096 --terrain --headless

# Resume a teacher, including a checkpoint from the former b2_original directory.
python scripts/rsl_rl/train_b2.py --terrain --headless --resume \
    --checkpoint /absolute/path/to/model_20000.pt

# Depth student. Cameras are enabled automatically.
python scripts/rsl_rl/train_parkour_vision.py --num_envs 256 --terrain --headless \
    --teacher_ckpt /absolute/path/to/model_20000.pt

# Play teacher / student. Add --plot to save robot-state plots.
python scripts/rsl_rl/play_b2.py --terrain --checkpoint /absolute/path/to/model_20000.pt
python scripts/rsl_rl/play_b2.py --terrain --checkpoint /absolute/path/to/model_20000.pt \
    --depth_checkpoint /absolute/path/to/depth_1200.pt

# Export the complete actor with its encoders (TorchScript, optionally ONNX).
python scripts/rsl_rl/deploy.py --checkpoint /absolute/path/to/model_20000.pt --onnx
python scripts/rsl_rl/deploy.py --checkpoint /absolute/path/to/model_20000.pt \
    --depth_checkpoint /absolute/path/to/depth_1200.pt --hist_encoding

# Play an exported teacher ONNX policy (requires onnxruntime).
python scripts/rsl_rl/play_b2.py --terrain --onnx /absolute/path/to/policy.onnx
```

Teacher and student training print progress every 10 iterations by default;
`--log_interval 1` restores per-iteration console output. Teacher TensorBoard
metrics are still recorded every iteration. Episode metrics are emitted once per
reset step, without duplicated reward entries, and the logged total includes the
termination reward.

`--hist_encoding` selects the RMA history encoder in student training, playback,
and export. It replaces the privileged latent encoder, **not all privileged
inputs**: explicit base velocity remains required. The depth backbone also still
receives the full proprioception vector, including the goal-yaw slots. Real-robot
input estimation/integration remains separate work.

The export writes `policy.pt`, optional `policy.onnx`, and `policy.json` containing
the input/output contract. Vision export exposes GRU hidden state explicitly;
reset each environment's hidden state on episode reset. These are inference
models, not the former CENet motor-control deployment bundle.

## Output locations

```text
<workspace>/logs/rsl_rl/
├── b2_parkour/<run>/
│   ├── model_*.pt
│   ├── events.out.tfevents.*
│   ├── params/{env,agent,args}.yaml
│   └── hydra/play_b2_<timestamp>/{.hydra/, hydra.log}
└── b2_parkour_vision/<run>/
    ├── depth_*.pt
    ├── params/{env,agent,args}.yaml
    └── hydra/play_b2_<timestamp>/...
```

Playback Hydra records are saved inside the selected model's directory.
ONNX playback uses the ONNX file's directory. Explicit Hydra output overrides
remain available. Training does not invoke Hydra; it saves configuration snapshots
under `params/` beside checkpoints. Export defaults to `<checkpoint_stem>_export/`
inside the checkpoint directory.

Existing checkpoints/logs are not moved. For old `b2_original` runs, pass an
explicit checkpoint path. New student checkpoints record the teacher path and
history-encoding mode and save the final iteration even when it is not a multiple
of 100. Old depth-only checkpoints remain readable when a teacher path is supplied.

The November 5 cleanup removed 57 historical `.log` files (49,917,343 bytes),
including the root console captures and old Hydra logs. All 231 checkpoint and
TensorBoard files were preserved. The scripts do not create the old root console
capture filenames themselves; new playback Hydra records remain beside models.

The same cleanup removed the unused example UI, obsolete STQ conversion settings,
unused terrain presets, dead reward/foot-clearance buffers, and the custom recursive
configuration conversion helper. The active terrain parameters and policy math
are unchanged. Playback and export share one teacher/student loader; new student
checkpoints include depth geometry and normalization range. Student training loads
the frozen teacher directly without constructing an unused PPO optimizer/rollout.

## Validation and remaining work

Historical simulator validation used Isaac Sim 5.1 on RTX 5090 in
`env_parkour_50gpu`. It verified teacher PPO, reward signs, RMA adaptation loss
(0.043 → 0.002), obstacle curriculum, foot-edge rewards, depth rendering,
student action/scan/yaw losses, and GRU resets.

Before deletion, the historical logs showed work beyond the original smoke runs: teacher output reaches
iteration 19999/20000 (about 9 h 37 min), and student output reaches iteration
1227 with a `depth_1200.pt` save message. These records do not establish convergence
or successful obstacle traversal. The actual `model_19999.pt` and `depth_1200.pt`
files under `scripts/rsl_rl/logs/rsl_rl/` were subsequently loaded and produced
finite teacher actions and depth latents in CPU validation.

The consolidation is checked on CPU: unchanged 696-dimensional observations and
history against the previous implementation, checkpoint loading, teacher/RMA/vision
inference equivalence, TorchScript and teacher/student ONNX parity, and PPO rollout/update
with the cost-free interface. Full simulator regression remains necessary because
the current session cannot access a working NVIDIA driver.

The November 5 cleanup also verified unchanged observations and all 15 reward
terms against the pre-cleanup code. Nine CPU regression tests cover teacher/student
loading, recorded depth geometry, inference/export, yaw gradients, logging, config
immutability, checkpoint selection, and PPO with and without a log writer.

Run the CPU regression suite in `env_parkour_50gpu` with:

```bash
python -m unittest discover -s scripts/tests -v
```

Remaining work:

- Simulator regression after consolidation, including reset behavior and terrain.
- Evaluate teacher/student traversal performance and convergence.
- Validate the complete RMA student path in simulation and on deployment inputs.
- Tune depth camera intrinsics and pose to the real B2 RealSense mount.
- Align waypoints to obstacle geometry; currently they form a forward line.
