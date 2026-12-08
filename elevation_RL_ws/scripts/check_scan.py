"""Check the height-scan model against the ray caster and report what the artefacts do.

  python scripts/check_scan.py --headless [--num_envs 512] [--seconds 6]

1. With every artefact off, `ScanModel.clean()` must reproduce the ray-caster scan
   (differences only within the 2.5 cm grid resolution of a step edge).
2. With the artefacts on, prints how far the policy scan departs from the clean scan.
"""

import argparse

from isaaclab.app import AppLauncher

import common

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seconds", type=float, default=6.0)
parser.add_argument("--rough", action="store_true", help="Keep the terrain roughness (the edge test is then skipped).")
common.add_env_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.scan_noise = True
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

import b2_elevation  # noqa: F401
from b2_elevation.env_cfg import B2ElevationEnvCfg


def edge_test(env, column, level=9):
    """Where does the scan put a descending step edge? Sweeps the base in 1 cm steps towards the edge."""
    terrain_map, model = env._terrain_map, env._scan_model
    origin = env._terrain.terrain_origins[level, column]
    num, device = env.num_envs, env.device
    # Locate the first descending edge along +x from the tile centre on the true height grid.
    xs = origin[0] + torch.arange(0.5, 3.0, 0.005, device=device)
    line = terrain_map.true_height(torch.stack([xs, origin[1].expand_as(xs)], dim=-1))
    first_low = int(torch.nonzero(line < line[0] - 0.01)[0])
    edge, drop = float(xs[first_low]), float(line[0] - line[first_low])
    offsets = torch.linspace(-0.25, 0.25, num, device=device)          # base x relative to (edge - 0.3)
    pose = torch.zeros(num, 4, device=device)
    pose[:, 0] = edge - 0.3 + offsets
    pose[:, 1] = origin[1]
    pose[:, 3] = line[0] + 0.5
    probe = (model.policy_points - torch.tensor([0.3, 0.0], device=device)).norm(dim=1).argmin()   # point 0.3 m ahead

    def configure(**values):
        for name in ("delta_scan", "cell_phase", "hole_fraction", "noise_std", "z_offset", "z_wander", "tilt",
                     "yaw_jitter", "velocity"):
            getattr(model, name).zero_()
        model.beam.fill_(1.0e3)        # everything visible
        model.direction.zero_()        # approached along +x
        for name, value in values.items():
            getattr(model, name)[:] = torch.as_tensor(value, device=env.device)

    def perceived_edge():
        scan = model.render(pose)[:, probe]            # 0 on the platform, `drop` once the point reads the lower step
        first = int(torch.nonzero(scan > 0.5 * drop)[0])
        return float(offsets[first]) * 100.0, float(model.unobserved.max()) * 100.0

    print(f"\n4) descending edge at x = centre + {edge - float(origin[0]):.3f} m, drop {drop * 100:.1f} cm: "
          f"how much farther than the true edge the scan puts it [cm]")
    cases = {
        "cell maximum only (P3)": {},
        "P3 + cell phase -2.5 cm": {"cell_phase": [-0.025, 0.0]},
        "P3 + cell phase +2.5 cm": {"cell_phase": [0.025, 0.0]},
        "P3 + 1 m/s x 0.10 s (P1)": {"velocity": [1.0, 0.0], "delta_scan": 0.10},
        "P3 + occlusion, 55 deg beam (P4)": {"beam": 1.428},
        "P3 + occlusion, 45 deg beam (P4)": {"beam": 1.0},
    }
    for label, values in cases.items():
        configure(**values)
        shift, unobserved = perceived_edge()
        print(f"   {label:34s} {shift:+5.1f}   unobserved cells up to {unobserved:4.1f} %")
    near = terrain_map.at_edge(torch.stack([edge + offsets, origin[1].expand_as(offsets)], dim=-1))
    centre = int(offsets.abs().argmin())
    outside = torch.nonzero(~near).flatten()
    low, high = outside[outside < centre].max() + 1, outside[outside > centre].min() - 1
    print(f"   feet_edge mask around this edge: {float(offsets[low]) * 100:+.1f} .. {float(offsets[high]) * 100:+.1f} cm")


def main():
    env_cfg = common.configure_env(B2ElevationEnvCfg(), args_cli)
    env_cfg.terrain.max_init_terrain_level = 9   # spread over all difficulty levels
    if not args_cli.rough and env_cfg.terrain.terrain_generator is not None:
        for sub_terrain in env_cfg.terrain.terrain_generator.sub_terrains.values():
            if hasattr(sub_terrain, "roughness"):
                sub_terrain.roughness = (0.0, 0.0)   # the edge test needs clean step edges
    env = gym.make(common.TASK, cfg=env_cfg).unwrapped
    terrain_map, model = env._terrain_map, env._scan_model
    print(f"[INFO] terrain map {tuple(terrain_map.height.shape)} cells, "
          f"GPU memory in use {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    names = env.terrain_column_names
    column_type = [names[c] for c in env._terrain.terrain_types.tolist()] if names else ["plane"] * env.num_envs
    env._commands[:] = torch.tensor([0.8, 0.0, 0.0], device=env.device)
    clean_error, noisy_delta, edge_feet = [], [], []
    for step in range(int(args_cli.seconds / env.dt)):
        observations, *_ = env.step(torch.zeros(env.num_envs, 12, device=env.device))
        env._commands[:] = torch.tensor([0.8, 0.0, 0.0], device=env.device)
        scan_slice = slice(env.cfg.num_proprio, env.cfg.num_proprio + env.cfg.num_height_scan)
        raycast = observations["critic_obs"][:, scan_slice]
        clean_error.append((model.clean() - raycast).abs())
        noisy_delta.append(observations["policy"][:, scan_slice] - raycast)
        edge_feet.append(env.reward_functions["feet_edge"]() if "feet_edge" in env.reward_functions else torch.zeros(1))
    clean_error, noisy_delta = torch.stack(clean_error), torch.stack(noisy_delta)

    print("\n1) ScanModel.clean() vs ray caster  |difference| [m]")
    for name in dict.fromkeys(column_type):
        mask = torch.tensor([t == name for t in column_type], device=env.device)
        e = clean_error[:, mask]
        print(f"   {name:20s} mean {e.mean():.5f}  p99 {e.flatten().quantile(0.99) if e.numel() < 1.6e7 else float('nan'):.4f}  "
              f"max {e.max():.3f}  points > 1 cm: {(e > 0.01).float().mean() * 100:.2f} %")
    print("\n2) policy scan (artefacts on) - clean scan [m]")
    for name in dict.fromkeys(column_type):
        mask = torch.tensor([t == name for t in column_type], device=env.device)
        d = noisy_delta[:, mask]
        print(f"   {name:20s} mean {d.mean():+.4f}  std {d.std():.4f}  |d| > 5 cm: {(d.abs() > 0.05).float().mean() * 100:.2f} %")
    print(f"\n3) feet_edge reward term: mean feet at an edge per step = {torch.cat([e.flatten() for e in edge_feet]).float().mean():.3f}")
    if names and "pyramid_stairs" in names and not args_cli.rough:
        edge_test(env, names.index("pyramid_stairs"))
    if names:
        tiles = env._terrain.terrain_origins
        for name in dict.fromkeys(names):
            origin = tiles[9, names.index(name)]
            patch = terrain_map.edge[
                int((origin[0] - 3.0 + terrain_map.half[0]) / 0.025):int((origin[0] + 3.0 + terrain_map.half[0]) / 0.025),
                int((origin[1] - 3.0 + terrain_map.half[1]) / 0.025):int((origin[1] + 3.0 + terrain_map.half[1]) / 0.025)]
            print(f"   feet_edge mask covers {patch.float().mean() * 100:5.1f} % of the level-9 {name} tile")
        flat = names.index("flat") if "flat" in names else None
        for level in (0, 9) if flat is not None else ():
            origin = tiles[level, flat]
            i0, j0 = int((origin[0] + terrain_map.half[0]) / 0.025), int((origin[1] + terrain_map.half[1]) / 0.025)
            h = terrain_map.height[i0 - 100:i0 + 100, j0 - 100:j0 + 100]
            jump = (h[4:] - h[:-4]).abs()      # 10 cm apart
            print(f"   flat tile level {level}: height std {h.std() * 100:.2f} cm, range {(h.max() - h.min()) * 100:.1f} cm, "
                  f"10 cm jumps > 2.5 cm: {(jump > 0.025).float().mean() * 100:.0f} %")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
