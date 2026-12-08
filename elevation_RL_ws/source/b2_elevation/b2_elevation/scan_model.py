"""Height scan as the real elevation map would deliver it. Design: docs/height_scan_model.md.

`TerrainMap` ray-casts the whole terrain once into a 2.5 cm height grid and derives the
layers the scan model and the feet_edge reward look up. `ScanModel` then builds the policy
scan every step by indexing those layers, reproducing the map artefacts P1-P6 of the doc.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from isaaclab.sensors import RayCaster
from isaaclab.utils.warp import raycast_mesh

RESOLUTION = 0.025      # m, fine grid; the real map has 5 cm cells = 2x2 fine cells
MAP_MARGIN = 2.0        # m of flat border kept around the tiles; lookups clamp to the grid
LOOKBACK = 0.6          # m searched towards the sensor for an occluding edge
TAN_SCALE = 50.0        # occlusion slopes are stored as uint8(tan * TAN_SCALE)
TILE = 256              # side of the repeating noise / hole tiles, in fine cells
FILL_ITERATIONS = 8     # 5 cm cells a border minimum can travel into an unobserved region
UNOBSERVED = 1.0e3


class TerrainMap:
    """Top-surface height of the terrain and what the mapping pipeline makes of it.

    Layers [nx, ny] on the fine grid (x index first, world axes):
      height     true height at the cell centre
      cell       highest point of the 5 cm map cell centred there (3x3 fine cells) (P3)
      occlusion  [4, nx, ny] beam steepness (tan) needed to see that map cell when the
                 sensor approached along +x, -x, +y, -y (P4)
      edge       True within `edge_width` of a height discontinuity (feet_edge)
    A plane is a 2x2 map of zeros; every lookup clamps into it.
    """

    def __init__(self, env, edge_width: float, edge_height: float):
        self.device = env.device
        generator = env.cfg.terrain.terrain_generator if env.cfg.terrain.terrain_type == "generator" else None
        if generator is None:
            self.half = torch.tensor([RESOLUTION, RESOLUTION], device=self.device)
            self.height = torch.zeros(2, 2, device=self.device)
        else:
            half = [generator.num_rows * generator.size[0] / 2 + MAP_MARGIN,
                    generator.num_cols * generator.size[1] / 2 + MAP_MARGIN]
            self.half = torch.tensor(half, device=self.device)
            mesh = RayCaster.meshes[env.cfg.height_scanner.mesh_prim_paths[0]]
            self.height = self._raycast(mesh, half)
        height = self.height[None, None]
        self.cell = F.max_pool2d(height, 3, 1, 1)[0, 0].contiguous()
        # Highest of 5x5 samples at 5 cm pitch around each foot, precomputed on the clean 2.5 cm grid.
        stride_cells = round(0.05 / RESOLUTION)
        radius = 2 * stride_cells
        padded = F.pad(height, (radius, radius, radius, radius), value=-torch.inf)
        self.foot_patch = F.max_pool2d(padded, 5, stride=1, dilation=stride_cells)[0, 0]
        del padded
        self.occlusion = self._occlusion()
        kernel = 2 * round(edge_width / RESOLUTION) + 1
        span = F.max_pool2d(height, kernel, 1, kernel // 2) + F.max_pool2d(-height, kernel, 1, kernel // 2)
        self.edge = (span[0, 0] > edge_height).contiguous()

    def _raycast(self, mesh, half):
        nx, ny = round(2 * half[0] / RESOLUTION), round(2 * half[1] / RESOLUTION)
        # Cell centres sit half a cell off the round coordinates where generated risers lie.
        xs = (torch.arange(nx, device=self.device) + 0.5) * RESOLUTION - half[0]
        ys = (torch.arange(ny, device=self.device) + 0.5) * RESOLUTION - half[1]
        height = torch.empty(nx, ny, device=self.device)
        down = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        rows = max(1, 2_000_000 // ny)
        for start in range(0, nx, rows):
            x = xs[start:start + rows]
            starts = torch.stack(
                [x[:, None].expand(-1, ny), ys[None, :].expand(len(x), -1), torch.full((len(x), ny), 100.0, device=self.device)],
                dim=-1,
            ).reshape(-1, 3)
            hits = raycast_mesh(starts, down.expand_as(starts).contiguous(), mesh)[0]
            height[start:start + rows] = hits[:, 2].reshape(len(x), ny)
        return torch.nan_to_num(height, nan=0.0, posinf=0.0, neginf=0.0)

    def _occlusion(self):
        """tan of the beam depression needed to see each cell, per approach direction."""
        steps = round(LOOKBACK / RESOLUTION)
        layers = []
        for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):   # approach along +x, -x, +y, -y
            need = torch.zeros_like(self.height)
            for k in range(1, steps + 1):
                # Terrain k cells back towards where the sensor came from. roll wraps around,
                # which is harmless because both ends of the map are flat border.
                behind = torch.roll(self.height, shifts=sign * k, dims=axis)
                need = torch.maximum(need, (behind - self.height) / (k * RESOLUTION))
            # A 5 cm cell is observed if any part of it is.
            need = -F.max_pool2d(-need[None, None], 3, 1, 1)[0, 0]
            layers.append((need * TAN_SCALE).clamp(0, 255).to(torch.uint8))
        return torch.stack(layers)

    def index(self, xy):
        """Flat index of the fine cell containing world xy, plus its grid coordinates."""
        ij = torch.floor((xy + self.half) / RESOLUTION).long()
        i = ij[..., 0].clamp(0, self.height.shape[0] - 1)
        j = ij[..., 1].clamp(0, self.height.shape[1] - 1)
        return i * self.height.shape[1] + j, i, j

    def true_height(self, xy):
        return self.height.view(-1)[self.index(xy)[0]]

    def cell_height(self, xy):
        """Highest ground within the 7.5 cm patch around xy."""
        return self.cell.view(-1)[self.index(xy)[0]]

    def foot_patch_height(self, xy):
        return self.foot_patch.view(-1)[self.index(xy)[0]]

    def at_edge(self, xy):
        return self.edge.view(-1)[self.index(xy)[0]]


def _uniform(bounds, shape, device):
    low, high = bounds
    return low + (high - low) * torch.rand(shape, device=device)


class ScanModel:
    """Policy height scan sampled from `TerrainMap` the way the robot samples its elevation map."""

    def __init__(self, env, terrain_map: TerrainMap):
        self.env, self.map, self.cfg = env, terrain_map, env.cfg.scan
        self.device, n = env.device, env.num_envs
        pattern = env.cfg.height_scanner.pattern_cfg
        self.nx = round(pattern.size[0] / pattern.resolution) + 1
        self.ny = round(pattern.size[1] / pattern.resolution) + 1
        # 5 cm grid in the base yaw frame, stored [iy, ix] so that [::2, ::2] is the policy grid.
        x = torch.linspace(-pattern.size[0] / 2, pattern.size[0] / 2, 2 * self.nx - 1, device=self.device)
        y = torch.linspace(-pattern.size[1] / 2, pattern.size[1] / 2, 2 * self.ny - 1, device=self.device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        self.points = torch.stack([grid_x, grid_y], dim=-1)                       # [2ny-1, 2nx-1, 2]
        policy_points = self.points[::2, ::2].reshape(-1, 2)
        if not torch.allclose(policy_points, env._height_scanner.ray_starts[0, :, :2], atol=1e-5):
            raise RuntimeError("ScanModel grid does not match the height_scanner ray pattern")
        self.policy_points = policy_points                                         # [nx*ny, 2]

        generator = torch.Generator(device="cpu").manual_seed(0)
        self.noise_tile = torch.randn(TILE, TILE, generator=generator).to(self.device)
        # Blobby tile holding the rank (0..1) of every cell, so `tile < f` removes a fraction f.
        blobs = torch.rand(1, 1, TILE, TILE, generator=generator)
        blobs = F.avg_pool2d(F.pad(blobs, (2, 2, 2, 2), mode="circular"), 5, 1).flatten()
        rank = torch.empty_like(blobs)
        rank[blobs.argsort()] = torch.arange(len(blobs), dtype=torch.float) / len(blobs)
        self.hole_tile = rank.view(TILE, TILE).to(self.device)

        cfg = self.cfg
        self.history_len = int(cfg.latency_steps[1]) + int(cfg.hold_steps) + 1
        self.pose_history = torch.zeros(n, self.history_len, 4, device=self.device)   # x, y, yaw, z; newest first
        self.velocity = torch.zeros(n, 2, device=self.device)                         # low-passed, world frame
        self.direction = torch.zeros(n, dtype=torch.long, device=self.device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.device)
        self.previous = torch.zeros(n, self.nx * self.ny, device=self.device)
        self.tick = 0
        self.delta_scan = torch.zeros(n, device=self.device)
        self.latency = torch.zeros(n, dtype=torch.long, device=self.device)
        self.hold_phase = torch.zeros(n, dtype=torch.long, device=self.device)
        self.cell_phase = torch.zeros(n, 2, device=self.device)
        self.beam = torch.zeros(n, device=self.device)
        self.hole_fraction = torch.zeros(n, device=self.device)
        self.noise_std = torch.zeros(n, device=self.device)
        self.tile_offset = torch.zeros(n, 2, dtype=torch.long, device=self.device)
        self.z_offset = torch.zeros(n, device=self.device)
        self.z_wander = torch.zeros(n, device=self.device)
        self.tilt = torch.zeros(n, 2, device=self.device)
        self.yaw_jitter = torch.zeros(n, device=self.device)
        self.reset(torch.arange(n, device=self.device))

    def reset(self, env_ids):
        cfg, m, device = self.cfg, len(env_ids), self.device
        self.fresh[env_ids] = True
        self.delta_scan[env_ids] = _uniform(cfg.delta_scan, (m,), device)
        self.latency[env_ids] = torch.randint(cfg.latency_steps[0], cfg.latency_steps[1] + 1, (m,), device=device)
        self.hold_phase[env_ids] = torch.randint(0, cfg.hold_steps, (m,), device=device)
        self.cell_phase[env_ids] = _uniform((-cfg.cell_phase, cfg.cell_phase), (m, 2), device)
        self.beam[env_ids] = _uniform(cfg.beam_tan, (m,), device)
        self.hole_fraction[env_ids] = _uniform(cfg.hole_fraction, (m,), device)
        self.noise_std[env_ids] = _uniform(cfg.cell_noise_std, (m,), device)
        self.tile_offset[env_ids] = torch.randint(0, TILE, (m, 2), device=device)
        self.z_offset[env_ids] = _uniform(cfg.z_offset, (m,), device)
        self.z_wander[env_ids] = 0.0
        self.tilt[env_ids] = _uniform((-cfg.tilt, cfg.tilt), (m, 2), device)
        self.yaw_jitter[env_ids] = _uniform((-cfg.yaw_jitter, cfg.yaw_jitter), (m,), device)

    def _pose(self):
        root = self.env._robot.data
        quat = root.root_quat_w                                                    # w, x, y, z
        yaw = torch.atan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
                          1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))
        return torch.cat([root.root_pos_w[:, :2], yaw[:, None], self.env._height_scanner.data.pos_w[:, 2:3]], dim=1)

    def _world(self, pose, points, yaw_offset=None):
        yaw = pose[:, 2] if yaw_offset is None else pose[:, 2] + yaw_offset
        cos, sin = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        x, y = points[..., 0].reshape(1, -1), points[..., 1].reshape(1, -1)
        return torch.stack([pose[:, 0:1] + cos * x - sin * y, pose[:, 1:2] + sin * x + cos * y], dim=-1)

    def clean(self):
        """Scan with every artefact off; equals the RayCaster scan up to the grid resolution."""
        pose = self._pose()
        height = self.map.true_height(self._world(pose, self.policy_points))
        return (pose[:, 3:4] - height - 0.5).clip(-1.0, 1.0)

    def step(self):
        cfg, env, dt = self.cfg, self.env, self.env.dt
        pose = self._pose()
        velocity = env._robot.data.root_lin_vel_w[:, :2]

        # State that follows the robot: pose history (P2) and the velocity baked into the map (P1).
        fresh = self.fresh
        self.pose_history = torch.cat([pose[:, None], self.pose_history[:, :-1]], dim=1)
        self.pose_history[fresh] = pose[fresh, None]
        self.velocity += (dt / cfg.vel_lp_tau) * (velocity - self.velocity)
        self.velocity[fresh] = 0.0
        heading = torch.stack([torch.cos(pose[:, 2]), torch.sin(pose[:, 2])], dim=1)
        approach = torch.where((self.velocity.norm(dim=1) > 0.05)[:, None], self.velocity, heading)
        along_x = approach[:, 0].abs() >= approach[:, 1].abs()
        direction = torch.where(along_x, (approach[:, 0] < 0).long(), 2 + (approach[:, 1] < 0).long())
        moving = (self.velocity.norm(dim=1) > 0.05) | fresh
        self.direction = torch.where(moving, direction, self.direction)
        self.z_wander += (-self.z_wander / cfg.z_wander_tau) * dt + cfg.z_wander_std * math.sqrt(
            2 * dt / cfg.z_wander_tau) * torch.randn_like(self.z_wander)

        age = self.latency + (self.tick + self.hold_phase) % cfg.hold_steps
        self.tick += 1
        stale = self.pose_history[torch.arange(env.num_envs, device=self.device), age]
        scan = self.render(stale)

        repeat = (torch.rand(env.num_envs, device=self.device) < cfg.repeat_prob) & ~fresh
        scan = torch.where(repeat[:, None], self.previous, scan)
        self.previous = scan
        self.fresh = torch.zeros_like(fresh)
        return scan

    def render(self, pose):
        """Scan for sampling poses [N, 4] (x, y, yaw, z) with the current per-env artefact state."""
        num = pose.shape[0]
        world = self._world(pose, self.points, self.yaw_jitter)                     # [N, P, 2]
        world = world - (self.velocity * self.delta_scan[:, None])[:, None] + self.cell_phase[:, None]
        index, i, j = self.map.index(world)
        height = self.map.cell.view(-1)[index]
        need = self.map.occlusion.view(4, -1)[self.direction[:, None], index]
        ti = (i + self.tile_offset[:, 0:1]) % TILE
        tj = (j + self.tile_offset[:, 1:2]) % TILE
        valid = (need.float() <= self.beam[:, None] * TAN_SCALE) & (self.hole_tile[ti, tj] >= self.hole_fraction[:, None])
        self.unobserved = 1.0 - valid.float().mean(dim=1)                           # for logging
        height = height + self.noise_tile[ti, tj] * self.noise_std[:, None]

        # Unobserved regions take the lowest height on their border (terrain.cpp Inpaint).
        rows, cols = self.points.shape[:2]
        valid = valid.view(num, 1, rows, cols)
        height = height.view(num, 1, rows, cols)
        filled = torch.where(valid, height, torch.full_like(height, UNOBSERVED))
        for _ in range(FILL_ITERATIONS):
            filled = torch.where(valid, filled, -F.max_pool2d(-filled, 3, 1, 1))
        filled = torch.where(filled > UNOBSERVED / 2, height, filled)

        height = filled[:, 0, ::2, ::2].reshape(num, -1)
        height = height + (self.z_offset + self.z_wander)[:, None] + self.tilt @ self.policy_points.T
        return (pose[:, 3:4] - height - 0.5).clip(-1.0, 1.0)
