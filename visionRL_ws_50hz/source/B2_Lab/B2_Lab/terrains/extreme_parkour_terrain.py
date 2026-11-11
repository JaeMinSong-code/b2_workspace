"""Extreme Parkour terrain for B2 — faithful port of extreme-parkour/utils/terrain.py.

Ports the Extreme Parkour heightfield courses (parkour / hurdle / flat / step / gap)
and, crucially, their **lateral zig-zag waypoint goals** into Isaac Lab. The goals
shift side to side within ``y_range`` and the walkable lane is narrow
(``half_valid_width``), so heading / yaw control is genuinely exercised — unlike a
straight forward line of goals.

Only pure-numpy pieces are used (``pydelatin`` / ``pyfqmr`` are not installed), so the
heightfield is meshed with the grid converter ported verbatim from EP.

Coordinate convention follows EP exactly: ``height_field_raw`` axis 0 = x (forward
along the lane), axis 1 = y (lateral). Per-sub-terrain ``terrain.length`` is the
lateral pixel count (``mid_y = length // 2``). The whole grid is built once, then
shifted by ``-border_size`` so tile (0,0) content starts at world origin; env origins
and goals are expressed in that same shifted world frame.
"""

from __future__ import annotations

import numpy as np
import torch
import trimesh

from isaaclab.sim import SimulationContext
from isaaclab.terrains.terrain_importer import TerrainImporter
from isaaclab.utils import configclass


# Class identifiers used by upstream's terrain-dependent reward gates.
EP_TERRAIN_CLASSES = {
    "parkour": 15, "parkour_hurdle": 16, "parkour_flat": 17,
    "parkour_step": 18, "parkour_gap": 19,
}


# ---------------------------------------------------------------------------
# minimal SubTerrain container (replaces isaacgym.terrain_utils.SubTerrain)
# ---------------------------------------------------------------------------
class SubTerrain:
    def __init__(self, width=256, length=256, vertical_scale=1.0, horizontal_scale=1.0):
        self.vertical_scale = vertical_scale
        self.horizontal_scale = horizontal_scale
        self.width = width        # x (forward) pixel count
        self.length = length      # y (lateral) pixel count
        self.height_field_raw = np.zeros((self.width, self.length), dtype=np.int16)
        self.goals = None
        self.idx = 0


def add_roughness(terrain, difficulty, cfg):
    """Port of terrain_utils.random_uniform_terrain (interp2d-free, block upsample)."""
    max_height = (cfg.height[1] - cfg.height[0]) * difficulty + cfg.height[0]
    height = np.random.uniform(cfg.height[0], max_height)
    min_h = int(-height / terrain.vertical_scale)
    max_h = int(height / terrain.vertical_scale)
    step = max(int(0.005 / terrain.vertical_scale), 1)
    heights_range = np.arange(min_h, max_h + 1, step)
    if len(heights_range) == 0:
        return
    ds = cfg.downsampled_scale
    nx = max(int(terrain.width * terrain.horizontal_scale / ds), 1)
    ny = max(int(terrain.length * terrain.horizontal_scale / ds), 1)
    coarse = np.random.choice(heights_range, (nx, ny))
    ix = np.round(np.linspace(0, nx - 1, terrain.width)).astype(int)
    iy = np.round(np.linspace(0, ny - 1, terrain.length)).astype(int)
    up = coarse[np.ix_(ix, iy)]
    terrain.height_field_raw += up.astype(np.int16)


# ---------------------------------------------------------------------------
# parkour sub-terrains (ported verbatim from EP; goals carry lateral offsets)
# ---------------------------------------------------------------------------
def parkour_terrain(terrain, platform_len=2.5, platform_height=0., num_stones=8,
                    x_range=[1.8, 1.9], y_range=[0., 0.1], z_range=[-0.2, 0.2],
                    stone_len=[0.9, 1.0], stone_width=1.0, pad_width=0.1, pad_height=0.5,
                    incline_height=0.1, last_incline_height=0.6, last_stone_len=1.6,
                    pit_depth=[0.5, 1.]):
    goals = np.zeros((num_stones + 2, 2))
    terrain.height_field_raw[:] = -round(np.random.uniform(pit_depth[0], pit_depth[1]) / terrain.vertical_scale)

    mid_y = terrain.length // 2  # length is lateral (y)
    stone_len = np.random.uniform(*stone_len)
    stone_len = 2 * round(stone_len / 2.0, 1)
    stone_len = round(stone_len / terrain.horizontal_scale)
    dis_x_min = stone_len + round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = stone_len + round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    stone_width = round(stone_width / terrain.horizontal_scale)
    last_stone_len = round(last_stone_len / terrain.horizontal_scale)
    incline_height = round(incline_height / terrain.vertical_scale)
    last_incline_height = round(last_incline_height / terrain.vertical_scale)

    dis_x = platform_len - np.random.randint(dis_x_min, dis_x_max) + stone_len // 2
    goals[0] = [platform_len - stone_len // 2, mid_y]
    left_right_flag = np.random.randint(0, 2)
    dis_z = 0
    for i in range(num_stones):
        dis_x += np.random.randint(dis_x_min, dis_x_max)
        pos_neg = round(2 * (left_right_flag - 0.5))
        dis_y = mid_y + pos_neg * np.random.randint(dis_y_min, dis_y_max)
        if i == num_stones - 1:
            dis_x += last_stone_len // 4
            heights = np.tile(np.linspace(-last_incline_height, last_incline_height, stone_width), (last_stone_len, 1)) * pos_neg
            terrain.height_field_raw[dis_x - last_stone_len // 2:dis_x + last_stone_len // 2, dis_y - stone_width // 2: dis_y + stone_width // 2] = heights.astype(int) + dis_z
        else:
            heights = np.tile(np.linspace(-incline_height, incline_height, stone_width), (stone_len, 1)) * pos_neg
            terrain.height_field_raw[dis_x - stone_len // 2:dis_x + stone_len // 2, dis_y - stone_width // 2: dis_y + stone_width // 2] = heights.astype(int) + dis_z
        goals[i + 1] = [dis_x, dis_y]
        left_right_flag = 1 - left_right_flag
    final_dis_x = dis_x + 2 * np.random.randint(dis_x_min, dis_x_max)
    final_platform_start = dis_x + last_stone_len // 2 + round(0.05 / terrain.horizontal_scale)
    terrain.height_field_raw[final_platform_start:, :] = platform_height
    goals[-1] = [min(final_dis_x, terrain.width - 1), mid_y]
    terrain.goals = goals * terrain.horizontal_scale
    _pad_edges(terrain, pad_width, pad_height)


def parkour_hurdle_terrain(terrain, platform_len=2.5, platform_height=0., num_stones=8,
                           stone_len=0.3, x_range=[1.5, 2.4], y_range=[-0.4, 0.4],
                           half_valid_width=[0.4, 0.8], hurdle_height_range=[0.2, 0.3],
                           pad_width=0.1, pad_height=0.5, flat=False):
    goals = np.zeros((num_stones + 2, 2))
    mid_y = terrain.length // 2

    dis_x_min = round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)
    hurdle_height_max = round(hurdle_height_range[1] / terrain.vertical_scale)
    hurdle_height_min = round(hurdle_height_range[0] / terrain.vertical_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    stone_len = round(stone_len / terrain.horizontal_scale)
    dis_x = platform_len
    goals[0] = [platform_len - 1, mid_y]
    for i in range(num_stones):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        dis_x += rand_x
        if not flat:
            terrain.height_field_raw[dis_x - stone_len // 2:dis_x + stone_len // 2, ] = np.random.randint(hurdle_height_min, hurdle_height_max)
            terrain.height_field_raw[dis_x - stone_len // 2:dis_x + stone_len // 2, :mid_y + rand_y - half_valid_width] = 0
            terrain.height_field_raw[dis_x - stone_len // 2:dis_x + stone_len // 2, mid_y + rand_y + half_valid_width:] = 0
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    goals[-1] = [min(final_dis_x, terrain.width - 1), mid_y]
    terrain.goals = goals * terrain.horizontal_scale
    _pad_edges(terrain, pad_width, pad_height)


def parkour_step_terrain(terrain, platform_len=2.5, platform_height=0., num_stones=8,
                         x_range=[0.2, 0.4], y_range=[-0.15, 0.15], half_valid_width=[0.45, 0.5],
                         step_height=0.2, pad_width=0.1, pad_height=0.5):
    goals = np.zeros((num_stones + 2, 2))
    mid_y = terrain.length // 2

    dis_x_min = round((x_range[0] + step_height) / terrain.horizontal_scale)
    dis_x_max = round((x_range[1] + step_height) / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)
    step_height = round(step_height / terrain.vertical_scale)
    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    dis_x = platform_len
    last_dis_x = dis_x
    stair_height = 0
    goals[0] = [platform_len - round(1 / terrain.horizontal_scale), mid_y]
    for i in range(num_stones):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        if i < num_stones // 2:
            stair_height += step_height
        elif i > num_stones // 2:
            stair_height -= step_height
        terrain.height_field_raw[dis_x:dis_x + rand_x, ] = stair_height
        dis_x += rand_x
        terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width] = 0
        terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width:] = 0
        last_dis_x = dis_x
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    goals[-1] = [min(final_dis_x, terrain.width - 1), mid_y]
    terrain.goals = goals * terrain.horizontal_scale
    _pad_edges(terrain, pad_width, pad_height)


def parkour_gap_terrain(terrain, platform_len=2.5, platform_height=0., num_gaps=8,
                        gap_size=0.3, x_range=[1.6, 2.4], y_range=[-1.2, 1.2],
                        half_valid_width=[0.6, 1.2], gap_depth=[0.2, 1.], pad_width=0.1,
                        pad_height=0.5, flat=False):
    goals = np.zeros((num_gaps + 2, 2))
    mid_y = terrain.length // 2

    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    gap_depth = -round(np.random.uniform(gap_depth[0], gap_depth[1]) / terrain.vertical_scale)
    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale)

    terrain.height_field_raw[0:platform_len, :] = platform_height

    gap_size = round(gap_size / terrain.horizontal_scale)
    dis_x_min = round(x_range[0] / terrain.horizontal_scale) + gap_size
    dis_x_max = round(x_range[1] / terrain.horizontal_scale) + gap_size

    dis_x = platform_len
    goals[0] = [platform_len - 1, mid_y]
    last_dis_x = dis_x
    for i in range(num_gaps):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        dis_x += rand_x
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        if not flat:
            terrain.height_field_raw[dis_x - gap_size // 2: dis_x + gap_size // 2, :] = gap_depth
        terrain.height_field_raw[last_dis_x:dis_x, :mid_y + rand_y - half_valid_width] = gap_depth
        terrain.height_field_raw[last_dis_x:dis_x, mid_y + rand_y + half_valid_width:] = gap_depth
        last_dis_x = dis_x
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    goals[-1] = [min(final_dis_x, terrain.width - 1), mid_y]
    terrain.goals = goals * terrain.horizontal_scale
    _pad_edges(terrain, pad_width, pad_height)


def _pad_edges(terrain, pad_width, pad_height):
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    if pad_width <= 0:
        return
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


# ---------------------------------------------------------------------------
# extra locomotion terrains (EP had these but disabled; lane-shaped for B2).
# Goals run straight down the lane centre: these train traversal, not heading.
# ---------------------------------------------------------------------------
def _set_forward_goals(terrain, num_goals):
    mid_y = terrain.length // 2
    x0 = round(2.0 / terrain.horizontal_scale)
    x1 = terrain.width - round(1.0 / terrain.horizontal_scale)
    xs = np.linspace(x0, x1, num_goals)
    goals = np.stack([xs, np.full(num_goals, mid_y)], axis=1)
    terrain.goals = goals * terrain.horizontal_scale


def slope_terrain(terrain, num_goals, max_height=0.5):
    """A hill: ground ramps up to a mid-lane peak then back down, uniform across y."""
    nx = terrain.width
    peak = int(max_height / terrain.vertical_scale)
    xs = np.arange(nx)
    prof = (peak * (1.0 - np.abs(2.0 * xs / max(nx - 1, 1) - 1.0))).astype(np.int16)
    terrain.height_field_raw[:] = prof[:, None]
    _set_forward_goals(terrain, num_goals)


def stairs_terrain(terrain, num_goals, step_height=0.12, step_width=0.4, n_up=4):
    """Full-width stairs: climb n_up steps to a raised platform, then descend.

    The rise is bounded by n_up (a full pyramid over an 18 m lane would be metres tall),
    so the peak stays ~n_up*step_height — sensible for B2.
    """
    hf = terrain.height_field_raw
    nx = terrain.width
    sw = max(int(step_width / terrain.horizontal_scale), 1)
    sh = int(step_height / terrain.vertical_scale)
    x = round(2.0 / terrain.horizontal_scale)   # spawn platform stays flat
    h = 0
    for _ in range(n_up):                        # climb
        h += sh
        hf[x:x + sw, :] = h
        x += sw
    top_end = max(x, nx - round(1.0 / terrain.horizontal_scale) - n_up * sw)
    hf[x:top_end, :] = h                         # raised platform
    x = top_end
    for _ in range(n_up):                        # descend
        h -= sh
        hf[x:x + sw, :] = max(h, 0)
        x += sw
    hf[x:, :] = 0
    _set_forward_goals(terrain, num_goals)


def discrete_obstacles_terrain(terrain, num_goals, max_height=0.15, min_size=0.5,
                               max_size=2.0, num_rects=20, platform_len=2.0):
    """Scattered raised/lowered rectangles (isaacgym port); spawn platform kept flat."""
    max_h = int(max_height / terrain.vertical_scale)
    min_size = max(int(min_size / terrain.horizontal_scale), 1)
    max_size = max(int(max_size / terrain.horizontal_scale), min_size + 4)
    (i, j) = terrain.height_field_raw.shape
    height_range = [-max_h, -max_h // 2, max_h // 2, max_h]
    width_range = range(min_size, max_size, 4)
    length_range = range(min_size, max_size, 4)
    for _ in range(num_rects):
        width = np.random.choice(width_range)
        length = np.random.choice(length_range)
        start_i = np.random.choice(range(0, max(i - width, 1), 4))
        start_j = np.random.choice(range(0, max(j - length, 1), 4))
        terrain.height_field_raw[start_i:start_i + width, start_j:start_j + length] = np.random.choice(height_range)
    terrain.height_field_raw[0:round(platform_len / terrain.horizontal_scale), :] = 0
    _set_forward_goals(terrain, num_goals)


def convert_heightfield_to_trimesh(height_field_raw, horizontal_scale, vertical_scale, slope_threshold=None):
    """Grid heightfield -> (vertices, triangles, x-edge mask), as in EP."""
    hf = height_field_raw
    num_rows, num_cols = hf.shape
    y = np.linspace(0, (num_cols - 1) * horizontal_scale, num_cols)
    x = np.linspace(0, (num_rows - 1) * horizontal_scale, num_rows)
    yy, xx = np.meshgrid(y, x)
    move_x = np.zeros((num_rows, num_cols))
    if slope_threshold is not None:
        slope_threshold *= horizontal_scale / vertical_scale
        move_y = np.zeros((num_rows, num_cols))
        move_corners = np.zeros((num_rows, num_cols))
        move_x[:num_rows - 1, :] += (hf[1:num_rows, :] - hf[:num_rows - 1, :] > slope_threshold)
        move_x[1:num_rows, :] -= (hf[:num_rows - 1, :] - hf[1:num_rows, :] > slope_threshold)
        move_y[:, :num_cols - 1] += (hf[:, 1:num_cols] - hf[:, :num_cols - 1] > slope_threshold)
        move_y[:, 1:num_cols] -= (hf[:, :num_cols - 1] - hf[:, 1:num_cols] > slope_threshold)
        move_corners[:num_rows - 1, :num_cols - 1] += (hf[1:num_rows, 1:num_cols] - hf[:num_rows - 1, :num_cols - 1] > slope_threshold)
        move_corners[1:num_rows, 1:num_cols] -= (hf[:num_rows - 1, :num_cols - 1] - hf[1:num_rows, 1:num_cols] > slope_threshold)
        xx += (move_x + move_corners * (move_x == 0)) * horizontal_scale
        yy += (move_y + move_corners * (move_y == 0)) * horizontal_scale
    vertices = np.zeros((num_rows * num_cols, 3), dtype=np.float32)
    vertices[:, 0] = xx.flatten()
    vertices[:, 1] = yy.flatten()
    vertices[:, 2] = hf.flatten() * vertical_scale
    triangles = -np.ones((2 * (num_rows - 1) * (num_cols - 1), 3), dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = np.arange(0, num_cols - 1) + i * num_cols
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        start = 2 * i * (num_cols - 1)
        stop = start + 2 * (num_cols - 1)
        triangles[start:stop:2, 0] = ind0
        triangles[start:stop:2, 1] = ind3
        triangles[start:stop:2, 2] = ind1
        triangles[start + 1:stop:2, 0] = ind0
        triangles[start + 1:stop:2, 1] = ind2
        triangles[start + 1:stop:2, 2] = ind3
    return vertices, triangles, move_x != 0


def dilate_x_edges(edge_mask, half_width):
    """EP's binary dilation with a (2*half_width+1, 1) all-ones kernel."""
    result = edge_mask.copy()
    for shift in range(1, min(half_width, edge_mask.shape[0] - 1) + 1):
        result[shift:] |= edge_mask[:-shift]
        result[:-shift] |= edge_mask[shift:]
    return result


# ---------------------------------------------------------------------------
# full curriculum terrain builder (ports EP Terrain.curiculum / add_terrain_to_map)
# ---------------------------------------------------------------------------
class _ExtremeParkourTerrainBuilder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.hscale = cfg.horizontal_scale
        self.vscale = cfg.vertical_scale
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.num_goals = cfg.num_goals
        self._type_names = [t[0] for t in cfg.terrain_types]
        weights = np.array([t[1] for t in cfg.terrain_types], dtype=float)
        self.proportions = np.cumsum(weights / weights.sum())

        self.length_per_env_pixels = int(self.env_length / self.hscale)
        self.width_per_env_pixels = int(self.env_width / self.hscale)
        self.border = int(cfg.border_size / self.hscale)
        self.tot_rows = cfg.num_rows * self.length_per_env_pixels + 2 * self.border
        self.tot_cols = cfg.num_cols * self.width_per_env_pixels + 2 * self.border

        self.height_field_raw = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        self.terrain_classes = np.zeros((cfg.num_rows, cfg.num_cols), dtype=np.int64)
        self.goals = np.zeros((cfg.num_rows, cfg.num_cols, cfg.num_goals, 3))

        for j in range(cfg.num_cols):
            for i in range(cfg.num_rows):
                difficulty = i / max(cfg.num_rows - 1, 1)
                choice = j / cfg.num_cols + 0.001
                terrain = self._make_terrain(choice, difficulty)
                self._add_terrain_to_map(terrain, i, j)

        self.vertices, self.triangles, self.x_edge_mask = convert_heightfield_to_trimesh(
            self.height_field_raw, self.hscale, self.vscale, cfg.slope_threshold
        )
        half_edge_width = int(cfg.edge_width_thresh / self.hscale)
        self.x_edge_mask = dilate_x_edges(self.x_edge_mask, half_edge_width)
        # shift so tile (0,0) content starts at world origin (cancel the border offset)
        self.vertices[:, 0] -= cfg.border_size
        self.vertices[:, 1] -= cfg.border_size

        # uniform geometric scale-up: multiply all world coordinates (mesh xyz, env origins,
        # goals) by cfg.scale. The pixel heightfield is untouched, so the whole terrain grows
        # by `scale` relative to the fixed-size robot while the triangle count stays constant.
        s = getattr(cfg, "scale", 1.0)
        if s != 1.0:
            self.vertices *= s
            self.env_origins *= s
            self.goals *= s

    def _make_terrain(self, choice, difficulty):
        t = SubTerrain(width=self.length_per_env_pixels, length=self.width_per_env_pixels,
                       vertical_scale=self.vscale, horizontal_scale=self.hscale)
        d = difficulty * self.cfg.difficulty_scale
        ns = self.num_goals - 2
        y_range = list(self.cfg.y_range)
        idx = min(int(np.searchsorted(self.proportions, choice, side="right")), len(self._type_names) - 1)
        name = self._type_names[idx]
        if name == "parkour":
            parkour_terrain(t, num_stones=ns, x_range=[-0.1, 0.1 + 0.3 * d], y_range=[0.2, 0.3 + 0.1 * d],
                            incline_height=0.25 * d, stone_len=[0.9 - 0.3 * d, 1 - 0.2 * d], stone_width=1.0,
                            last_incline_height=0.25 * d + 0.1 - 0.1 * d, pad_height=0, pit_depth=[0.2, 1])
        elif name == "parkour_hurdle":
            parkour_hurdle_terrain(t, num_stones=ns, stone_len=0.1 + 0.3 * d,
                                   hurdle_height_range=[0.1 + 0.1 * d, 0.15 + 0.25 * d], pad_height=0,
                                   x_range=[1.2, 2.2], y_range=y_range, half_valid_width=[0.4, 0.8])
        elif name == "parkour_flat":
            parkour_hurdle_terrain(t, num_stones=ns, stone_len=0.1 + 0.3 * d,
                                   hurdle_height_range=[0.1 + 0.1 * d, 0.15 + 0.15 * d], pad_height=0,
                                   y_range=y_range, half_valid_width=[0.45, 1], flat=True)
        elif name == "parkour_step":
            parkour_step_terrain(t, num_stones=ns, step_height=0.1 + 0.35 * d, x_range=[0.3, 1.5],
                                 y_range=y_range, half_valid_width=[0.5, 1], pad_height=0)
        elif name == "parkour_gap":
            parkour_gap_terrain(t, num_gaps=ns, gap_size=0.1 + 0.7 * d, gap_depth=[0.2, 1], pad_height=0,
                                x_range=[0.8, 1.5], y_range=y_range, half_valid_width=[0.6, 1.2])
        elif name == "slope":
            slope_terrain(t, self.num_goals, max_height=0.3 + 0.4 * d)
        elif name == "stairs":
            stairs_terrain(t, self.num_goals, step_height=0.05 + 0.10 * d, step_width=0.30)
        elif name == "discrete":
            discrete_obstacles_terrain(t, self.num_goals, max_height=0.05 + 0.15 * d)
        else:
            raise ValueError(f"Unknown terrain type '{name}'")
        add_roughness(t, difficulty, self.cfg)
        t.idx = idx
        return t

    def _add_terrain_to_map(self, terrain, i, j):
        sx = self.border + i * self.length_per_env_pixels
        ex = sx + self.length_per_env_pixels
        sy = self.border + j * self.width_per_env_pixels
        ey = sy + self.width_per_env_pixels
        self.height_field_raw[sx:ex, sy:ey] = terrain.height_field_raw

        env_origin_x = i * self.env_length + 1.0
        env_origin_y = (j + 0.5) * self.env_width
        env_origin_z = 0.0  # origin_zero_z
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]
        self.terrain_classes[i, j] = EP_TERRAIN_CLASSES.get(self._type_names[terrain.idx], -1)
        self.goals[i, j, :, :2] = terrain.goals + [i * self.env_length, j * self.env_width]
        self.goals[i, j, :, 2] = env_origin_z


# ---------------------------------------------------------------------------
# config + importer
# ---------------------------------------------------------------------------
@configclass
class ExtremeParkourTerrainCfg:
    """Parameters for the ported Extreme Parkour heightfield terrain."""

    terrain_length: float = 18.0         # lane length (x / forward) per tile [m] (EP: 18)
    terrain_width: float = 4.0           # lane width (y / lateral) per tile [m] (EP: 4)
    horizontal_scale: float = 0.1        # heightfield resolution [m/pixel] (EP: 0.05; coarser here)
    vertical_scale: float = 0.005        # height quantization [m]
    border_size: float = 2.0             # flat border around the whole terrain [m]
    num_rows: int = 10                   # difficulty levels (curriculum)
    num_cols: int = 10                   # type columns (spread across parkour types)
    num_goals: int = 8
    slope_threshold: float = 1.5
    edge_width_thresh: float = 0.05     # upstream x-edge dilation width, before geometric scale-up
    y_range: tuple = (-0.4, 0.4)         # lateral goal offset range (zig-zag)
    height: tuple = (0.02, 0.06)         # add_roughness amplitude range
    downsampled_scale: float = 0.075
    # (name, weight) per terrain type, weights normalized. Parkour types zig-zag goals
    # (heading); slope/stairs/discrete run goals straight down the lane (traversal).
    terrain_types: tuple = (
        ("parkour_hurdle", 0.25),
        ("parkour_flat", 0.25),
        ("parkour_step", 0.25),
        ("parkour_gap", 0.25),
    )
    difficulty_scale: float = 1.0        # global obstacle-size scaler (lower = easier for B2)
    # uniform geometric scale-up of the whole terrain (EP params are Go1-sized; B2 is ~2x).
    # Applied to mesh / env origins / goals, so obstacles, spacing, heights and lane width all
    # grow by this factor relative to the fixed-size robot. Mesh triangle count is unchanged.
    scale: float = 2.0
    # (terrain_length, terrain_width) * scale; the env's terrain-level curriculum reads size[0]
    size: tuple = (36.0, 8.0)


class ExtremeParkourTerrainImporter(TerrainImporter):
    """Builds the ported EP heightfield, imports it as one mesh, exposes ``terrain_goals``."""

    def __init__(self, cfg):
        cfg.validate()
        self.cfg = cfg
        self.device = SimulationContext.instance().device  # type: ignore
        self.terrain_prim_paths = list()
        self.terrain_origins = None
        self.env_origins = None
        self._terrain_flat_patches = dict()
        self.terrain_goals = None

        if self.cfg.terrain_type != "generator" or self.cfg.terrain_generator is None:
            raise ValueError("ExtremeParkourTerrainImporter requires terrain_type='generator' with a terrain_generator cfg.")

        builder = _ExtremeParkourTerrainBuilder(self.cfg.terrain_generator)
        mesh = trimesh.Trimesh(vertices=builder.vertices, faces=builder.triangles)
        self.import_mesh("terrain", mesh)
        self.configure_env_origins(builder.env_origins)       # curriculum: terrain_levels/types
        # absolute world goals, gathered per env by [terrain_level, terrain_type]
        self.terrain_goals = torch.tensor(builder.goals, dtype=torch.float, device=self.device)
        self.terrain_classes = torch.tensor(builder.terrain_classes, dtype=torch.long, device=self.device)
        self.x_edge_mask = torch.tensor(builder.x_edge_mask, dtype=torch.bool, device=self.device)
        # The mesh was shifted by -border_size, then uniformly scaled. Apply the
        # same transform when converting world foot positions back to grid cells.
        scale = self.cfg.terrain_generator.scale
        self.heightfield_horizontal_scale = self.cfg.terrain_generator.horizontal_scale * scale
        self.heightfield_border_size = self.cfg.terrain_generator.border_size * scale

        self.set_debug_vis(self.cfg.debug_vis)


# default curriculum config (terrain name: "extreme_parkour")
EXTREME_PARKOUR_TERRAINS_CFG = ExtremeParkourTerrainCfg()
