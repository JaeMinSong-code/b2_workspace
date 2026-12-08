"""Training terrain: rough flat ground, rough stairs in both directions, and a random box grid.

The flat and stair tiles are height fields with random blocks added on top (as Extreme Parkour's
`add_roughness` did in visionRL_ws_50hz), so that dragging the feet catches everywhere
and the policy has to lift them. Set `roughness=(0.0, 0.0)` for a smooth tile.
"""

from dataclasses import MISSING

import numpy as np

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field import hf_terrains
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass


def _roughness(shape, difficulty, cfg):
    """Independent random height per height-field pixel, uniform in +-amplitude (5 mm steps)."""
    amplitude = cfg.roughness[0] + difficulty * (cfg.roughness[1] - cfg.roughness[0])
    limit = int(amplitude / cfg.vertical_scale)
    if limit <= 0:
        return np.zeros(shape, dtype=np.int16)
    step = max(int(0.005 / cfg.vertical_scale), 1)
    return np.random.choice(np.arange(-limit, limit + 1, step), shape).astype(np.int16)


@height_field_to_mesh
def rough_flat_terrain(difficulty, cfg):
    shape = (int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale))
    return _roughness(shape, difficulty, cfg)


@height_field_to_mesh
def rough_stairs_terrain(difficulty, cfg):
    stairs = hf_terrains.pyramid_stairs_terrain.__wrapped__(difficulty, cfg)
    return stairs + _roughness(stairs.shape, difficulty, cfg)


@configclass
class RoughFlatTerrainCfg(terrain_gen.height_field.hf_terrains_cfg.HfTerrainBaseCfg):
    function = rough_flat_terrain
    roughness: tuple[float, float] = MISSING
    """Block height amplitude [m] at difficulty 0 and 1."""


@configclass
class RoughStairsTerrainCfg(terrain_gen.HfPyramidStairsTerrainCfg):
    function = rough_stairs_terrain
    roughness: tuple[float, float] = MISSING
    """Block height amplitude [m] at difficulty 0 and 1."""


ROUGHNESS = (0.01, 0.02)   # +-1 cm on level 0, +-2 cm on level 9, per 10 cm pixel

# Rows are difficulty levels (0 = easiest), columns are split by `proportion`
# in the order below. Robots spawn at the centre of their tile.
TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    # Height jumps above slope_threshold x horizontal_scale (2.5 cm) get a vertical face; smaller
    # ones stay ramps. 0.75 would turn every step below 7.5 cm and all the roughness into ramps.
    slope_threshold=0.25,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": RoughFlatTerrainCfg(proportion=0.25, roughness=ROUGHNESS),
        # Platform on top: the robot walks down.
        "pyramid_stairs": RoughStairsTerrainCfg(
            proportion=0.25, step_height_range=(0.05, 0.18), step_width=0.3,
            platform_width=3.0, border_width=1.0, roughness=ROUGHNESS,
        ),
        # Platform at the bottom: the robot walks up.
        "pyramid_stairs_inv": RoughStairsTerrainCfg(
            proportion=0.25, step_height_range=(0.05, 0.26), step_width=0.3,
            platform_width=3.0, border_width=1.0, inverted=True, roughness=ROUGHNESS,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.25, grid_width=0.45, grid_height_range=(0.08, 0.14), platform_width=2.0,
        ),
    },
)
