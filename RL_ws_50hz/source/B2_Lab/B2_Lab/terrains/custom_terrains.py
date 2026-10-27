"""프로젝트 로컬 terrain 생성 설정.

주의: ``CUSTOM_TERRAINS_CFG`` / ``CURRICULUM_TERRAINS_CFG`` 의 원본(4.5 IsaacLab 내부에
직접 추가돼 있던 정의)은 이 머신에 남아 있지 않아, IsaacLab 2.3.2 의
``ROUGH_TERRAINS_CFG`` 를 기반으로 재구성한 것입니다. 학습에서 실제로 사용할 경우
sub-terrain 비율/파라미터를 로봇(B2)에 맞게 다시 튜닝하세요.

- ``ROUGH_TERRAINS_CFG`` : IsaacLab 기본값을 그대로 재노출.
- ``CUSTOM_TERRAINS_CFG`` : curriculum 없이 섞인 지형(play/평가용). ``curriculum=False``.
- ``CURRICULUM_TERRAINS_CFG`` : 난이도 상승 curriculum 학습용. ``curriculum=True``.
"""

import os
from dataclasses import MISSING

import numpy as np
import trimesh

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.terrains.terrain_generator_cfg import SubTerrainBaseCfg
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass

# IsaacLab 2.3.2 기본 rough terrain 을 그대로 재노출 (호환성 유지)
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # noqa: F401

# 이 패키지 안에 복사해 둔 메쉬 파일들이 있는 디렉터리.
MESH_DIR = os.path.join(os.path.dirname(__file__), "meshes")


# ---------------------------------------------------------------------------
# STL/OBJ 메쉬를 그대로 읽어 지형으로 올리는 커스텀 sub-terrain
#   - IsaacLab 의 sub-terrain 은 "(difficulty, cfg) -> (list[trimesh], origin)"
#     형태의 함수 하나로 정의된다. 아래 함수가 STL 을 읽어 스케일/회전/배치한 뒤
#     타일 바닥에 얹고, (원하면) 주변을 채우는 평지 plane 도 같이 반환한다.
#   - CAD 좌표는 보통 단위가 없으므로 ``scale`` 로 실제 m 로 변환한다.
#     이 프로젝트 STL 은 cm 로 그려졌으므로 기본값 0.01 (cm -> m).
# ---------------------------------------------------------------------------
def imported_mesh_terrain(
    difficulty: float, cfg: "MeshImportedTerrainCfg"
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """STL/OBJ 파일을 읽어 하나의 sub-terrain 으로 배치한다.

    반환하는 메쉬는 로컬 좌표계에서 (0,0) ~ (size[0], size[1]) 범위를 차지하도록
    배치된다(IsaacLab 규약). 이후 terrain generator 가 각 타일 위치로 옮긴다.

    Args:
        difficulty: 0~1 난이도. 고정 형상이라 기본적으로 무시된다.
        cfg: 이 sub-terrain 의 설정.

    Returns:
        (메쉬 리스트, origin) 튜플. origin 은 로봇 스폰 기준점(로컬 좌표, m).
    """
    # 1) 메쉬 로드 (process=False: CAD 좌표/정점 보존)
    mesh = trimesh.load_mesh(cfg.file_path, process=False)

    # 2) 스케일 (스칼라 또는 축별 3-튜플)
    scale = cfg.scale
    if not isinstance(scale, (tuple, list)):
        scale = (scale, scale, scale)
    mesh.apply_scale(np.asarray(scale, dtype=float))

    # 3) z 축 기준 yaw 회전 (도 단위, 메쉬 중심 기준)
    if cfg.yaw_deg != 0.0:
        center = mesh.bounds.mean(axis=0)
        rot = trimesh.transformations.rotation_matrix(np.deg2rad(cfg.yaw_deg), [0.0, 0.0, 1.0], center)
        mesh.apply_transform(rot)

    # 4) 배치: XY 는 타일 중심(+object_offset)으로, Z 는 바닥(min z)이 0 이 되도록 얹는다.
    lo, hi = mesh.bounds
    center_xy = (lo[:2] + hi[:2]) / 2.0
    target_x = cfg.size[0] / 2.0 + cfg.object_offset[0]
    target_y = cfg.size[1] / 2.0 + cfg.object_offset[1]
    mesh.apply_translation(
        [target_x - center_xy[0], target_y - center_xy[1], -lo[2] + cfg.z_offset]
    )

    # 5) 주변을 채우는 평지 plane (타일 전체 (0,0)~(size)). 없으면 물체 밖은 빈 공간.
    meshes: list[trimesh.Trimesh] = []
    if cfg.add_ground_plane:
        meshes.append(make_plane(cfg.size, 0.0, center_zero=False))
    meshes.append(mesh)

    # 6) 로봇 스폰 origin: 타일 중심 + spawn_offset, 평지(z=0) 위.
    origin = np.array(
        [
            cfg.size[0] / 2.0 + cfg.spawn_offset[0],
            cfg.size[1] / 2.0 + cfg.spawn_offset[1],
            0.0,
        ]
    )
    return meshes, origin


@configclass
class MeshImportedTerrainCfg(SubTerrainBaseCfg):
    """STL/OBJ 메쉬 파일을 그대로 읽어 배치하는 sub-terrain 설정.

    STEP(.stp/.step) 은 trimesh 기본으로는 못 읽는다. 필요하면 CAD 툴에서 STL/OBJ 로
    내보내거나, ``cascadio``/``gmsh`` 같은 백엔드를 설치해야 한다.
    """

    function = imported_mesh_terrain

    file_path: str = MISSING
    """읽어올 메쉬 파일 경로 (절대경로 권장). ``MESH_DIR`` 밑 파일을 쓰면 편하다."""

    scale: float | tuple[float, float, float] = 0.01
    """원본 좌표 -> m 변환 배율. 이 프로젝트 STL 은 cm 이므로 0.01."""

    yaw_deg: float = 0.0
    """z 축 기준 회전(도). 지형 방향을 로봇 진행 방향에 맞출 때 사용."""

    object_offset: tuple[float, float] = (0.0, 0.0)
    """타일 중심 대비 물체(메쉬) 중심의 XY 오프셋 (m)."""

    spawn_offset: tuple[float, float] = (0.0, 0.0)
    """타일 중심 대비 로봇 스폰 위치의 XY 오프셋 (m). 물체와 겹치지 않게 앞쪽 평지로."""

    z_offset: float = 0.0
    """물체를 바닥에서 살짝 띄우거나 묻을 때의 Z 오프셋 (m). 기본 0(바닥에 얹음)."""

    add_ground_plane: bool = True
    """물체 주변을 채우는 평지 plane 을 함께 생성할지 여부."""


# ---------------------------------------------------------------------------
# CUSTOM_TERRAINS_CFG
#   curriculum 을 쓰지 않고 여러 지형을 고르게 섞어 배치한다. play 스크립트에서
#   ``.replace(num_rows=2, num_cols=2, curriculum=False)`` 형태로 사용된다.
# ---------------------------------------------------------------------------
CUSTOM_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(
            proportion=0.2,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2, noise_range=(0.02, 0.10), noise_step=0.02, border_width=0.25
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.2, grid_width=0.45, grid_height_range=(0.05, 0.2), platform_width=2.0
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.18),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.18),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
    },
)
"""curriculum 없이 여러 지형을 섞어 배치한 설정 (재구성본)."""


# ---------------------------------------------------------------------------
# CURRICULUM_TERRAINS_CFG
#   난이도가 row 방향으로 상승하는 curriculum 학습용. ``curriculum=True``.
# ---------------------------------------------------------------------------
CURRICULUM_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(
            proportion=0.2,
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.4,
            # step_height_range=(0.05, 0.23),
            step_height_range=(0.05, 0.26),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.4,
            # step_height_range=(0.05, 0.23),
            step_height_range=(0.05, 0.26),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        # "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        #     proportion=0.2, grid_width=0.45, grid_height_range=(0.05, 0.2), platform_width=2.0
        # ),
        # "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
        #     proportion=0.2, noise_range=(0.02, 0.10), noise_step=0.02, border_width=0.25
        # ),
        # "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        #     proportion=0.3, slope_range=(0.0, 0.6), platform_width=2.0, border_width=0.25
        # ),
        # "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        #     proportion=0.3, slope_range=(0.0, 0.6), platform_width=2.0, border_width=0.25
        # ),
        # "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        #     proportion=0.4, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        # ),
        # "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        #     proportion=0.4, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        # ),
    },
)
# """row 방향으로 난이도가 상승하는 curriculum terrain 설정 (재구성본)."""
# CURRICULUM_TERRAINS_CFG = TerrainGeneratorCfg(
#     size=(8.0, 8.0),
#     border_width=20.0,
#     num_rows=10,
#     num_cols=20,
#     horizontal_scale=0.1,
#     vertical_scale=0.005,
#     slope_threshold=0.75,
#     use_cache=False,
#     curriculum=True,
#     sub_terrains={
#         "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
#             proportion=0.2, noise_range=(0.02, 0.10), noise_step=0.02, border_width=0.25
#         ),
#     },
# )


class PlayTerrainGenerator(TerrainGenerator):
    """PLAY 전용: sub_terrains 선언 순서대로 행(level)마다 한 종류를 배치한다.

    curriculum=False로 사용하며 proportion은 무시한다. 같은 행의 각 열은
    동일한 종류의 지형을 사용하되, 난이도는 difficulty_range에서 각각 추출한다.
    """

    def _generate_random_terrains(self):
        if self.cfg.num_rows != len(self.cfg.sub_terrains):
            raise ValueError(
                "PLAY terrain requires one row per terrain type: "
                f"num_rows={self.cfg.num_rows}, sub_terrains={len(self.cfg.sub_terrains)}."
            )
        for row, sub_cfg in enumerate(self.cfg.sub_terrains.values()):
            for col in range(self.cfg.num_cols):
                difficulty = self.np_rng.uniform(*self.cfg.difficulty_range)
                mesh, origin = self._get_terrain_mesh(difficulty, sub_cfg)
                self._add_sub_terrain(mesh, origin, row, col, sub_cfg)


# ---------------------------------------------------------------------------
# PLAY_TERRAINS_CFG
#   play/평가 전용. level(row)별 종류 고정, 각 행의 3개 타일은 난이도만 랜덤.
#   0=계단, 1=역계단, 2=박스, 3=러프, 4=경사, 5=역경사, 6=평지.
#   play_b2.py의 min/max_init_terrain_level로 선택한다(양 끝 포함).
#   계단/박스/러프는 중간대 범위, 경사/역경사는 slope=0.4 고정.
# ---------------------------------------------------------------------------
PLAY_TERRAINS_CFG = TerrainGeneratorCfg(
    class_type=PlayTerrainGenerator,
    size=(8.0, 8.0),          # 타일 크기는 유지(계단/플랫폼 형상 보존)
    border_width=20.0,
    num_rows=7,               # 각 level에 한 종류씩 (sub_terrains 선언 순서)
    num_cols=3,               # 종류별 3개 타일, 총 21개
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={
        # 계단 0.05~0.23 → 중간대 0.10~0.16
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.15, 0.15),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.15, 0.15),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        # 박스 0.05~0.2 → 중간대 0.08~0.14
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.2, grid_width=0.45, grid_height_range=(0.08, 0.14), platform_width=2.0
        ),
        # 러프 0.02~0.10 → 중간대 0.04~0.075
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2, noise_range=(0.04, 0.075), noise_step=0.02, border_width=0.25
        ),
        # 경사/역경사: slope=0.4 고정
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.4, 0.4), platform_width=2.0, border_width=0.25
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.4, 0.4), platform_width=2.0, border_width=0.25
        ),
        # level 6: 평지 (기존 level 0~5 순서 유지)
        "flat": terrain_gen.MeshPlaneTerrainCfg(),
    },
)
"""play/평가 전용: level 0~6으로 종류를 선택하는 7행 × 3열 지형."""


# ---------------------------------------------------------------------------
# STL_TERRAINS_CFG
#   내가 직접 그린 STL 두 개(야외 작은 슬로프 / 실험실 계단)를 그대로 얹은 지형.
#   curriculum 없이 타일별로 하나씩 배치한다(play/평가용). 아래처럼 사용:
#
#     terrain = TerrainImporterCfg(
#         prim_path="/World/ground",
#         terrain_type="generator",
#         terrain_generator=STL_TERRAINS_CFG,
#         ...
#     )
#
#   좌표 단위는 cm 이므로 scale=0.01 (cm -> m). 슬로프는 x축, 계단은 y축으로
#   상승하므로 각각 -x / -y 쪽 평지에 로봇을 스폰시킨다(spawn_offset).
# ---------------------------------------------------------------------------
STL_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=1,
    num_cols=2,          # 슬로프 1열 + 계단 1열
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={
        # 야외 작은 슬로프: 원본 약 2.0m(x) x 0.74m(y) x 0.53m(z) 언덕(대칭 ramp).
        "outdoor_slope": MeshImportedTerrainCfg(
            proportion=0.5,
            file_path=os.path.join(MESH_DIR, "outdoor_small_slope.STL"),
            scale=0.01,
            spawn_offset=(-2.5, 0.0),   # 슬로프(-x) 앞 평지에서 시작해 +x 로 진입
        ),
        # 실험실 계단: 원본 약 1.18m(x) x 0.9m(y) x 0.3m(z), y축으로 상승.
        "lab_stairs": MeshImportedTerrainCfg(
            proportion=0.5,
            file_path=os.path.join(MESH_DIR, "lab_stairs.STL"),
            scale=0.01,
            spawn_offset=(0.0, -2.5),   # 계단(-y) 앞 평지에서 시작해 +y 로 진입
        ),
    },
)
"""내가 그린 STL 두 개를 그대로 얹은 play/평가용 지형 설정."""
