"""Shared configuration for B2 parkour teacher and depth student."""

import isaaclab.envs.mdp as mdp  # mdp: 강화학습 환경의 행동, 관찰, 보상 함수들
import isaaclab.sim as sim_utils  # sim_utils: 시뮬레이션 관련 유틸리티 (물리, 재질 등)
from isaaclab.assets import ArticulationCfg  # ArticulationCfg: 로봇 관절 시스템 설정
from isaaclab.envs import DirectRLEnvCfg  # DirectRLEnvCfg: 직접 강화학습 환경의 기본 설정 클래스
from isaaclab.managers import EventTermCfg as EventTerm  # EventTerm: 환경 랜덤화 이벤트 설정
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg  # InteractiveSceneCfg: 다중 환경 씬 설정
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, TiledCameraCfg, patterns  # ContactSensorCfg: 접촉 센서 설정, RayCasterCfg: 레이 캐스터 센서 설정
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg  # TerrainImporterCfg: 지형 생성 설정
from isaaclab.utils import configclass
from B2_Lab.robots.B2_robot import B2_CFG  # isort: skip
from B2_Lab.terrains import CURRICULUM_TERRAINS_CFG  # isort: skip
from B2_Lab.terrains import EXTREME_PARKOUR_TERRAINS_CFG, ExtremeParkourTerrainImporter  # isort: skip


@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*"),
            "static_friction_range": (0.5, 1.25),
            "dynamic_friction_range": (0.4, 1.0),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 64,
            # 샘플별로 dynamic <= static 을 보장 (물리적 일관성)
            "make_consistent": True,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-5.0, 5.0),  # 더 작은 값으로 변경
            "operation": "add",
        },
    )

    # Actuator gains randomization (privileged obs의 stiffness/damping 항이 이 값을 반영)
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.9, 1.1),     # ±10%
            "damping_distribution_params": (0.85, 1.15),     # ±15%
            "operation": "scale",  # 기본값에 곱하기
        },
    )

    # 주기적 외란 (base 속도에 push 주입) — 실기 강건성용, 약하게 설정
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
        },
    )

    # Joint friction randomization
    randomize_joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup", 
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.0, 0.05),    # 관절 마찰 추가
            "operation": "add",
        },
    )


@configclass
class B2LabEnvCfg(DirectRLEnvCfg):
    episode_length_s = 100.0
    decimation = 4
    action_scale = 0.25
    hip_roll_action_scale_factor = 0.5
    action_space = 12          # B2 : 12-DOF
    state_space = 0
    target_height = 0.55

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,   # 200 Hz 물리 (기존 400). decimation=4 → policy 50 Hz
        render_interval=decimation,
        gravity=(0.0, 0.0, -9.81),  # 중력 명시적 설정
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        # Parkour terrain (1.6M-tri obstacle mesh) + 4096 envs produces far more contact
        # patches than the PhysX default (163840). Raise the GPU buffers to avoid
        # "Patch buffer overflow" errors, especially as the curriculum reaches harder tiles.
        physx=sim_utils.PhysxCfg(
            gpu_max_rigid_patch_count=2**22,          # 4.19M (default 163840)
            gpu_found_lost_pairs_capacity=2**22,       # default 2**21
            gpu_total_aggregate_pairs_capacity=2**22,  # default 2**21
        ),
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    terrain_curriculum: bool = False

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    events: EventCfg = EventCfg()

    robot: ArticulationCfg = B2_CFG.replace(
        spawn=B2_CFG.spawn.replace(activate_contact_sensors=True)
    )

    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.005,
        track_air_time=True
    )

    height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.0, 1.0]),
        mesh_prim_paths=["/World/ground"],
    )

    foot_scanner_FL = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/FL_foot",
        ray_alignment="yaw",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.30)),   # 발 위 30cm에서 시작
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.20, 0.20]),
        max_distance=1.0,
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )

    foot_scanner_FR = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/FR_foot",
        ray_alignment="yaw",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.30)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.20, 0.20]),
        max_distance=1.0,
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )

    foot_scanner_RL = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/RL_foot",
        ray_alignment="yaw",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.30)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.20, 0.20]),
        max_distance=1.0,
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )

    foot_scanner_RR = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/RR_foot",
        ray_alignment="yaw",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.30)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.20, 0.20]),
        max_distance=1.0,
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )

    debug_viz: bool = False
    foot_radius: float = 0.035
    enable_depth: bool = False  # enabled explicitly for the vision student
    num_proprio: int = 49
    num_scandots: int = 121          # existing height scanner: 11x11 grid

    num_priv_explicit: int = 3            # base linear velocity (explicit privileged)

    num_privileged_obs: int = 33    # existing privileged_obs_buf (fric/gains/contact/com)

    num_history_len: int = 10
    num_observations: int = 49 + 121 + 3 + 33 + 10 * 49  # = 696
    depth_width: int = 87
    depth_height: int = 58
    depth_near: float = 0.05
    depth_far: float = 2.0

    depth_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/base_link/front_depth_cam",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.30, 0.0, 0.05),
            rot=(0.9961947, 0.0, 0.0871557, 0.0),  # ~10 deg pitch-down about y (w,x,y,z)
            convention="ros",
        ),
        data_types=["distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=12.0,
            horizontal_aperture=22.78,   # ~87 deg HFOV with focal_length=12
            clipping_range=(0.05, 2.0),
        ),
        width=87,
        height=58,
        update_period=0.0,  # refresh each control step; rendered only when RTX sensors active
    )

    class goals:
        num_goals = 8              # waypoints per course (must match the terrain cfg)
        spacing = 1.5              # plane fallback only: m between forward goals from spawn
        next_goal_threshold = 0.4  # m xy-radius that starts the dwell timer (EP: 0.2 on Go1)
        reach_goal_delay = 0.1     # s to dwell within the radius before advancing (EP)

    class rewards:
        class scales:
            # task
            tracking_goal_vel = 1.5
            tracking_yaw = 0.5
            # base regularization
            lin_vel_z = -1.0
            ang_vel_xy = -0.05
            orientation = -1.0
            # joint / actuation regularization
            # Exact Extreme Parkour scales (chengxuxin/extreme-parkour, d2ffe27).
            dof_acc = -2.5e-7
            torques = -1.0e-5
            delta_torques = -1.0e-7
            action_rate = -0.1
            hip_pos = -0.5
            dof_error = -0.04
            # contact
            collision = -10.0
            feet_stumble = -1.0
            feet_edge = -1.0
        only_positive_rewards = False
        tracking_sigma = 0.2
        kappa_gait_probs = 0.07

    class commands:
        speed_range = [0.5, 1.5]  # forward speed (m/s)
        resampling_time = 10.0
        zero_command_threshold = 0.05
    observation_space = num_observations


@configclass
class B2LabTerrainEnvCfg(B2LabEnvCfg):
    """Parkour on the Extreme-Parkour obstacle terrain with difficulty curriculum.

    Each course tile (hurdle / gap / step / flat) carries waypoint goals placed at its
    obstacles, so heading + goal-velocity rewards point at the real geometry rather than
    a straight forward line; feet_edge activates on the terrain discontinuities. Heavier
    than the plane variant (terrain generation) — use for the actual parkour training run.
    """

    terrain_curriculum: bool = True
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        class_type=ExtremeParkourTerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=EXTREME_PARKOUR_TERRAINS_CFG,
        max_init_terrain_level=1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
