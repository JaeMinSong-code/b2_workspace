"""Configuration of the B2 elevation-map locomotion environment."""

from math import pi

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from .robots.b2 import B2_CFG
from .terrains import TERRAINS_CFG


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
class B2ElevationEnvCfg(DirectRLEnvCfg):
    episode_length_s = 20.0
    decimation = 4
    action_scale = 0.25
    hip_roll_action_scale_factor = 0.5
    action_space = 12          # B2 : 12-DOF
    state_space = 0
    # All collision-bearing torso attachments in b2_flatten.usd. Camera frame
    # links (f/r_dc/oc_link) and imu_link have no geometry or collision shapes.
    termination_contact_bodies = ["base_link", "head_Link", "lidar_link", "tail_link"]
    initial_yaw_range = (-pi, pi)  # sampled for every environment on every reset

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
        # Mesh terrain + 4096 envs produces more contact patches than the PhysX
        # default (163840); raise the GPU buffers to avoid "Patch buffer overflow".
        physx=sim_utils.PhysxCfg(
            gpu_max_rigid_patch_count=2**22,          # 4.19M (default 163840)
            gpu_found_lost_pairs_capacity=2**22,       # default 2**21
            gpu_total_aggregate_pairs_capacity=2**22,  # default 2**21
        ),
    )

    # Flat / pyramid stairs / inverted pyramid stairs, with a difficulty curriculum.
    # scripts/common.py swaps this for a plane when --no-terrain is given.
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TERRAINS_CFG,
        max_init_terrain_level=0,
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
    terrain_curriculum: bool = True  # promote/demote terrain level by distance walked

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    events: EventCfg = EventCfg()

    robot: ArticulationCfg = B2_CFG.replace(
        spawn=B2_CFG.spawn.replace(activate_contact_sensors=True)
    )

    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=decimation,  # retain every physics substep between policy steps
        update_period=0.005,
        track_air_time=True
    )

    # Policy height scan = what an elevation map must reproduce on the robot:
    # 17x11 points, 0.1 m pitch, 1.6 x 1.0 m, centred on base_link, yaw-aligned.
    # With scan.enabled the policy scan comes from scan_model.py instead and this
    # ray caster provides the clean critic scan (same grid).
    height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        mesh_prim_paths=["/World/ground"],
    )

    # Observation layout (762); must match agent_cfg.py and scripts/deploy_bundle.py.
    num_proprio: int = 49
    num_height_scan: int = 187      # height_scanner: 17x11 grid
    num_priv_explicit: int = 3      # base linear velocity
    num_privileged_obs: int = 33    # foot contact 4, foot friction 4, kp 12, kd 12, base height 1
    num_history_len: int = 10
    num_observations: int = 49 + 187 + 3 + 33 + 10 * 49
    observation_space = num_observations

    class commands:
        """Body-frame velocity command [vx, vy, wz]."""
        lin_vel_x = (-1.0, 1.0)   # m/s
        lin_vel_y = (-0.5, 0.5)   # m/s
        ang_vel_z = (-0.5, 0.5)   # rad/s
        resampling_time = 10.0    # s
        zero_command_probability = 0.05

    class gait:
        """Reference gait (Walk These Ways scheme, as in RL_ws_50hz): one clock per foot + desired contact pattern."""
        frequency_hz = 1.4
        stance_fraction = 0.6
        phase_offset = (0.0, 0.5, 0.5, 0.0)   # FL, FR, RL, RR (trot)
        kappa = 0.07                          # phase width of the stance <-> swing transition
        zero_command_threshold = 0.05         # all of |vx|, |vy|, |wz| below this: stand on four feet
        force_sigma = 100.0                   # N^2, tracking_contacts_shaped_force (WTW value)
        vel_sigma = 10.0                      # (m/s)^2, tracking_contacts_shaped_vel (WTW value)
        swing_height = 0.10                   # m, required clearance at mid swing
        foot_radius = 0.035                   # m, foot body centre to sole

    class rewards:
        """Scales follow Walk These Ways (scripts/train.py) where it has the same term."""

        class scales:
            # 속도 명령 추종 (WTW 1.0 / 0.5). 곱셈 합산에서는 두 값을 같이 키워도 달라지는 게
            # 없고 둘의 비율만 의미가 있다: 선속도를 안 따라가면 남는 보상이 1/3 -> 1/7.
            tracking_lin_vel = 3.0
            tracking_ang_vel = 0.5
            # 몸통 안정화 (WTW -0.02 / -0.001)
            lin_vel_z = -0.02
            ang_vel_xy = -0.001
            # 몸통 높이: 스캔 평균 지면 기준, 오차 제곱 [m^2]. 7 cm 오차에서 보상 x0.6, 3 cm 에서 x0.9
            base_height = -100.0
            # 자세: 평지 타일에서만 적용 (WTW orientation_control -5.0)
            orientation = -5.0
            # 에너지·액션 (WTW: dof_vel -1e-4, dof_acc -2.5e-7, action_rate -0.01, smoothness -0.1)
            torques = -2.5e-6          # WTW -1e-5 는 Go1 토크 기준; B2 값 유지
            dof_vel = -1.0e-4
            dof_acc = -2.5e-7
            action_rate = -0.01
            action_smoothness_1 = -0.1
            action_smoothness_2 = -0.1
            # 접촉 (WTW: collision -5.0, feet_slip -0.04)
            collision = -5.0
            feet_slip = -0.04
            # 보행 패턴 (WTW: contacts 4.0 / 4.0, feet_clearance_cmd_linear -30.0)
            tracking_contacts_shaped_force = -4.0   # swing이어야 할 때 발에 걸린 힘, 0..1
            tracking_contacts_shaped_vel = -4.0     # stance여야 할 때 발 속도, 0..1
            foot_clearance = -30.0                  # swing 중 발 높이 부족분의 제곱합 [m^2]
            # WTW에 없는 항: 계단용
            hip_pos = -0.5
            dof_error = -0.04
            # 관절 한계 장벽 (constraint RL 대용): 정상 범위 0, 한계에 가까울수록 급증, 관절당 최대 1.
            # 계수 -10, 제어 주기 0.02 s에서 한 관절이 한계에 닿으면 최종 보상에서 0.2를 뺀다.
            dof_vel_limits = -10.0
            dof_pos_limits = -10.0
            low_foot_xy_speed = -1.0    # 지면 가까이에서 올라가는 중인 발의 수평 속도 [m/s] (이륙 때만)
            low_foot_down_speed = -1.0  # 지면 가까이에서 발이 내려오는 속도의 제곱 [m^2/s^2] (착지 충격)
            # feet_edge 는 뺌 (0 = 미사용): 단 폭 30 cm 의 1/3 이 페널티 구역이라 계단 위에 있는 것
            # 자체가 손해가 되어 오르막 계단을 못 배운 원인으로 추정.
            feet_edge = 0.0
            tread_landing = 0.005  # maximum bonus per foot landing, before reward mixing

        # Apply WTW exponential mixing to locomotion terms, then add the signed joint-limit
        # terms. All terms include dt. None selects a plain sum of all terms.
        sigma_rew_neg = 0.02

        base_height_target = 0.55   # m, height at the default joint pose (same as RL_ws_50hz target_height)

        feet_edge_width = 0.05   # m either side of an edge
        # Smallest height jump that counts as an edge. Must exceed the largest jump of the
        # terrain roughness (2 x terrains.ROUGHNESS[1]) or every rough tile becomes an edge.
        feet_edge_height = 0.05
        landing_min_step_height_m = 0.05  # minimum vertical rise/drop that defines a rim
        landing_edge_zero_m = 0.005
        landing_edge_full_m = 0.035
        low_foot_xy_sigma = 0.04  # m; 수평 속도 비용이 1/e로 줄어드는 발바닥 여유 높이
        # 하강 속도 비용이 1/e로 줄어드는 높이. RL_ws_50hz 는 0.01 인데, 1 m/s 로 내려오는 발은
        # 50 Hz 에서 한 스텝에 2 cm 를 지나므로 1 cm 폭이면 자주 건너뛴다.
        low_foot_down_sigma = 0.02

        # 속도 장벽 시작점 [rad/s]. 끝점은 액추에이터 한계(= 시뮬 상한): hip 23 / thigh 23 / calf 14.
        joint_vel_barrier_start = {".*_hip_joint": 20.0, ".*_thigh_joint": 20.0, ".*_calf_joint": 12.0}
        joint_pos_barrier_margin = 0.15   # rad; 각도 한계 이만큼 앞에서 장벽 시작
        # 패널티 = (시작~한계 사이 진행률 0..1) ^ power. 3 이면 중간에서 0.125, 한계에서 1.
        # 키우면 벽이 한계 쪽으로 붙고, 계수(scales)를 키우면 벽이 시작점 쪽으로 당겨진다.
        joint_barrier_power = 3.0

        tracking_sigma = 0.25  # exp(-error^2 / sigma) for both tracking terms

    class noise:
        """Sim2real proprioception noise (on by default; --no-noise turns it off).

        Uniform noise is added to raw (unscaled) quantities before the
        observation scales, and to proprio before it enters the history buffer.
        Start values; tune lin_vel from the KF-vs-ground-truth error. The height
        scan has its own model, see `scan` below.
        """
        enabled = True
        ang_vel = 0.2             # rad/s
        gravity = 0.05            # projected gravity components
        joint_pos = 0.01          # rad
        joint_vel = 1.5           # rad/s
        lin_vel = 0.15            # m/s, per step (KF estimate error)
        lin_vel_bias = 0.05       # m/s, per-episode constant bias per axis

    class scan:
        """Elevation-map artefacts on the policy height scan (on by default; --no-scan-noise turns them off).

        Items P1-P6 and the origin of every range are in docs/height_scan_model.md.
        Pairs are (low, high), resampled per episode. The critic keeps the clean scan.
        """
        enabled = True
        delta_scan = (0.03, 0.13)       # s; terrain is recorded v * delta_scan ahead (P1)
        vel_lp_tau = 1.0                # s; low-pass of the velocity that P1 uses
        latency_steps = (0, 2)          # policy steps between sampling pose and use (P2)
        hold_steps = 1                  # 5 = pose refreshed at 10 Hz, as the current crop publisher does
        repeat_prob = 0.2               # per step: the previous scan is delivered again
        cell_phase = 0.025              # m, +-; offset between map cells and terrain (P3)
        beam_tan = (1.0, 2.5)           # steepest usable beam; tan 55 deg = 1.43 (P4)
        hole_fraction = (0.0, 0.08)     # unobserved cells besides occlusion (P6)
        cell_noise_std = (0.005, 0.02)  # m, fixed to the terrain (P6)
        z_offset = (-0.05, 0.05)        # m, whole scan (P5)
        z_wander_std = 0.01             # m, slow change of the offset
        z_wander_tau = 5.0              # s
        tilt = 0.05                     # m/m, +- per axis (P5)
        yaw_jitter = 0.05               # rad, +-
