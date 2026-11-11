import isaaclab.envs.mdp as mdp  # mdp: 강화학습 환경의 행동, 관찰, 보상 함수들
import isaaclab.sim as sim_utils  # sim_utils: 시뮬레이션 관련 유틸리티 (물리, 재질 등)
from isaaclab.assets import ArticulationCfg  # ArticulationCfg: 로봇 관절 시스템 설정
from isaaclab.envs import DirectRLEnvCfg  # DirectRLEnvCfg: 직접 강화학습 환경의 기본 설정 클래스
from isaaclab.managers import EventTermCfg as EventTerm  # EventTerm: 환경 랜덤화 이벤트 설정
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg  # InteractiveSceneCfg: 다중 환경 씬 설정
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns  # ContactSensorCfg: 접촉 센서 설정, RayCasterCfg: 레이 캐스터 센서 설정
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg  # TerrainImporterCfg: 지형 생성 설정
from isaaclab.utils import configclass
from B2_Lab.robots.B2_robot import B2_CFG  # isort: skip
from B2_Lab.terrains import ROUGH_TERRAINS_CFG, CUSTOM_TERRAINS_CFG, CURRICULUM_TERRAINS_CFG  # isort: skip
from B2_Lab.tasks.direct.b2_lab.mdp_events import randomize_joint_damping  # isort: skip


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
        interval_range_s=(10.0, 5.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
        },
    )

    # ── 관절 마찰(Fc) 도메인 랜덤화 ────────────────────────────────────────────
    # 실기 식별값은 고정 Coulomb 마찰 Fc[N·m] (tau_f = Fc·sign(dq)).
    # 그러나 PhysX joint friction 은 "무차원 계수"이고 마찰토크 ≈ 계수·|관절 전달력| 로 하중 비례다.
    # 대표 전달력 F_ref ≈ 200 N (B2 ~60kg, 다리당 stance 하중 ~150N + 여유) 기준으로
    #   계수 = Fc / F_ref  로 근사한다. (하중 무관 고정 N·m 을 계수로 옮긴 근사치이므로
    #   stance 부근에서만 목표 N·m 에 근접. 전체 스케일을 바꾸려면 F_ref 만 재조정하면 된다.)
    # operation="abs" 로 계수를 절대값으로 설정(기존 add 방식/base friction 0.01 을 덮어씀).
    # mode="startup" — 기존 랜덤화와 동일하게 시작 시 1회 관절별 샘플.
    randomize_joint_friction_hip = EventTerm(   # hip_roll: Fc 1.5–5.0 N·m
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint"),
            "friction_distribution_params": (0.008, 0.025),
            "operation": "abs",
        },
    )
    randomize_joint_friction_thigh = EventTerm(  # hip_pitch: Fc 2.0–6.5 N·m
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_thigh_joint"),
            "friction_distribution_params": (0.010, 0.033),
            "operation": "abs",
        },
    )
    randomize_joint_friction_calf = EventTerm(   # knee: Fc 3.5–11.0 N·m
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_calf_joint"),
            "friction_distribution_params": (0.018, 0.055),
            "operation": "abs",
        },
    )

    # ── 관절 점성마찰(Fv) 도메인 랜덤화 ────────────────────────────────────────
    # 실기 식별값 Fv[N·m·s/rad] (tau_f 의 Fv·dq 항)을 sim 관절 damping 으로 직접 주입.
    # PD 컨트롤러 Kd(actuator.damping=5.0)와는 독립 — 순수 plant 점성마찰로 작용(단위 그대로 매핑).
    randomize_joint_damping_hip = EventTerm(    # hip_roll: Fv 0.3–2.0
        func=randomize_joint_damping,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint"),
            "damping_range": (0.3, 2.0),
        },
    )
    randomize_joint_damping_thigh = EventTerm(  # hip_pitch: Fv 0.2–1.5
        func=randomize_joint_damping,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_thigh_joint"),
            "damping_range": (0.2, 1.5),
        },
    )
    randomize_joint_damping_calf = EventTerm(   # knee: Fv 0.0–1.5
        func=randomize_joint_damping,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_calf_joint"),
            "damping_range": (0.0, 1.5),
        },
    )

    # # Motor strength randomization (추가적인 actuator 변화)
    # randomize_motor_strength = EventTerm(
    #     func=mdp.randomize_actuator_gains,
    #     mode="reset",  # 에피소드마다 변경
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
    #         "stiffness_distribution_params": (0.9, 1.1),    # ±10% 변화 (에피소드마다)
    #         "damping_distribution_params": (0.85, 1.15),    # ±15% 변화
    #         "operation": "scale",
    #     },
    # )


@configclass
class B2LabFlatEnvCfg(DirectRLEnvCfg):

    # env
    episode_length_s = 30.0
    decimation = 4
    action_scale = 0.25
    hip_roll_action_scale_factor = 0.5
    gait_frequency_hz = 1.4
    gait_stance_fraction = 0.6
    # 실제 관절속도 constraint의 역할별 안전 한계 [rad/s].
    # actuator nominal limit(hip/thigh/calf=23/23/14)은 변경하지 않는다.
    hip_joint_vel_limit = 10.0
    thigh_joint_vel_limit = 17.0
    calf_joint_vel_limit = 10.0
    # 정책이 요청한 목표각 변화율은 90%부터 cost, 실제 적용값은 100%에서 hard clamp.
    target_slew_rate_limit = 50.0       # [rad/s]
    target_slew_cost_ratio = 0.9
    action_space = 12          # B2 : 12-DOF
    observation_space = 50     # = num_proprio (B2); proprio(49) + walk_mode(1)
    state_space = 0

    # ── MTD walk-mode command (0=flat/pretty, 1=rough) ──────────────────────────
    # proprio obs 맨 뒤에 1칸으로 들어간다. 사람이 주는 command 가정(1차 검증용).
    # 추후 env 값/estimator 로 대체 예정.
    #   walk_mode       : 고정 모드값(teacher 학습·단일모드 재생용). 0=평지, 1=험지.
    #   randomize_mode  : True 면 reset 마다 env 별로 0/1 무작위(증류·통합 학습용).
    walk_mode: int = 1
    randomize_mode: bool = False
    # action_noise_model = True

    # observation noise: 성분별 물리 단위 std (Gaussian, _init_buffers에서 obs scale을
    # 곱해 scaled space 벡터로 변환). cmd/actions/clock은 내부 생성값이라 노이즈 없음.
    # NoiseModelCfg 대신 직접 적용 — history에 push되기 전에 노이즈를 입혀
    # CENet이 noisy history를 보고 학습하도록 함 (_get_observations 참조).
    add_observation_noise = True

    class noise_std:
        ang_vel = 0.2     # rad/s  (IMU gyro)
        gravity = 0.05    # 단위벡터 성분 (자세 추정 오차)
        joint_pos = 0.01  # rad    (관절 엔코더)
        joint_vel = 1.5   # rad/s  (엔코더 미분)

    # B2 proprio = ang_vel(3)+proj_grav(3)+cmd(3)+joint_pos(12)+joint_vel(12)+actions(12)+clock(4)+walk_mode(1) = 50
    num_proprio = 50
    num_history_len = 20  # 50Hz에서 약 0.4초: 보행 주기(1/1.4초)의 절반 이상
    # B2 privileged = foot_contact(4)+dyn_fric(4)+act_stiff(12)+act_damp(12)+com_height(1) = 33
    num_privileged_obs = 33
    num_scandots = 100
    num_vel_latent = 3
    num_cenet_latent = 16
    num_priv_encoder_latent = 32
    num_height_encoder_latent = 96
    num_critic_obs = num_proprio + num_vel_latent + num_privileged_obs + num_scandots
    # num_actor_obs = num_proprio + num_vel_latent + num_cenet_latent
    num_actor_obs = num_proprio + num_vel_latent + num_priv_encoder_latent
    # target_height : B2 standing CoM height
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

    # terrain = TerrainImporterCfg(
    #     prim_path="/World/ground",
    #     terrain_type="generator",
    #     terrain_generator=CURRICULUM_TERRAINS_CFG,
    #     # use_terrain_origins=True,
    #     max_init_terrain_level=3,   # ✅ 처음엔 row 0~1까지만 스폰 (쉬운 구간)
    #     # env_spacing은 use_terrain_origins=True면 보통 불필요
    #     physics_material=sim_utils.RigidBodyMaterialCfg(
    #         friction_combine_mode="multiply",
    #         restitution_combine_mode="multiply",
    #         static_friction=1.0,
    #         dynamic_friction=1.0,
    #     ),
    #     debug_vis=True,
    # )

    # terrain curriculum on/off. plane 지형이면 반드시 False, generator+curriculum 지형이면 True.
    terrain_curriculum = False
    # 지령 추종 품질 기반 curriculum 문턱 (에피소드 평균 tracking_lin_vel 보상 ∈ [0,1]).
    # up>down 히스테리시스로 레벨 진동 방지. tracking_sigma=0.15 기준 서버림(track_q≈0.2)은
    # 확실히 강등, 잘 따라감(track_q≈0.9)은 승급되도록 잡음.
    terrain_curriculum_up_threshold = 0.6    # 이보다 잘 따라가면 승급 (계단 추종이 구조적으로 낮아 0.8→0.6 완화)
    terrain_curriculum_down_threshold = 0.2  # 이보다 못 따라가면 강등 (up=0.6과 밴드 0.2 유지해 레벨 churn 방지)
    terrain_curriculum_randomize_at_max_level = True  # 최고 레벨 성공 시 무작위 재배치; False면 최고 레벨 유지

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)
    # events
    events: EventCfg = EventCfg()
    # robot
    robot: ArticulationCfg = B2_CFG.replace(
        spawn=B2_CFG.spawn.replace(activate_contact_sensors=True)
    )
    # B2 USD 는 평평한 계층 → 모든 body 가 /Robot/ 직속. 발도 base_link 밑이 아님.
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.005,
        track_air_time=True
    )

    # height scanner for terrain perception
    height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=0.2, size=[2.0, 2.0]),
        mesh_prim_paths=["/World/ground"],
    )

    # foot scanner : 발 순서 [FL, FR, RL, RR] (find_bodies(".*foot.*") 순서와 일치)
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
    terrain_curriculum: bool = True
    foot_radius: float = 0.035

    class rewards:
        class scales:
            # # # 평지보행
            # tracking_lin_vel = 10.0
            # tracking_ang_vel = 5.0
            # alive = 5.0
            # base_height = -10.0
            # lin_vel_z = -10.0  # lin_vel_z = -6.0
            # ang_vel_xy = -20.0  # ang_vel_xy = -10.0
            # flat_orientation = -100.0   # (구) pitch+roll 둘 다 지면법선 기준. 아래로 분리:
            # # pitch_orientation = -10.0  # pitch만 지면과 평행(경사면 앞뒤 숙임 허용)
            # # roll_orientation = -10.0   # roll만 절대(중력) 수평 유지
            # torques = -1.0e-5
            # dof_acc = -2.5e-7
            # dof_vel = -1.0e-7
            # action_rate = -0.01
            # joint_deviation_from_default = -0.7
            # action_smoothness_1 = -0.01
            # action_smoothness_2 = -0.1
            # contact_vel = -10.0
            # # swing_horizontal = -5.0
            # stand_still = -10.0
            # # penalty_swing_foot_xy_vel = -5

            # 험지보행
            tracking_lin_vel = 20.0
            tracking_ang_vel = 5.0
            # alive = 5.0
            foot_residual_base_height = -20.0  # 평지 높이 유지, 지지발 높이 차에 따라 exp 완화
            lin_vel_z = -10.0
            foot_residual_ang_vel_xy = -10.0  # orientation과 같은 지지발 높이 감쇠 적용
            foot_residual_orientation = -50.0  # 지지발 높이 차에 따라 roll/pitch 완화
            com_shift = -1.0  # 앞뒤 지지발 높이 차에 따라 작은 CoM 이동 유도
            torques = -1.0e-5
            dof_acc = -2.5e-7
            dof_vel = -1.0e-7
            action_rate = -0.01
            # joint_deviation_from_default = -0.5
            action_smoothness_1 = -0.01
            action_smoothness_2 = -0.1
            contact_vel_rough = -10.0  # 제자리 회전만 XY 억제, 하강 Z는 항상; 지지발 높이 차로 exp 완화
            step_up_clearance = 1.0  # 걸림 후 다음 스윙의 상승량 증가에 대한 보너스
            stand_still = -10.0

        # ── 평지 teacher 전용 리워드셋 (walk_mode=0 일 때 env 가 선택) ────────────────
        # 절대 수평 유지(flat_orientation) + 고정 base_height → 사뿐사뿐 이쁜 보행.
        class scales_flat:
            tracking_lin_vel = 10.0
            tracking_ang_vel = 5.0
            alive = 5.0
            base_height = -10.0
            lin_vel_z = -10.0
            ang_vel_xy = -20.0
            flat_orientation = -100.0   # pitch+roll 둘 다 절대(중력) 수평 강제
            torques = -1.0e-5
            dof_acc = -2.5e-7
            dof_vel = -1.0e-7
            action_rate = -0.01
            joint_deviation_from_default = -0.7
            action_smoothness_1 = -0.01
            action_smoothness_2 = -0.1
            contact_vel = -10.0
            stand_still = -10.0

        # 이전 값: tracking_sigma = 0.25
        tracking_sigma = 0.25  # B2 reference std=sqrt(0.25)와 동일한 exp 분모
        tracking_yaw_sigma = 0.25  # B2 reference std=sqrt(0.25)와 동일한 exp 분모
        foot_residual_orientation_deadband = 0.02  # 지지발 높이 차 허용폭 [m]
        foot_residual_orientation_roll_sigma = 0.07  # roll exp 감쇠 높이 폭 [m]
        foot_residual_orientation_pitch_sigma = 0.0515  # 높이 차 12cm에서 pitch 계수 약 -3.6
        foot_residual_orientation_min_roll_weight = 0.20  # roll 패널티 하한 (-50 × 0.2 = -10)
        foot_residual_orientation_min_pitch_weight = 0.05  # pitch 패널티 하한
        foot_residual_orientation_recovery_tau = 0.10  # 지지발 부족 시 높이 차 복귀 시정수 [s]
        foot_residual_base_height_sigma = 0.07  # 공통 2cm 허용폭 이후 높이 패널티 exp 감쇠 폭 [m]
        contact_vel_rough_sigma = 0.07  # 공통 2cm 허용폭 이후 XYZ 접촉속도 exp 감쇠 폭 [m]
        com_shift_max_distance = 0.03  # 지지발 중심 대비 진행 방향 목표 [m]
        com_shift_deadband = 0.01  # 목표 오차 허용폭 [m]
        com_shift_sigma = 0.05  # 비용 1-exp(-(오차/sigma)^2)의 폭 [m]
        com_shift_height_min = 0.02  # 앞뒤 지지발 높이 차; 이하면 비활성 [m]
        com_shift_height_full = 0.15  # 이 높이 차부터 최대 목표 이동 [m]
        com_shift_min_support_span = 0.10  # 명령 방향 앞뒤 지지발 평균 간 최소 거리 [m]
        com_shift_filter_tau = 0.1  # 지지발 중심 저역통과 필터 시정수 [s]
        com_shift_contact_force_z = 1.0  # 최신 world +z 힘 기준 지지발 [N]
        # contact_vel 전체 scale에 성분별 weight를 곱한다. 초기 유효 가중치는 각각 -10.
        contact_vel_vertical_sigma = 0.01  # 하강 속도 억제 높이 폭 [m]
        contact_vel_vertical_weight = 1.0
        contact_vel_horizontal_sigma = 0.04  # 수평 속도 억제 높이 폭 [m]
        contact_vel_horizontal_sigma_stumble = 0.10
        contact_vel_horizontal_weight = 1.0
        contact_vel_horizontal_hold_s = 1.0  # 한 발이 걸리면 모든 발의 수평 sigma 확대 유지 [s]
        step_up_block_force = 20.0  # 명령 반대 방향 수평 접촉력 하한 [N]
        step_up_block_speed = 0.05  # 걸림 판정: 명령 방향 발 속도 상한 [m/s]
        step_up_block_time = 0.03  # 걸림 조건의 최소 연속 지속 시간 [s]
        step_up_height_margin = 0.04  # 이전 실패 스윙 최고 상승량보다 더 들 높이 [m]
        step_up_max_height = 0.25  # 추가 스윙 상승량 목표 상한 [m]
        step_up_timeout = 1.5  # 다음 스윙 대기 및 목표 유효 시간 [s]
        # 수평 접촉력 > stumble_ratio·|수직 접촉력| 인 접촉 발을 '걸림'으로 판정.
        # ratio↑일수록 더 확실한 충돌만 벌(오탐↓). 경사 tan≈0.7 대비 여유 두려면 2.0 이상 권장.
        stumble_ratio = 2.0
        sigma_rew_neg = 0.02
        reward_container_name = "B2quadReward"
        kappa_gait_probs = 0.07

    class costs:
        cost_container_name = "B2quadCost"
        # c5 전용 착지 기준: 접촉력 이력 중 월드 +z 힘이 이 값을 넘으면 지지 접촉.
        gait_contact_force_z_threshold = 1.0  # [N], 기존 접촉 임계값 유지
        gait_foot_residual_sigma = 0.07  # 지지발 높이 차에 따른 gait cost exp 감쇠 폭 [m]

        class scales:
            c1com_height = 1.0        # 0
            c2dof_pos = 1.0           # 1
            c3dof_vel = 1.0           # 2
            c4target_slew = 1.0       # 3
            # c4foot_clearance = 1.0
            c5gait_pattern_foot_residual = 1.0  # 4: 지지발 높이 차에 따라 exp로 완화
            c6undesired_contact = 1.0  # 5

    class commands:
        num_commands = 3  # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 10.  # time before command are changed[s]
        # resampling_time = 20.  # time before command are changed[s]
        heading_command = False  # heading 명령어 사용 여부 (False면 ang_vel_yaw 명령어 사용)
        zero_command_probability = 0.05
        in_place_turn_probability = 0.20  # yaw 지령 모드: 전체 샘플 중 XY=0인 회전 비율 (정지와 별도)
        zero_command_threshold = 0.05

        class ranges:
            lin_vel_x = [-1.0, 1.0]  # min max [m/s]
            lin_vel_y = [-0.5, 0.5]   # min max [m/s]
            ang_vel_yaw = [-0.5, 0.5]    # min max [rad/s]

            heading = [-3.14, 3.14]    # min max [rad/s] # heading 모드용으로 넓게 설정
