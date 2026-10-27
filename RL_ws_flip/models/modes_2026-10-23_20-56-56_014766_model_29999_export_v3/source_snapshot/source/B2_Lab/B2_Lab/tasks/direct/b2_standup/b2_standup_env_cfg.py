# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# B2 모드 전환 태스크: 4점지지(정지) ↔ 일어서기 ↔ 두발 보행.
#   mode cmd = is_standing (0: 4족 정지, 1: 두발).  일어서기→두발보행은 자세(alpha/beta) 기반 자동 전환.
# 멀티크리틱(친구 RBQ 알고리즘)으로 모드별 보상을 분리 학습한다.
#   critics = [quad_static, recovery, stand_up, biped_loco, safety]

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from B2_Lab.robots.B2_robot import B2_CFG  # isort: skip
from B2_Lab.tasks.direct.b2_lab.mdp_events import randomize_joint_damping  # isort: skip


# Standup 전용 한계. 공통 B2_CFG 와 기존 4족 보행 태스크는 변경하지 않는다.
_STANDUP_JOINT_VELOCITY_LIMITS = {
    ".*_hip_joint": 20.0,
    ".*_thigh_joint": 20.0,
    ".*_calf_joint": 12.0,
}


@configclass
class EventCfg:
    """도메인 랜덤화 (startup 1회)."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*"),
            "static_friction_range": (0.6, 1.25),
            "dynamic_friction_range": (0.5, 1.0),
            "restitution_range": (0.0, 0.2),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-3.0, 3.0),
            "operation": "add",
        },
    )
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )
    randomize_joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.008, 0.04),
            "operation": "abs",
        },
    )
    randomize_joint_damping = EventTerm(
        func=randomize_joint_damping,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "damping_range": (0.0, 1.5),
        },
    )


@configclass
class B2StandupEnvCfg(DirectRLEnvCfg):
    # --- env ---
    episode_length_s = 15.0
    decimation = 4
    action_scale = 0.25
    action_space = 12
    # obs = ang_vel(3)+grav(3)+dof_pos(12)+dof_vel(12)+last_act(12)+mode(3)+cmd(3) = 48
    observation_space = 48
    state_space = 0
    sim_freq = 200

    # --- 모드 샘플링 ---
    is_standing_prob = 0.5   # 에피소드당 두발(1) vs 4족(0) 모드 비율
    fall_reset_prob = 0.0    # 모든 env 는 4점 지지 기본자세에서 시작 (roll/pitch=0)
    reset_on_fall = False    # 넘어져도 리셋 안 함(스스로 복구). timeout 만 리셋

    # --- 자세 타깃 ---
    target_stand_height = 0.85   # 두발 기립 base 목표 높이 [m]
    target_quad_height = 0.55    # 4족 base 높이 [m]
    stand_beta_gain = 1.0        # stand 어트랙터 세기(두발 보행 위해 과하지 않게)

    # 앞다리 두발 자세: 발을 옆구리로 접기 (hip 은 FL/FR 자동 부호반전으로 바깥으로)
    use_front_stand_attractor = True
    front_stand_hip = 0.6
    front_stand_thigh = 0.3
    front_stand_calf = -2.4
    front_stand_pose_scale = 0.0  # 기립 학습을 위해 앞다리 접기 페널티를 일시 비활성화
    # 뒷다리 두발 지지자세(기립 시 지지·보행 기준자세; default 보다 펴서 서게)
    rear_stand_thigh = 0.5
    rear_stand_calf = -1.0

    # --- 두발 보행 명령 범위 (is_standing=1 에서만 샘플; 서있는 프레임 기준 전후/좌우/yaw) ---
    cmd_lin_vel_x = (-0.3, 0.3)   # 전후 [m/s] (두발 보행 — 최소 범위)
    cmd_lin_vel_y = (-0.2, 0.2)   # 좌우 [m/s] (측면은 더 어려워 더 작게)
    cmd_yaw = (-0.3, 0.3)         # 회전 [rad/s]
    zero_cmd_prob = 0.2           # 두발 모드라도 일부는 제자리(명령 0)

    # --- 접촉 body ---
    undesired_contact_bodies = [".*thigh.*"]
    base_contact_bodies = ["base_link", "[FR][LR]_calf"]  # 무릎/하퇴 지지도 base 접촉으로 페널티

    # --- 보상 스케일 ---
    # quad_static (4족 정지)
    quad_orientation_scale = 8.0
    quad_base_height_scale = -8.0
    stand_still_scale = -2.0
    # stand_up (일어서기 유지)
    stand_orientation_scale = 8.0
    stand_pbrs_scale = 100.0
    stand_base_height_scale = -8.0
    # biped_loco (두발 보행)
    lin_vel_scale = 8.0
    yaw_rate_scale = 4.0
    # safety
    joint_torque_scale = -1.0e-6
    joint_accel_scale = -2.5e-7
    action_rate_scale = -0.01
    joint_pos_limit_scale = -1.0
    joint_vel_limit_scale = -1.0
    joint_torque_limit_scale = -1.0
    undesired_contact_scale = -5.0
    base_contact_scale = -5.0
    safety_weight = 0.3

    # safety log-barrier 한계 (B2)
    # 속도 barrier 는 robot.data.joint_vel_limits 의 실제 시뮬레이터 한계를 사용한다.
    torque_limit_hip = 200.0
    torque_limit_thigh = 200.0
    torque_limit_calf = 320.0

    # --- 관측 노이즈 ---
    ang_vel_noise_cfg = UniformNoiseCfg(operation="add", n_min=-0.1, n_max=0.1)
    projected_gravity_noise_cfg = UniformNoiseCfg(operation="add", n_min=-0.05, n_max=0.05)
    joint_pos_noise_cfg = UniformNoiseCfg(operation="add", n_min=-0.01, n_max=0.01)
    joint_vel_noise_cfg = UniformNoiseCfg(operation="add", n_min=-1.5, n_max=1.5)

    # --- simulation ---
    sim: SimulationCfg = SimulationCfg(
        dt=1 / sim_freq,
        render_interval=decimation,
        gravity=(0.0, 0.0, -9.81),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        physx=sim_utils.PhysxCfg(
            gpu_max_rigid_patch_count=2**19,
            gpu_total_aggregate_pairs_capacity=2**23,
            gpu_collision_stack_size=2**27,
            gpu_heap_capacity=2**27,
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

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=3.0, replicate_physics=True
    )
    events: EventCfg = EventCfg()
    robot: ArticulationCfg = B2_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        spawn=B2_CFG.spawn.replace(activate_contact_sensors=True),
        actuators={
            "legs": B2_CFG.actuators["legs"].replace(
                velocity_limit=dict(_STANDUP_JOINT_VELOCITY_LIMITS),
                velocity_limit_sim=dict(_STANDUP_JOINT_VELOCITY_LIMITS),
            ),
        },
    )
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=1 / sim_freq,
        track_air_time=True,
    )
