"""Biped-only configuration; the existing standup task is unchanged."""

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from ..b2_standup.b2_standup_env_cfg import B2StandupEnvCfg


@configclass
class B2BipedWalkEnvCfg(B2StandupEnvCfg):
    observation_space = 50  # original 48 + sin/cos gait phase
    state_space = 58
    gait_enabled = True
    # Cassie timing, with a B2 minimum-clearance envelope (6 cm at mid-swing).
    gait_period = 0.84
    gait_height = 0.06
    gait_height_mode = "minimum"  # no overshoot penalty on the scheduled swing foot
    gait_bias_ratio = 0.2
    gait_smoothing = 0.1
    gait_command_threshold = 0.01  # includes the first keyboard increment (0.05)
    gait_height_sigma = 0.05
    gait_height_baseline = 0.4
    # B2 reward rates; all multiplied by policy dt. These are tuning parameters.
    gait_height_scale = 4.0
    gait_contact_scale = 2.0
    gait_swing_force_scale = -2.0
    gait_stance_velocity_scale = -2.0
    gait_flight_scale = -5.0
    gait_slip_scale = -4.0
    is_standing_prob = 1.0
    fall_reset_prob = 0.0
    # CLI fresh training supplies a bank collected from the frozen stand_hold actor.
    # Empty retains nominal resets for old checkpoints and low-level diagnostics.
    standing_states_path: str = ""
    # Contact alone is not terminal. See the sustained posture failure below.
    reset_on_fall = False
    rear_stand_thigh = 2.39237
    rear_stand_calf = -1.59216
    stand_pbrs_scale = 0.0
    front_stand_pose_scale = 0.0

    height_tracking_variance = 0.05
    linear_tracking_variance = 0.05
    yaw_tracking_variance = 0.25
    command_resampling = True
    command_resampling_time = (3.0, 5.0)
    fail_upright_threshold = 0.6
    fail_height = 0.55
    fail_duration_s = 0.2
    failure_scale = -5.0  # once per failure, not multiplied by dt
    front_contact_scale = -5.0
    rear_slip_scale = -1.0
    contact_force_threshold = 1.0
    rear_foot_lift_scale = 2.0
    rear_foot_lift_height = 0.06  # sole clearance above the flat ground [m]
    rear_foot_radius = 0.032  # sphere collision radius; link origin is its center
    rear_foot_lift_max_air_time = 0.5  # no sustained one-legged reward [s]
    rear_foot_lift_command_threshold = 0.05  # planar speed or absolute yaw command

    robot: ArticulationCfg = B2StandupEnvCfg().robot.replace(
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.85),
            rot=(0.7071067811865476, 0.0, -0.7071067811865476, 0.0),
            joint_pos={
                "FL_hip_joint": 0.6, "FR_hip_joint": -0.6,
                "R[LR]_hip_joint": 0.0,
                "F[LR]_thigh_joint": 0.3, "F[LR]_calf_joint": -2.4,
                "R[LR]_thigh_joint": 2.39237, "R[LR]_calf_joint": -1.59216,
            },
            joint_vel={".*": 0.0},
        ),
    )
