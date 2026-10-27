"""Use the modes observation reference and PD contract, with a fixed quad action reference."""
from isaaclab.utils import configclass
from ..b2_biped_walk.b2_biped_walk_env_cfg import B2BipedWalkEnvCfg


@configclass
class B2QuadWalkEnvCfg(B2BipedWalkEnvCfg):
    training_profile = "quad_walk"
    observation_space = 48
    state_space = 56
    gait_enabled = False
    episode_length_s = 20.0
    quad_height = 0.58
    quad_hip = 0.0
    quad_thigh = 0.7732
    quad_calf = -1.5
    quad_reset_joint_noise = 0.03
    quad_reset_velocity_noise = 0.05
    quad_fail_height = 0.22
    quad_fail_upright = 0.45
    quad_command_threshold = 0.03
    quad_orientation_scale = 5.0
    quad_height_scale = 3.0
    quad_pose_scale = -0.15
    quad_stop_pose_scale = -2.0
    quad_stop_motion_scale = -2.0
    quad_slip_scale = -2.0
    quad_air_time_scale = 1.0
    quad_air_time_target = 0.18
    quad_air_time_max = 0.5
    quad_clearance = 0.06
    quad_clearance_scale = -0.5
    quad_flight_scale = -2.0
    quad_height_variance = 0.01
    linear_tracking_variance = 0.05
    yaw_tracking_variance = 0.10
    lin_vel_scale = 5.0
    yaw_rate_scale = 2.0
    # Teacher-specific settings are restored from params/env.yaml on resume/play.
    recovery_states_path = ""
    recovery_collect = False
    recovery_timeout_s = 10.0
    recovery_ready_s = 0.5
    recovery_hold_s = 3.0
    recovery_ready_upright = 0.9
    recovery_height_tolerance = 0.10
    recovery_linear_speed = 0.2
    recovery_angular_speed = 0.5
    recovery_orientation_scale = 5.0
    recovery_progress_scale = 2.0
    recovery_support_scale = 2.0
    recovery_success_bonus = 5.0
    recovery_hold_bonus = 5.0
    recovery_curriculum = True
    recovery_curriculum_min_trials = 256
    recovery_curriculum_success = 0.7
    # Learn leg extension from prone as well as rolling; avoid a side-only cold start.
    recovery_curriculum_probabilities = ((0.2, 0.2, 0.6, 0.0), (0.3, 0.3, 0.3, 0.1), (0.25, 0.25, 0.25, 0.25))
    recovery_height_start = 0.12
    recovery_regularization_height = 0.25
    recovery_pose_scale = -0.3


@configclass
class B2FallRecoveryEnvCfg(B2QuadWalkEnvCfg):
    training_profile = "fall_recovery"
    episode_length_s = 15.0
    command_resampling = False
