from isaaclab.utils import configclass

from ..b2_biped_walk.b2_biped_walk_env_cfg import B2BipedWalkEnvCfg


@configclass
class B2ModesEnvCfg(B2BipedWalkEnvCfg):
    # Enabled automatically only when distilling a phase-aware biped teacher.
    gait_enabled = False
    episode_length_s = 30.0
    observation_space = 52  # original 48 + mode one-hot (3) + pose blend (1)
    state_space = 60
    # Tighter velocity tracking for integrated walking; rewards are gated to mode 2.
    # Planar tracking uses (vx_error**2 + vy_error**2) / linear_tracking_variance.
    linear_tracking_variance = 0.025
    yaw_tracking_variance = 0.05
    automatic_mode_cycle = True
    training_profile = "modes"  # modes | stand_hold
    # Enabled for multi-teacher integration; legacy modes behavior stays intact.
    modes_stand_hip_alignment = False
    stand_hold_episode_probability = 0.0
    return_states_path = ""
    # Near-upright shaping for stand_hold, optionally enabled for modes mode 1.
    stand_hold_hip_target = 0.0
    stand_hold_hip_tolerance = 0.1
    stand_hold_hip_scale = -2.0
    stand_hold_hip_upright_range = (0.8, 0.95)
    stand_hold_hip_height_range = (0.65, 0.8)
    play_start_quad = False
    # Start situations: quad -> rise, upright -> walk, upright -> descend.
    reset_mode_probabilities = (0.6, 0.2, 0.2)
    quad_stop_time_s = 1.0
    walk_dwell_time = (6.0, 10.0)
    stand_hold_time = (2.0, 4.0)
    transition_timeout_s = 10.0
    pose_blend_upright_start = 0.2
    pose_blend_upright_end = 0.9
    stand_hold_eval_s = 5.0
    readiness_hold_s = 0.3
    stand_ready_upright = 0.9
    stand_ready_height = 0.75
    quad_ready_upright = 0.9
    quad_ready_height_tolerance = 0.10
    quad_height = 0.58
    quad_pose_scale = -2.0
    quad_linear_motion_scale = -2.0
    quad_angular_motion_scale = -1.0
    quad_support_scale = 2.0
    transition_min_height = 0.25
    transition_max_lateral_gravity = 0.8
