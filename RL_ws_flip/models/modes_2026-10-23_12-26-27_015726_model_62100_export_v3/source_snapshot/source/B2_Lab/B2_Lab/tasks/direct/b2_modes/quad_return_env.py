"""Learn only upright-to-quadruped return and stationary four-foot support."""
import math
import torch
from isaaclab.utils import configclass
from .b2_modes_env import B2ModesEnv
from .b2_modes_env_cfg import B2ModesEnvCfg
from .standing_states import load_standing_states, seed_delayed_targets, FIELDS


@configclass
class B2QuadReturnEnvCfg(B2ModesEnvCfg):
    training_profile = 'quad_return'
    episode_length_s = 15.0
    automatic_mode_cycle = False
    command_resampling = False
    play_start_quad = False
    standing_states_path: str = ''
    return_hold_s = 5.0


class B2QuadReturnEnv(B2ModesEnv):
    def __init__(self, cfg, **kwargs):
        bank = load_standing_states(cfg.standing_states_path)
        super().__init__(cfg, **kwargs)
        self._processed_actions = self._robot.data.default_joint_pos.clone()
        load_standing_states(cfg.standing_states_path, self._robot.joint_names, self.step_dt)
        self._standing_states = {k:bank[k].to(self.device) for k in FIELDS}
        self._bank_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._return_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._return_hold_pending = torch.zeros_like(self._return_active)
        self._return_hold_steps = torch.zeros_like(self.mode)
        self._return_hold_required = math.ceil(cfg.return_hold_s/self.step_dt)
        self._return_stats = {key:torch.zeros((),device=self.device) for key in (
            'attempts','completed','completed_successes','successes','return_time_sum',
            'hold_evaluated','hold_passed','hold_censored','failures','censored',
            'body_contact_steps','calf_contact_steps','sample_steps')}
        self._return_body_ids, _ = self._contact_sensor.find_bodies('base_link')

    def set_mode(self, mode, env_ids=None):
        if mode != self.QUAD:
            raise ValueError('quad_return only supports mode 3')
        super().set_mode(mode, env_ids)

    def _refresh_commands(self):
        super()._refresh_commands()
        self.commands.zero_()

    def _sample_reset_modes(self, count):
        return torch.full((count,), self.QUAD, dtype=torch.long, device=self.device)

    def _advance_modes(self, active):
        self._mode_elapsed[active] += self.step_dt
        self._update_pose_blend()
        self._refresh_commands()

    def _get_dones(self):
        quad_ready = self._readiness()[1]
        self._quad_ready_steps[:] = torch.where(quad_ready, self._quad_ready_steps+1, 0)
        achieved = (self._quad_ready_steps >= self._ready_steps_required) & ~self._quad_achieved
        self._quad_achieved[achieved] = True
        self._return_stats['successes'] += achieved.sum()
        self._return_stats['return_time_sum'] += (self._mode_elapsed[achieved]+self.step_dt).sum()
        self._return_hold_pending[achieved] = True
        self._return_hold_steps[achieved] = 0
        checking = self._return_hold_pending & ~achieved
        self._return_hold_steps[checking & quad_ready] += 1
        passed = checking & (self._return_hold_steps >= self._return_hold_required)
        failed = checking & ~quad_ready
        self._return_stats['hold_evaluated'] += (passed | failed).sum()
        self._return_stats['hold_passed'] += passed.sum()
        self._return_hold_pending[passed | failed] = False
        return super()._get_dones()

    def _get_rewards(self):
        rewards = super()._get_rewards()
        contact = self._contacts()
        self._return_stats['body_contact_steps'] += contact[:, self._return_body_ids].any(-1).sum()
        self._return_stats['calf_contact_steps'] += contact[:, self._calf_contact_ids].any(-1).sum()
        self._return_stats['sample_steps'] += self.num_envs
        return rewards

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        was_active = self._return_active[env_ids] & (self._episode_steps[env_ids] > 0)
        failed = self.reset_terminated[env_ids] & was_active
        completed = (self.reset_terminated[env_ids] | self.reset_time_outs[env_ids]) & was_active
        self._return_stats['completed'] += completed.sum()
        self._return_stats['completed_successes'] += (completed & self._quad_achieved[env_ids]).sum()
        self._return_stats['failures'] += failed.sum()
        self._return_stats['censored'] += (was_active & ~completed).sum()
        pending = self._return_hold_pending[env_ids]
        self._return_stats['hold_evaluated'] += (pending & failed).sum()
        self._return_stats['hold_censored'] += (pending & ~failed).sum()
        super()._reset_idx(env_ids)
        ids = torch.randint(len(self._standing_states['root_state']), (len(env_ids),), device=self.device)
        self._bank_indices[env_ids] = ids
        state = {k:v[ids] for k,v in self._standing_states.items()}
        root = state['root_state'].clone()
        root[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(root[:, :7],env_ids)
        self._robot.write_root_velocity_to_sim(root[:, 7:],env_ids)
        self._robot.write_joint_state_to_sim(state['joint_pos'],state['joint_vel'],env_ids=env_ids)
        self._robot.set_joint_position_target(state['joint_target'],env_ids=env_ids)
        self._processed_actions[env_ids] = state['joint_target']
        self._actions[env_ids] = state['actions']
        self.last_actions[env_ids] = state['actions']
        for actuator in self._robot.actuators.values():
            seed_delayed_targets(actuator,env_ids,state['joint_target'][:,actuator.joint_indices])
        self._return_hold_pending[env_ids] = False
        self._return_hold_steps[env_ids] = 0
        self._return_active[env_ids] = True
        self._return_stats['attempts'] += len(env_ids)
        self._update_pose_blend()
        self._compute_mode()

    def return_metrics(self):
        s = self._return_stats
        result = {k:v.clone() for k,v in s.items()}
        result.update(success_rate=s['completed_successes']/s['completed'].clamp_min(1),
                      mean_return_time=s['return_time_sum']/s['successes'].clamp_min(1),
                      hold_5s_rate=s['hold_passed']/s['hold_evaluated'].clamp_min(1),
                      body_contact_rate=s['body_contact_steps']/s['sample_steps'].clamp_min(1),
                      calf_contact_rate=s['calf_contact_steps']/s['sample_steps'].clamp_min(1))
        return result

    def step(self, action):
        result = super().step(action)
        result[-1].setdefault('log',{}).update({f'Return/{k}':v for k,v in self.return_metrics().items()})
        return result
