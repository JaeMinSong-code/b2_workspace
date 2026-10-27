"""Multi-expert imitation followed by student-only, teacher-regularized PPO."""
import json
from pathlib import Path
import time

import torch
from torch.utils.tensorboard import SummaryWriter
from rsl_rl.runners import OnPolicyRunner

from .teachers import BalancedReplay, TeacherAnchor, TeacherSet, balanced_mse


@torch.no_grad()
def diagnose_modes(wrapped, policy, steps):
    """Diagnostic only: no resets/state overrides at mode handoffs, no gradients."""
    env = wrapped.unwrapped
    wrapped.seed(42)
    obs, _ = wrapped.reset()
    stats_before = {k: v.clone() for k, v in env._stand_stats.items()}
    initial_stand_attempts = int((env.mode == env.STAND_UP).sum().item())
    samples = torch.zeros(3, device=env.device)
    failures = torch.zeros_like(samples)
    readiness = torch.zeros_like(samples)
    velocity_error = torch.zeros(3, device=env.device)
    contacts = torch.zeros_like(samples)
    transitions = torch.zeros(3, 3, device=env.device)
    for _ in range(steps):
        mode = obs[:, 48:51].argmax(-1)
        stand, quad = env._readiness()
        contact = env._contacts()
        touching = contact[:, env._base_contact_ids].any(-1)
        velocity_error += ((env._ground_velocity() - env.commands).abs() * (mode == 1)[:, None]).sum(0)
        ready = torch.where(mode == 2, quad, stand)
        for index in range(3):
            mask = mode == index
            samples[index] += mask.sum()
            readiness[index] += (ready & mask).sum()
            contacts[index] += (touching & mask).sum()
        result, _, dones, _ = wrapped.step(policy(obs))
        next_obs = result['observations']['policy']
        next_mode = next_obs[:, 48:51].argmax(-1)
        for index in range(3):
            failures[index] += (env.reset_terminated & (mode == index)).sum()
            for dest in range(3):
                if index != dest:
                    transitions[index, dest] += ((mode == index) & (next_mode == dest) & ~dones.bool()).sum()
        obs = next_obs
    stand_stats = {key: int((value - stats_before[key]).item()) for key, value in env._stand_stats.items()}
    stand_stats['attempts'] += initial_stand_attempts
    return dict(steps=steps, num_envs=env.num_envs,
                samples=samples.cpu().tolist(), failures=failures.cpu().tolist(),
                readiness_fraction=(readiness / samples.clamp_min(1)).cpu().tolist(),
                body_or_calf_contact_fraction=(contacts / samples.clamp_min(1)).cpu().tolist(),
                walking_velocity_absolute_error=(velocity_error / samples[1].clamp_min(1)).cpu().tolist(),
                transitions_excluding_resets=transitions.cpu().tolist(), stand=stand_stats)


class MultiTeacherRunner(OnPolicyRunner):
    """Normal inference checkpoints, with extra state only needed by training."""
    def __init__(self, env, train_cfg, log_dir, device, manifest, settings):
        super().__init__(env, train_cfg, log_dir, device)
        if self.is_distributed:
            raise ValueError('Multi-teacher training currently supports one process/GPU only')
        self.manifest = manifest
        self.settings = settings
        self.teachers = TeacherSet(log_dir, manifest, device)
        self.anchor = TeacherAnchor(self.teachers, settings['anchor_coefficient'], settings['anchor_iterations'])
        self.alg.teacher_anchor = self.anchor
        self.imitation_optimizer = torch.optim.Adam(self.alg.policy.actor.parameters(), lr=3e-4)
        self.distill_completed = 0
        self.phase = 'imitation'
        self.logger_type = 'tensorboard'
        self.writer = SummaryWriter(log_dir=log_dir, flush_secs=10)
        if list(env.unwrapped._robot.joint_names) != manifest['contract']['joint_names']:
            raise ValueError('Runtime joint order does not match teacher action contract')
        if env.num_obs != self.teachers.obs_width:
            raise ValueError('Student observations do not match teacher gait contract')

    def initialize_student(self):
        # A useful initial actor, not an average of independent neural networks.
        source = self.teachers.actors[0].state_dict()
        target = self.alg.policy.actor.state_dict()
        # Stand/return experts retain 52 inputs; new clock columns start at zero.
        if target['0.weight'].shape != source['0.weight'].shape:
            target['0.weight'].zero_()
            target['0.weight'][:, :52].copy_(source['0.weight'])
            source = dict(source, **{'0.weight': target['0.weight']})
        self.alg.policy.actor.load_state_dict(source)
        with torch.no_grad():
            if hasattr(self.alg.policy, 'std'):
                self.alg.policy.std.fill_(0.3)
            else:
                self.alg.policy.log_std.fill_(torch.log(torch.tensor(0.3)).item())

    def save(self, path, infos=None):
        # Keep base checkpoint keys so ordinary play needs no teacher artifacts.
        state = dict(version=1, phase=self.phase, distill_completed=self.distill_completed,
                     ppo_completed=self.anchor.updates, settings=self.settings, manifest=self.manifest,
                     imitation_optimizer=self.imitation_optimizer.state_dict())
        saved = dict(model_state_dict=self.alg.policy.state_dict(),
                     optimizer_state_dict=self.alg.optimizer.state_dict(),
                     iter=self.current_learning_iteration, infos=infos, integration=state)
        temporary = Path(str(path) + '.tmp')
        torch.save(saved, temporary)
        temporary.replace(path)

    def load(self, path, load_optimizer=True):
        result = super().load(path, load_optimizer)
        state = torch.load(path, map_location='cpu', weights_only=False)['integration']
        if state['version'] != 1:
            raise ValueError('Unsupported integration checkpoint version')
        self.phase = state['phase']
        self.distill_completed = state['distill_completed']
        self.anchor.updates = state['ppo_completed']
        self.current_learning_iteration = self.anchor.updates
        self.imitation_optimizer.load_state_dict(state['imitation_optimizer'])
        # Restore the adaptive optimizer LR (the base runner does not save it separately).
        self.alg.learning_rate = self.alg.optimizer.param_groups[0]['lr']
        return result

    def distill(self):
        total = self.settings['distill_iterations']
        if self.phase != 'imitation':
            return
        replay = BalancedReplay(self.device, obs_width=self.env.num_obs)
        collecting = self.distill_completed < total
        obs, _ = self.env.reset()
        self.alg.policy.train()
        started = time.monotonic()
        last_print = started
        for iteration in range(self.distill_completed, total):
            # Initial demonstrations -> student states labelled by the frozen expert.
            teacher_probability = max(0.0, 1.0 - iteration / max(1.0, 0.7 * total))
            collected = torch.zeros(3, device=self.device)
            imitation_errors = torch.zeros(3, device=self.device)
            for _ in range(self.num_steps_per_env):
                with torch.no_grad():
                    labels = self.teachers(obs)
                    student = self.alg.policy.act_inference(obs)
                    if not torch.isfinite(student).all() or not torch.isfinite(labels).all():
                        raise RuntimeError('Nonfinite action during imitation')
                    modes = obs[:, 48:51].argmax(-1)
                    for mode in range(3):
                        mask = modes == mode
                        collected[mode] += mask.sum()
                        imitation_errors[mode] += (student[mask] - labels[mask]).square().mean(-1).sum()
                    replay.add(obs, labels)
                    use_teacher = torch.rand(len(obs), 1, device=self.device) < teacher_probability
                    executed = torch.where(use_teacher, labels, student)
                    result, _, _, _ = self.env.step(executed)
                    obs = result['observations']['policy']
            losses = []
            for _ in range(8):
                batch, labels, modes = replay.sample()
                prediction = self.alg.policy.act_inference(batch)
                loss = balanced_mse(prediction, labels, modes)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite imitation loss')
                self.imitation_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.alg.policy.actor.parameters(), 1.)
                self.imitation_optimizer.step()
                losses.append(loss.detach())
            self.distill_completed = iteration + 1
            error = (imitation_errors / collected.clamp_min(1)).cpu().tolist()
            mean_loss = torch.stack(losses).mean().item()
            self.writer.add_scalar('Distillation/replay_mse', mean_loss, iteration)
            self.writer.add_scalar('Distillation/teacher_action_probability', teacher_probability, iteration)
            for mode in range(3):
                self.writer.add_scalar(f'Distillation/current_mse_mode_{mode+1}', error[mode], iteration)
                self.writer.add_scalar(f'Distillation/samples_mode_{mode+1}', collected[mode].item(), iteration)
                self.writer.add_scalar(f'Distillation/replay_size_mode_{mode+1}', replay.sizes[mode], iteration)
            if iteration % 10 == 0 or time.monotonic() - last_print > 30 or self.distill_completed == total:
                print(f'[DISTILL] {self.distill_completed}/{total} loss={mean_loss:.5f} '
                      f'teacher_probability={teacher_probability:.3f} mode_mse={error}', flush=True)
                last_print = time.monotonic()
            if self.distill_completed % self.save_interval == 0:
                self.save(str(Path(self.log_dir) / f'imitation_{self.distill_completed}.pt'))
        if collecting and any(size == 0 for size in replay.sizes):
            raise RuntimeError('Imitation did not observe all three modes; increase num_envs/iterations')
        self.phase = 'ppo'
        self.save(str(Path(self.log_dir) / 'distilled.pt'))
        print(f'[DISTILL COMPLETE] {time.monotonic()-started:.1f}s; starting student-only PPO', flush=True)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        steps = self.settings['evaluation_steps']
        if self.phase == 'imitation':
            if steps and self.distill_completed == 0:
                self._diagnose('teacher_baseline', self.teachers, steps)
            self.distill()
            if steps:
                self._diagnose('distilled_student', self.alg.policy.act_inference, steps)
        # Never put teacher-executed transitions into PPO storage.
        self.env.reset()
        self.alg.storage.clear()
        super().learn(num_learning_iterations, init_at_random_ep_len=False)
        if steps:
            self._diagnose('ppo_student', self.alg.policy.act_inference, steps)

    def _diagnose(self, name, policy, steps):
        print(f'[INTEGRATION EVAL] {name}: {steps} steps', flush=True)
        metrics = diagnose_modes(self.env, policy, steps)
        path = Path(self.log_dir) / f'{name}_{self.anchor.updates}.json'
        path.write_text(json.dumps(metrics, indent=2))
        print(f'[INTEGRATION EVAL] {name}: {json.dumps(metrics)}', flush=True)
