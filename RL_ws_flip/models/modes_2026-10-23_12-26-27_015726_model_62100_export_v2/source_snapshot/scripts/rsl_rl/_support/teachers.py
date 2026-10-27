"""Frozen mode experts, checked action contracts, and balanced imitation losses.

This module is simulator independent. Mode one-hot stays at 48:51; optional
clock features are at 52:54. Biped experts receive the first 48 plus that clock.
"""
import hashlib
import json
from pathlib import Path
import shutil

import torch
from torch import nn
import yaml

PROFILES = ('stand_hold', 'biped', 'quad_return')
JOINT_NAMES = [f'{leg}_{joint}_joint' for joint in ('hip', 'thigh', 'calf') for leg in ('FL', 'FR', 'RL', 'RR')]


class ConfigLoader(yaml.SafeLoader):
    """Read Isaac YAML tags as data only (never import/execute their constructors)."""


def _unknown(loader, tag, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    return loader.construct_scalar(node)


ConfigLoader.add_multi_constructor('', _unknown)


def read_config(path):
    with Path(path).open() as stream:
        return yaml.load(stream, Loader=ConfigLoader)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def contract(cfg, agent):
    # All three tasks share the observation formula and upright reference pose.
    keys = ('action_scale', 'front_stand_hip', 'front_stand_thigh', 'front_stand_calf',
            'rear_stand_thigh', 'rear_stand_calf')
    actuator_keys = ('joint_names_expr', 'effort_limit', 'velocity_limit', 'velocity_limit_sim',
                     'stiffness', 'damping', 'min_delay', 'max_delay')
    return dict(
        observation_contract='b2-angular-gravity-relative-q-qd-last-action-mode-command-v1',
        joint_names=JOINT_NAMES,
        **{key: cfg[key] for key in keys},
        policy_dt=cfg['decimation'] * cfg['sim']['dt'],
        asset=cfg['robot']['spawn']['usd_path'],
        default_joint_pos=cfg['robot']['init_state']['joint_pos'],
        actuators={name: {key: values.get(key) for key in actuator_keys}
                   for name, values in cfg['robot']['actuators'].items()},
        clip_actions=agent['clip_actions'],
        normalization=agent.get('empirical_normalization', False),
    )


def assert_contract(expected, actual, name):
    if expected != actual or actual['normalization']:
        differences = [k for k in expected if expected[k] != actual.get(k)]
        raise ValueError(f'{name}: incompatible teacher control/observation contract: {differences}')


def build_actor(dims, activation):
    activations = {'elu': nn.ELU, 'relu': nn.ReLU, 'tanh': nn.Tanh, 'selu': nn.SELU,
                   'lrelu': nn.LeakyReLU, 'sigmoid': nn.Sigmoid}
    if activation not in activations:
        raise ValueError(f'Unsupported teacher activation: {activation}')
    layers = []
    for i, (left, right) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(left, right))
        if i < len(dims) - 2:
            layers.append(activations[activation]())
    return nn.Sequential(*layers)


def prepare_teachers(args, run, cfg, agent, resume_state=None):
    """Export immutable actor-only copies into this run, with provenance hashes."""
    from .biped import latest_checkpoint
    from .profiles import log_root
    from .gait_config import apply_gait, gait_settings
    run = Path(run)
    directory = run / 'teachers'
    directory.mkdir(parents=True, exist_ok=True)
    expected = contract(cfg.to_dict(), dict(agent.to_dict(), clip_actions=agent.clip_actions))
    if resume_state is not None:
        manifest = resume_state['manifest']
        apply_gait(cfg, manifest.get('gait', {'gait_enabled': False}), modes=True)
        assert_contract(expected, manifest['contract'], 'resume')
        previous = Path(args.resume_path).resolve().parent
        for item in manifest['teachers']:
            source = previous / item['file']
            if sha256(source) != item['sha256']:
                raise ValueError(f'Teacher snapshot changed: {source}')
            shutil.copy2(source, run / item['file'])
        source = previous / manifest['bank']['file']
        if sha256(source) != manifest['bank']['sha256']:
            raise ValueError('Return-state bank changed since checkpoint')
        shutil.copy2(source, run / manifest['bank']['file'])
    else:
        manifest = {'version': 1, 'contract': expected, 'teachers': []}
        choices = (args.teacher_stand, args.teacher_biped, args.teacher_return)
        for index, (profile, choice) in enumerate(zip(PROFILES, choices)):
            source = (latest_checkpoint(log_root(profile)) if choice == 'latest' else Path(choice)).resolve()
            env_cfg = read_config(source.parent / 'params/env.yaml')
            agent_cfg = read_config(source.parent / 'params/agent.yaml')
            from .profiles import EXPERIMENTS
            if agent_cfg['experiment_name'] != EXPERIMENTS[profile]:
                raise ValueError(f'{source} is not a {profile} policy')
            assert_contract(expected, contract(env_cfg, agent_cfg), profile)
            if profile != 'biped':
                for key in ('pose_blend_upright_start', 'pose_blend_upright_end', 'quad_height'):
                    if env_cfg[key] != getattr(cfg, key):
                        raise ValueError(f'{profile}: incompatible {key}')
            source_hash = sha256(source)
            checkpoint = torch.load(source, map_location='cpu', weights_only=False)
            if sha256(source) != source_hash:
                raise RuntimeError(f'Checkpoint changed while reading: {source}; select a completed checkpoint')
            weights = {key.removeprefix('actor.'): value.detach().cpu().clone()
                       for key, value in checkpoint['model_state_dict'].items() if key.startswith('actor.')}
            width = 48 if profile == 'biped' else 52
            if profile == 'biped' and env_cfg.get('gait_enabled', False):
                width = 50
                manifest['gait'] = gait_settings(env_cfg)
                apply_gait(cfg, manifest['gait'], modes=True)
            dims = [width, *agent_cfg['policy']['actor_hidden_dims'], 12]
            actor = build_actor(dims, agent_cfg['policy']['activation'])
            actor.load_state_dict(weights, strict=True)
            if not all(torch.isfinite(value).all() for value in weights.values()):
                raise ValueError(f'Nonfinite actor weights: {source}')
            relative = f'teachers/{profile}.pt'
            torch.save({'actor_state_dict': weights, 'dims': dims, 'activation': agent_cfg['policy']['activation']}, run / relative)
            manifest['teachers'].append(dict(mode=index + 1, profile=profile, source=str(source),
                source_sha256=source_hash, file=relative, sha256=sha256(run / relative)))
            print(f'[TEACHER] mode {index + 1}: {source}', flush=True)
            if profile == 'quad_return':
                bank = source.parent / 'params/standing_states.pt'
                target = directory / 'standing_states.pt'
                shutil.copy2(bank, target)
                manifest['bank'] = dict(file='teachers/standing_states.pt', sha256=sha256(target))
    (run / 'params').mkdir(exist_ok=True)
    (run / 'params/teachers.json').write_text(json.dumps(manifest, indent=2))
    cfg.return_states_path = str((run / manifest['bank']['file']).resolve())
    cfg.modes_stand_hip_alignment = True
    cfg.stand_hold_episode_probability = 0.2
    return manifest


class TeacherSet(nn.Module):
    def __init__(self, run, manifest, device):
        super().__init__()
        actors = []
        for item in manifest['teachers']:
            source = Path(run) / item['file']
            if sha256(source) != item['sha256']:
                raise ValueError(f'Teacher snapshot hash mismatch: {source}')
            saved = torch.load(source, map_location='cpu', weights_only=True)
            actor = build_actor(saved['dims'], saved['activation'])
            actor.load_state_dict(saved['actor_state_dict'])
            actors.append(actor)
        self.actors = nn.ModuleList(actors).to(device).eval()
        self.requires_grad_(False)
        self.clip = manifest['contract']['clip_actions']
        self.obs_width = 54 if manifest.get('gait', {}).get('gait_enabled', False) else 52

    @torch.no_grad()
    def forward(self, obs):
        if obs.ndim != 2 or obs.shape[1] != self.obs_width:
            raise ValueError(f'Teachers require unnormalized B2Modes observations [N,{self.obs_width}]')
        modes = obs[:, 48:51].argmax(-1)
        result = obs.new_empty((len(obs), 12))
        for mode, actor in enumerate(self.actors):
            mask = modes == mode
            # Empty batches are supported by all actor layers; no GPU sync needed.
            features = obs[mask, :48 if mode == 1 else 52]
            if mode == 1 and actor[0].in_features == 50:
                features = torch.cat((features, obs[mask, 52:54]), -1)
            result[mask] = actor(features)
        return result.clamp(-self.clip, self.clip)


def balanced_mse(prediction, target, modes):
    """Each represented mode contributes equally, regardless of dwell duration."""
    squared = (prediction - target).square().mean(-1)
    masks = torch.nn.functional.one_hot(modes, 3).to(squared.dtype)
    counts = masks.sum(0)
    errors = (squared[:, None] * masks).sum(0) / counts.clamp_min(1)
    return errors.sum() / (counts > 0).sum().clamp_min(1)


class TeacherAnchor:
    def __init__(self, teachers, coefficient, decay_iterations):
        self.teachers = teachers
        self.initial_coefficient = coefficient
        self.decay_iterations = decay_iterations
        self.updates = 0

    @property
    def coefficient(self):
        return self.initial_coefficient * max(0., 1. - self.updates / self.decay_iterations)

    def loss(self, obs, mean):
        if self.coefficient == 0:
            return mean.sum() * 0.0
        target = self.teachers(obs)
        return balanced_mse(mean, target, obs[:, 48:51].argmax(-1))


class BalancedReplay:
    """Bounded per-mode rings; replay contains both teacher and student states."""
    def __init__(self, device, capacity=8192, obs_width=52):
        self.capacity = capacity
        self.obs = torch.zeros(3, capacity, obs_width, device=device)
        self.actions = torch.zeros(3, capacity, 12, device=device)
        self.sizes = [0, 0, 0]
        self.positions = [0, 0, 0]

    @torch.no_grad()
    def add(self, obs, labels):
        modes = obs[:, 48:51].argmax(-1)
        for mode in range(3):
            selected = (modes == mode).nonzero().flatten()
            if len(selected) > self.capacity:
                selected = selected[torch.randperm(len(selected), device=obs.device)[:self.capacity]]
            n = len(selected)
            indices = (torch.arange(n, device=obs.device) + self.positions[mode]) % self.capacity
            self.obs[mode, indices] = obs[selected]
            self.actions[mode, indices] = labels[selected]
            self.positions[mode] = (self.positions[mode] + n) % self.capacity
            self.sizes[mode] = min(self.capacity, self.sizes[mode] + n)

    def sample(self, per_mode=256):
        observations, actions, modes = [], [], []
        for mode, size in enumerate(self.sizes):
            if size:
                indices = torch.randint(size, (per_mode,), device=self.obs.device)
                observations.append(self.obs[mode, indices])
                actions.append(self.actions[mode, indices])
                modes.append(torch.full((per_mode,), mode, dtype=torch.long, device=self.obs.device))
        if not observations:
            raise ValueError('Cannot sample empty imitation replay')
        return torch.cat(observations), torch.cat(actions), torch.cat(modes)
