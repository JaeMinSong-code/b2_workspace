"""CPU tests for expert routing, mode balance, PPO anchoring and resume state."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/rsl_rl'))
sys.path.insert(0, str(ROOT / 'source/rsl_rl_multi_critic'))
from _support.teachers import (TeacherSet, TeacherAnchor, BalancedReplay, balanced_mse,
                               build_actor, sha256, JOINT_NAMES, read_config, assert_contract)
from _support.multi_teacher import MultiTeacherRunner


def observations(n=12):
    obs = torch.randn(n, 52)
    obs[:, 48:51] = torch.nn.functional.one_hot(torch.arange(n) % 3, 3)
    return obs


def snapshot(directory, phase=False):
    entries = []
    for mode, width in enumerate((52, 50 if phase else 48, 52)):
        actor = build_actor([width, 8, 12], 'elu')
        with torch.no_grad():
            for p in actor.parameters():
                p.zero_()
            actor[-1].bias.fill_(mode + 1.)
        file = f'teacher_{mode}.pt'
        torch.save(dict(dims=[width, 8, 12], activation='elu', actor_state_dict=actor.state_dict()), Path(directory)/file)
        entries.append(dict(file=file, sha256=sha256(Path(directory)/file), mode=mode+1))
    result = dict(teachers=entries, contract=dict(clip_actions=100., joint_names=JOINT_NAMES))
    if phase:
        result['gait'] = {'gait_enabled': True}
    return result


class FakeEnv:
    """Observable actions allow us to assert that PPO never executes a teacher."""
    num_envs, num_obs, num_actions, max_episode_length = 12, 52, 12, 20
    device = 'cpu'
    def __init__(self):
        self.unwrapped = SimpleNamespace(_robot=SimpleNamespace(joint_names=JOINT_NAMES))
        self.episode_length_buf = torch.zeros(12, dtype=torch.long)
        self.obs = observations()
        self.executed = []
    def get_observations(self):
        return self.obs.clone(), {'observations': {'policy': self.obs.clone(), 'critic': torch.cat([self.obs, torch.zeros(12, 8)], -1)}}
    def reset(self):
        self.episode_length_buf.zero_()
        return self.get_observations()
    def step(self, action):
        self.executed.append(action.clone())
        self.obs[:, 30:42] = action
        self.episode_length_buf += 1
        _, result = self.get_observations()
        return result, torch.randn(12, 3)*.01, torch.zeros(12, dtype=torch.long), {'critic_weights': torch.ones(12, 3)}


def config():
    return dict(policy=dict(class_name='ActorCriticMultiCritic', actor_hidden_dims=[8], critic_hidden_dims=[8],
                            activation='elu', list_of_critics=['posture', 'locomotion', 'safety']),
                algorithm=dict(class_name='PPOMultiCritic', num_learning_epochs=1, num_mini_batches=2),
                num_steps_per_env=2, save_interval=100, logger='tensorboard')


class MultiTeacherTests(unittest.TestCase):
    def test_phase_student_initialization_distillation_and_ppo(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = snapshot(d, phase=True)
            env = FakeEnv()
            env.num_obs = 54
            env.obs = torch.cat((env.obs, torch.randn(12, 2)), -1)
            settings = dict(distill_iterations=2, anchor_coefficient=1., anchor_iterations=2, evaluation_steps=0)
            runner = MultiTeacherRunner(env, config(), d, 'cpu', manifest, settings)
            runner.git_status_repos = []
            runner.initialize_student()
            self.assertTrue(runner.alg.policy.actor[0].weight[:, 52:].eq(0).all())
            torch.testing.assert_close(runner.alg.policy.act_inference(env.obs), runner.teachers.actors[0](env.obs[:, :52]))
            runner.distill()
            runner.learn(1)
            self.assertEqual(runner.distill_completed, 2)
            self.assertEqual(runner.anchor.updates, 1)
            self.assertTrue((Path(d) / 'model_0.pt').is_file())
            runner.load(str(Path(d) / 'model_0.pt'))
            self.assertEqual(runner.alg.policy.actor[0].in_features, 54)
            runner.writer.close()

    def test_route_freeze_and_observation_widths(self):
        with tempfile.TemporaryDirectory() as d:
            teachers = TeacherSet(d, snapshot(d), 'cpu')
            obs = observations()
            expected = (torch.arange(12) % 3 + 1.)[:, None].expand(-1, 12)
            torch.testing.assert_close(teachers(obs), expected)
            self.assertTrue(all(not p.requires_grad for p in teachers.parameters()))
            # Biped output is independent of extra features; stand/return use 52.
            self.assertEqual(teachers.actors[1][0].in_features, 48)
            self.assertEqual(teachers.actors[0][0].in_features, 52)
            with self.assertRaises(ValueError):
                teachers(obs[:, :48])
            (Path(d)/'teacher_1.pt').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                TeacherSet(d, {'teachers': [{'file':'teacher_1.pt','sha256':'mismatch'}]}, 'cpu')

    def test_balancing_and_gradient(self):
        # Nine times as much mode 1 data must not dilute mode 2's error.
        p = torch.cat([torch.ones(9, 12), torch.full((1, 12), 3.)]).requires_grad_()
        modes = torch.tensor([0]*9+[1])
        loss = balanced_mse(p, torch.zeros_like(p), modes)
        self.assertAlmostEqual(loss.item(), 5.)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        replay = BalancedReplay('cpu', capacity=7)
        obs = observations(30)
        replay.add(obs, obs[:, :12])
        replay.add(obs[:9], obs[:9, :12])
        sample, labels, mode = replay.sample(5)
        self.assertEqual(replay.sizes, [7, 7, 7])
        self.assertEqual(torch.bincount(mode).tolist(), [5, 5, 5])
        torch.testing.assert_close(labels, sample[:, :12])

    def test_anchor_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = snapshot(d)
            settings = dict(distill_iterations=2, anchor_coefficient=1., anchor_iterations=2, evaluation_steps=0)
            env = FakeEnv()
            runner = MultiTeacherRunner(env, config(), d, 'cpu', manifest, settings)
            runner.git_status_repos = []
            runner.initialize_student()
            teachers_before = copy.deepcopy(runner.teachers.state_dict())
            runner.distill()
            self.assertEqual(runner.phase, 'ppo')
            self.assertEqual(runner.distill_completed, 2)
            self.assertEqual(runner.anchor.updates, 0)
            # PPO executes exactly alg.act output, even while teacher loss is active.
            env.executed.clear()
            recorded = []
            original = runner.alg.act
            def act(*args):
                action = original(*args)
                recorded.append(action.clone())
                return action
            runner.alg.act = act
            runner.learn(1)
            self.assertEqual(len(recorded), len(env.executed))
            for actual, expected in zip(env.executed, recorded):
                torch.testing.assert_close(actual, expected)
            self.assertEqual(runner.anchor.coefficient, .5)
            self.assertTrue(all(p.grad is None for p in runner.teachers.parameters()))
            for k, value in runner.teachers.state_dict().items():
                torch.testing.assert_close(value, teachers_before[k], rtol=0, atol=0)
            resumed = MultiTeacherRunner(FakeEnv(), config(), d, 'cpu', manifest, settings)
            resumed.git_status_repos = []
            resumed.load(str(Path(d)/'model_0.pt'))
            self.assertEqual(resumed.current_learning_iteration, 1)
            self.assertEqual(resumed.distill_completed, 2)
            self.assertEqual(resumed.anchor.coefficient, .5)
            torch.testing.assert_close(resumed.alg.policy.act_inference(env.obs), runner.alg.policy.act_inference(env.obs))
            resumed.learn(1)
            self.assertEqual(resumed.anchor.coefficient, 0.)
            self.assertTrue((Path(d)/'model_1.pt').is_file())
            runner.writer.close()
            resumed.writer.close()

    def test_yaml_tags_are_data_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'env.yaml'
            p.write_text('x: !!python/tuple [1, 2]\ny: !!python/object/apply:builtins.slice [null, null, null]\n')
            self.assertEqual(read_config(p), {'x':[1, 2], 'y':[None, None, None]})

    def test_reject_incompatible_action_contract(self):
        expected = dict(action_scale=.25, normalization=False)
        assert_contract(expected, expected, 'test')
        with self.assertRaises(ValueError):
            assert_contract(expected, dict(expected, action_scale=.5), 'test')
        with self.assertRaises(ValueError):
            assert_contract(expected, dict(expected, normalization=True), 'test')

    def test_resume_at_final_imitation_boundary(self):
        # A checkpoint can be written at the final imitation iteration before
        # the phase changes. Resuming it must neither re-distill nor fail empty replay.
        with tempfile.TemporaryDirectory() as d:
            runner = MultiTeacherRunner(FakeEnv(), config(), d, 'cpu', snapshot(d), dict(
                distill_iterations=2, anchor_coefficient=1., anchor_iterations=2, evaluation_steps=0))
            runner.distill_completed = 2
            runner.distill()
            self.assertEqual(runner.phase, 'ppo')
            self.assertTrue((Path(d)/'distilled.pt').is_file())
            runner.writer.close()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
