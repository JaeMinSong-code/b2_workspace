"""CPU checks that history PPO uses the same constraint rules as CENet PPO."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/rsl_rl_constraints"))

from rsl_rl.algorithms.ppo_cnet import PPO as CENetPPO
from rsl_rl.algorithms.ppo_historyencoder import PPO as HistoryPPO
from rsl_rl.modules import Actor, AuxiliaryNetworks, CostCritic, RewardCritic


class MatchedAux(AuxiliaryNetworks):
    """Give both algorithms identical features to isolate their PPO math."""

    def __init__(self):
        super().__init__(15, 15, 2, 5, 15, 4,
                         velocity_estimator_hidden_dims=[8],
                         privileged_encoder_hidden_dims=[8],
                         height_encoder_hidden_dims=[8],
                         velocity_estimator_output_dim=3,
                         priv_encoder_output_dim=4, height_encoder_output_dim=2)

    def cenet_infer(self, history):
        return self.infer_velocity(history), self.infer_priv_latent(history)

    def cenet_forward_train(self, history):
        velocity, latent = self.cenet_infer(history)
        return dict(mean_vel=velocity, mean_latent=latent,
                    logvar_latent=latent * 0,
                    recon=latent.mean(-1, keepdim=True).expand(-1, 5))


def make_ppo(cls, batches=2, learning_rate=0.0):
    torch.manual_seed(12)
    ppo = cls(Actor(12, 2, actor_hidden_dims=[8]),
              RewardCritic(7, critic_hidden_dims=[8]),
              CostCritic(7, 6, critic_hidden_dims=[8]), MatchedAux(), 6,
              num_learning_epochs=2, num_mini_batches=batches,
              learning_rate=learning_rate, max_grad_norm=1e9)
    for group in ppo.aux_networks_optimizer.param_groups:
        group["lr"] = learning_rate
    return ppo


def init_storage(ppo, envs=4, steps=4):
    ppo.init_storage(envs, 6, steps, [5], [15], [12], [7], [2],
                     [15], [3], [15], [4], [2])


def collect_rollout(ppo):
    init_storage(ppo)
    with torch.inference_mode():
        for _ in range(4):
            history = torch.randn(4, 15)
            ppo.act(torch.randn(4, 5), history, torch.randn(4, 7), history,
                    torch.randn(4, 3), history, torch.randn(4, 4), torch.randn(4, 2))
            ppo.transition.next_prop_observations = torch.randn(4, 5)
            ppo.process_env_step(torch.randn(4), torch.rand(4, 6), torch.zeros(4), {})
        ppo.compute_returns(torch.randn(4, 7))
    # Deliberately heterogeneous minibatches: global decisions must stay fixed.
    x = torch.arange(16, dtype=torch.float).reshape(4, 4, 1)
    ppo.storage.cost_targets.copy_(x * torch.tensor([1.4, .5, .1, 1., 10., .2]))
    ppo.storage.cost_advantages = (x + 1).square() * torch.arange(1., 7.)
    # Non-unit ratios make surrogate loss sensitive to normalization and gating.
    ppo.storage.actions_log_prob.add_(torch.linspace(-.3, .3, 16).reshape(4, 4, 1))


class ConstraintParityTest(unittest.TestCase):
    def test_bootstrap_matches_cenet(self):
        for with_timeouts in (True, False):
            stored = []
            for cls in (CENetPPO, HistoryPPO):
                ppo = make_ppo(cls)
                init_storage(ppo, envs=3, steps=1)
                with torch.inference_mode():
                    history = torch.zeros(3, 15)
                    ppo.act(torch.zeros(3, 5), history, torch.zeros(3, 7), history,
                            torch.zeros(3, 3), history, torch.zeros(3, 4), torch.zeros(3, 2))
                    ppo.transition.next_prop_observations = torch.zeros(3, 5)
                    ppo.transition.reward_values = torch.full((3, 1), 2.)
                    ppo.transition.cost_values = torch.full((3, 6), 3.)
                    # early termination, timeout, ongoing
                    infos = {"time_outs": torch.tensor([0., 1., 0.])} if with_timeouts else {}
                    ppo.process_env_step(torch.ones(3), torch.ones(3, 6),
                                         torch.tensor([1., 1., 0.]), infos)
                stored.append((ppo.storage.rewards[0], ppo.storage.costs[0]))
            for actual, reference in zip(stored[1], stored[0]):
                torch.testing.assert_close(actual, reference)
            expected_rewards = torch.ones(3, 1)
            expected_costs = torch.ones(3, 6)
            if with_timeouts:
                expected_rewards[1] += ppo.gamma * 2
                expected_costs[:2] += ppo.gamma * 3
            torch.testing.assert_close(stored[1][0], expected_rewards)
            torch.testing.assert_close(stored[1][1], expected_costs)

    def test_rollout_constraint_math_matches_cenet(self):
        for batches in (2, 4):
            with self.subTest(batches=batches):
                reference = make_ppo(CENetPPO, batches)
                history = make_ppo(HistoryPPO, batches)
                collect_rollout(reference)
                history.storage = deepcopy(reference.storage)
                expected_costs = reference.storage.cost_targets.mean(dim=(0, 1))
                results = []
                for ppo in (reference, history):
                    torch.manual_seed(123)
                    results.append(ppo.update())
                for losses, costs in results:
                    torch.testing.assert_close(costs, expected_costs)
                    self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in losses.values()))
                for key in ("surrogate", "value_function", "mean_cost_value_loss", "entropy"):
                    self.assertAlmostEqual(results[0][0][key], results[1][0][key], places=6)
                for ref, actual in zip(reference.actor.parameters(), history.actor.parameters()):
                    torch.testing.assert_close(actual.grad, ref.grad)
                self.assertEqual(history.con_thresholds.device, next(history.actor.parameters()).device)

    def test_history_networks_still_learn(self):
        ppo = make_ppo(HistoryPPO, learning_rate=1e-3)
        collect_rollout(ppo)
        modules = [ppo.actor, ppo.aux_networks.privileged_encoder, ppo.aux_networks.velocity_estimator]
        before = [[p.detach().clone() for p in module.parameters()] for module in modules]
        losses, _ = ppo.update()
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in losses.values()))
        for module, old in zip(modules, before):
            self.assertTrue(any(not torch.equal(p, prev) for p, prev in zip(module.parameters(), old)))


if __name__ == "__main__":
    unittest.main()
