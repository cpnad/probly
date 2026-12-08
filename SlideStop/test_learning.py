"""Semantic checks for the learning implementation (no physics training)."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from train_probly import Agent


class LearningChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.obs = np.zeros(39, dtype=np.float32)

    def test_terminal_reward_does_not_bootstrap(self):
        agent = Agent("dqn", 7)
        with torch.no_grad():
            for p in agent.members[0].parameters():
                p.zero_()
            for p in agent.targets[0].parameters():
                p.zero_()
            agent.targets[0][-1].bias.fill_(100)
        batch = [(self.obs, 0, 1.0, self.obs, True, np.ones(1))] * 64
        # Huber(0, 1) = .5. A target-network leak would make this ~100.
        self.assertAlmostEqual(agent.update(batch), 0.5, places=5)
        self.assertTrue(all(p.grad is None for p in agent.targets[0].parameters()))

    def test_probly_statistics_and_member_independence(self):
        agent = Agent("ens_ucb", 7)
        mean, sigma = agent.values(self.obs)
        raw = torch.stack([m(torch.tensor(self.obs)[None]) for m in agent.members]).detach().numpy()[:, 0]
        np.testing.assert_allclose(mean, raw.mean(0), atol=1e-6)
        np.testing.assert_allclose(sigma, raw.std(0), atol=1e-6)
        self.assertEqual(len({m[0].weight.data_ptr() for m in agent.members}), 5)
        self.assertTrue(np.all(np.isfinite(sigma)))

    def test_bootstrap_mask_excludes_member_and_target_stays_frozen(self):
        agent = Agent("ens_eps", 7)
        before = [p.clone() for p in agent.members[0].parameters()]
        targets = [[p.clone() for p in t.parameters()] for t in agent.targets]
        mask = np.array([0, 1, 1, 1, 1])
        agent.update([(self.obs, 0, 2.0, self.obs, True, mask)] * 64)
        self.assertTrue(all(torch.equal(p, b) for p, b in zip(agent.members[0].parameters(), before)))
        for target, old in zip(agent.targets, targets):
            self.assertTrue(all(torch.equal(p, b) for p, b in zip(target.parameters(), old)))


if __name__ == "__main__":
    unittest.main()
