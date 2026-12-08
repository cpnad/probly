"""Regression checks for agent/environment extraction and old checkpoints."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

from agents import Agent, make_agent
from envs import ACTIONS, CurlingEnv, GymnasiumEnv
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("original_train", ROOT / "provenance/pilot_original/train_probly.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


class SeparationChecks(unittest.TestCase):
    """Check behavioral compatibility rather than just module names."""

    def setUp(self):
        torch.set_num_threads(1)

    def test_initialization_predictions_and_update_match_original(self):
        rng = np.random.default_rng(39)
        obs = rng.normal(size=39).astype(np.float32)
        for variant in ("dqn", "ens_eps", "ens_ucb"):
            old, new = original.Agent(variant, 7), Agent(variant, 7)
            for a, b in zip(old.values(obs), new.values(obs)):
                np.testing.assert_array_equal(a, b)
            batch = [
                (
                    rng.normal(size=39).astype(np.float32),
                    i % 45,
                    float(i % 3),
                    rng.normal(size=39).astype(np.float32),
                    i % 3 == 0,
                    np.ones(new.k),
                )
                for i in range(64)
            ]
            self.assertEqual(old.update(batch), new.update(batch))
            for old_m, new_m in zip(old.members, new.members):
                for a, b in zip(old_m.parameters(), new_m.parameters()):
                    self.assertTrue(torch.equal(a, b))

    def test_exploration_and_rng_sequence_match_original(self):
        obs = np.zeros(39, dtype=np.float32)
        for variant in ("dqn", "ens_eps", "ens_ucb"):
            old, new = original.Agent(variant, 7), Agent(variant, 7)
            old_rng, new_rng = np.random.default_rng(7), np.random.default_rng(7)
            for step in (1, 359, 360, 361, 800, 1200):
                mean, sigma = old.values(obs)
                eps = max(0.1, 1 - 0.9 * step / (1200 * 0.6))
                if variant == "ens_ucb" and step > 360:
                    expected = int((mean + sigma).argmax())
                elif old_rng.random() < eps:
                    expected = int(old_rng.integers(45))
                else:
                    expected = int(mean.argmax())
                got = new.act(obs, explore=True, step=step, total_steps=1200, rng=new_rng)
                self.assertEqual(got, expected)
                np.testing.assert_array_equal(old_rng.random(new.k), new_rng.random(new.k))

    def test_all_legacy_models_load_with_identical_predictions(self):
        paths = list((ROOT / "results").glob("batch_*/*/model.pt"))
        self.assertEqual(len(paths), 9)
        obs = np.random.default_rng(10).normal(size=39).astype(np.float32)
        for path in paths:
            data = torch.load(path, map_location="cpu", weights_only=True)
            old = original.Agent(data["variant"], data["config"]["seed"])
            for member, state in zip(old.members, data["members"]):
                member.load_state_dict(state)
            new = Agent.load(path)
            for a, b in zip(old.values(obs), new.values(obs)):
                np.testing.assert_array_equal(a, b)

    def test_non_curling_dimensions_roundtrip_and_training(self):
        import gymnasium as gym

        env = GymnasiumEnv(gym.make("CartPole-v1"))
        try:
            agent = make_agent(env, "ens_ucb", 7, gamma=0.99)
            self.assertEqual((agent.obs_dim, agent.n_actions), (4, 2))
            obs = env.reset(7)
            batch = []
            rng = np.random.default_rng(7)
            for step in range(64):
                a = agent.act(obs, explore=True, step=step + 1, total_steps=64, rng=rng)
                ns, r, term, trunc = env.step(a)
                batch.append((obs, a, r, ns, term, np.ones(5)))
                obs = env.reset(step + 8) if term or trunc else ns
            self.assertTrue(np.isfinite(agent.update(batch)))
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "model.pt"
                agent.save(path, {"seed": 7})
                restored = Agent.load(path)
                self.assertEqual((restored.obs_dim, restored.n_actions, restored.gamma), (4, 2, 0.99))
                np.testing.assert_array_equal(agent.values(obs)[0], restored.values(obs)[0])
        finally:
            env.close()

    def test_curling_adapter_preserves_physics_trajectory(self):
        from curling_env import ShotEnv

        raw = ShotEnv()
        expected = []
        try:
            obs, _ = raw.reset(seed=9000000)
            first = obs.copy()
            for action in (22, 28, 8):
                result = raw.step(ACTIONS[action])
                expected.append(result)
                if result[2] or result[3]:
                    break
        finally:
            raw.close()
        env = CurlingEnv()
        try:
            np.testing.assert_array_equal(first, env.reset(9000000))
            for action, old in zip((22, 28, 8), expected):
                new = env.step(action)
                np.testing.assert_array_equal(new[0], old[0])
                self.assertEqual(new[1:], old[1:4])
                self.assertEqual(env.last_info, old[4])
            with self.assertRaises(ValueError):
                env.step(-1)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
