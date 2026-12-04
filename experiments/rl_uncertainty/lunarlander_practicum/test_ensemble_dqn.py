"""Small deterministic tests for the opt-in ensemble trainer."""
import csv
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from run_baseline import digest
from train_dqn import DQN
from train_ensemble_dqn import RISK_AWARE, TRAINER_MODES, make_estimator, run, select_action


class FixedMember:
    def __init__(self, values):
        self.values = np.array(values, dtype=np.float32)

    def batch_q_values(self, states):
        if not torch.is_inference_mode_enabled():
            raise AssertionError("Action scoring must run in inference mode.")
        return np.broadcast_to(self.values, (len(states), len(self.values)))


class EnsembleExplorationTests(unittest.TestCase):
    def setUp(self):
        self.estimator = make_estimator([
            FixedMember([5, 1, -3, 0]),
            FixedMember([5, 1, 0, 0]),
            FixedMember([5, 1, 3, 0]),
        ])
        self.state = np.zeros(8, dtype=np.float32)
        self.action_space = Mock()
        self.action_space.sample.return_value = 1

    def choose(self, mode, epsilon):
        return select_action(self.state, self.estimator, epsilon, mode,
                             random.Random(42), self.action_space)

    def test_forced_disagreement_uses_std_and_random_uses_sampler(self):
        self.assertEqual(self.choose("disagreement", 1.0), 2)
        self.action_space.sample.assert_not_called()
        self.assertEqual(self.choose("random", 1.0), 1)
        self.action_space.sample.assert_called_once_with()

    def test_zero_epsilon_uses_identical_mean_q_actions(self):
        for mode in TRAINER_MODES:
            with self.subTest(mode=mode):
                self.assertEqual(self.choose(mode, 0.0), 0)
        self.action_space.sample.assert_not_called()

    def test_risk_can_override_disagreement_near_ground(self):
        state = self.state.copy()
        state[1], state[3] = 1.0, -0.25
        # Give coasting a modest spread advantage over the main engine.
        estimator = make_estimator([FixedMember([q, 0, 0, 0]) for q in (-2, 0, 2)])
        diagnostic = Mock()

        def choose(epsilon):
            return select_action(state, estimator, epsilon, "risk_aware", random.Random(42),
                                 self.action_space, on_risk=diagnostic)
        self.assertEqual(choose(1.0), 0)
        state[1] = 0.02
        self.assertEqual(choose(1.0), 2)
        self.assertLess(RISK_AWARE.proxy(state)[2], RISK_AWARE.proxy(state)[0])
        self.assertEqual(diagnostic.call_args.args[:4], (2, 0, 0, 2))
        diagnostic.reset_mock()
        self.assertEqual(choose(0.0), 0)
        diagnostic.assert_not_called()
        self.action_space.sample.assert_not_called()

    def test_proxy_prefers_corrective_side_actions(self):
        state = self.state.copy()
        state[1] = 0.05
        state[4] = 0.30
        positive = RISK_AWARE.proxy(state)
        state[4] *= -1
        negative = RISK_AWARE.proxy(state)
        self.assertLess(positive[3], positive[1])
        self.assertLess(negative[1], negative[3])
        self.assertTrue(np.all((positive >= 0) & (positive <= 1)))

    def test_action_diagnostics_measure_selected_action_without_changing_it(self):
        for mode, epsilon, expected in (("random", 1.0, 1),
                                        ("disagreement", 1.0, 2), ("disagreement", 0.0, 0)):
            with self.subTest(mode=mode, epsilon=epsilon):
                row = Mock()
                action = select_action(self.state, self.estimator, epsilon, mode,
                                       random.Random(42), self.action_space, on_action=row)
                self.assertEqual(action, self.choose(mode, epsilon))
                recorded_epsilon, explored, selected, differs, spread = row.call_args.args
                self.assertEqual((recorded_epsilon, explored, selected, differs),
                                 (epsilon, epsilon == 1, expected, expected != 0))
                self.assertAlmostEqual(spread, np.sqrt(6) if expected == 2 else 0.0, places=6)

    def test_short_matched_runs_and_no_overwrite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sentinel = root / "existing-result.csv"
            sentinel.write_bytes(b"return\n123\n")
            configs = []
            for mode in ("random", "disagreement"):
                output = root / mode
                options = dict(seed=42, max_steps=65, mode=mode, checkpoint_interval=63)
                run(output, **options)
                config = json.loads((output / "config.json").read_text())
                self.assertEqual(config.pop("exploration_mode"), mode)
                configs.append(config)
                metadata = json.loads((output / "run.json").read_text())
                self.assertEqual(metadata["status"], "completed")
                self.assertEqual(metadata["training_steps"], 65)
                self.assertEqual(metadata["member_updates"], [2, 2, 2])
                with (output / "training.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(sum(int(row["length"]) for row in rows), 65)
                self.assertEqual(int(rows[-1]["training_steps"]), 65)
                with (output / "exploration.csv").open(newline="") as stream:
                    actions = list(csv.DictReader(stream))
                self.assertEqual([int(row["environment_step"]) for row in actions], list(range(1, 66)))
                self.assertEqual(actions[0]["exploration_branch"], "True")
                self.assertTrue(all(0 <= int(row["selected_action"]) < 4 for row in actions))
                entries = metadata["checkpoints"]
                self.assertEqual({(entry["member"], entry["step"]) for entry in entries},
                                 {(member, step) for member in range(3) for step in (63, 65)})
                for entry in entries:
                    path = output / entry["file"]
                    self.assertEqual(digest(path), entry["sha256"])
                    DQN().load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                before = {path: digest(path) for path in output.rglob("*") if path.is_file()}
                with self.assertRaises(FileExistsError):
                    run(output, **options)
                self.assertEqual(before, {path: digest(path) for path in output.rglob("*") if path.is_file()})
            self.assertEqual(configs[0], configs[1])
            self.assertEqual(sentinel.read_bytes(), b"return\n123\n")


if __name__ == "__main__":
    unittest.main()
