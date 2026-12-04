"""Deterministic controls for the step-matched ensemble comparison."""
import random
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from controlled_ensemble_probes import ExperienceLog, experience_flags, state_regime
from run_controlled_ensemble import make_plan, normalized_auc
from train_dqn import ReplayBuffer
from train_ensemble_dqn import StepSchedule, train_ensemble


class ShortEpisodes(gym.Env):
    def __init__(self, limit):
        self.limit = limit
        self.action_space = gym.spaces.Discrete(4)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return np.zeros(8, dtype=np.float32), 1.0, False, self.t == self.limit, {}


class ControlledEnsembleTests(unittest.TestCase):
    def test_equal_step_clocks_with_different_episode_boundaries(self):
        torch.set_num_threads(1)
        schedule = StepSchedule(epsilon_decay_steps=1, target_sync_steps=13)
        panels = []
        masks = []
        for mode, limit in (("random", 3), ("disagreement", 7)):
            actions, syncs, transitions = [], [], []

            class AuditReplay(ReplayBuffer):
                def add(self, state, action, reward, next_state, done):
                    masks.append(done)
                    super().add(state, action, reward, next_state, done)

            with patch("train_ensemble_dqn.ReplayBuffer", AuditReplay):
                members = train_ensemble(
                    ShortEpisodes(limit),seed=10,max_steps=65,mode=mode,schedule=schedule,
                    on_action=lambda step,eps,branch,*_: actions.append((step,eps,branch)),
                    on_sync=syncs.append,
                    on_transition=lambda *args: transitions.append(args),
                )
            self.assertEqual(syncs, [13,26,39,52,65])
            self.assertEqual([m.updates for m in members], [2,2,2])
            self.assertTrue(all(torch.equal(p, q) for member in members
                                for p,q in zip(member.online.parameters(),member.target.parameters())))
            self.assertEqual(masks[-65:], [row[-1] for row in transitions])
            panels.append(actions)
        self.assertEqual(panels[0],panels[1])
        rng = random.Random(10)
        self.assertEqual(panels[0], [(i,schedule.epsilon(i-1),rng.random()<schedule.epsilon(i-1))
                                     for i in range(1,66)])

    def test_fixed_behavior_definitions(self):
        unstable=np.array([.1,.10,.65,.0,.0,0,0,0])
        stable=np.array([.1,.10,.01,.0,.0,0,0,0])
        descending=np.array([.1,.10,.01,-.25,.0,0,0,0])
        self.assertEqual(state_regime(stable), "low_stable")
        self.assertEqual(state_regime(descending), "near_pad_descent")
        self.assertEqual(experience_flags(unstable,stable), (True,True,True,False))
        log=ExperienceLog([1,2])
        log(1,unstable,0,stable,0,False,False)
        log(2,stable,0,descending,0,False,False)
        self.assertEqual([r["recovery_fraction"] for r in log.windows], [1.,0.])

    def test_prespecified_panels_and_auc(self):
        plan=make_plan(False)
        self.assertEqual(plan["checkpoint_steps"], [50_000,100_000,150_000,200_000])
        self.assertEqual(len(plan["training_seeds"]),10)
        self.assertEqual(len(plan["validation_reset_seeds"]),24)
        self.assertEqual(len(plan["test_reset_seeds"]),50)
        self.assertEqual(len(set(plan["training_seeds"]+plan["validation_reset_seeds"]
                                 +plan["test_reset_seeds"])),84)
        self.assertEqual(normalized_auc([(0,0),(2,2),(4,4)]),2.)


if __name__=="__main__":
    unittest.main()
