"""Continuous Gymnasium interface for the original 3v3 physical simulation.

This module contains no learning algorithm. Use one live instance per process;
the inherited PyBullet simulator uses the default physics connection.
"""

from __future__ import annotations

import contextlib
import io
import time

import gymnasium as gym
import numpy as np
import pybullet as p
from three_vs_three_env import DT, TARGET, ThreeVsThreeEnv


class ControlledSimulation(ThreeVsThreeEnv):
    def begin_shot(self):
        # Pause at a decision boundary instead of choosing a baseline action.
        self.waiting = True

    def choose_action(self, observation):
        return self.external_action

    def launch(self, angle, speed):
        self.external_action = (angle, speed)
        self.waiting = False
        super().begin_shot()


class ShotEnv(gym.Env):
    """Single-client environment. Do not put multiple instances in DummyVecEnv.

    PyBullet calls in the original demo use the default connection. Parallel
    environments must therefore run in separate processes.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, gui=False):
        super().__init__()
        self.gui = gui
        self.sim = None
        self.history = np.zeros((3, 5), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(39,), dtype=np.float32)

    def observation(self):
        positions = np.zeros((6, 3), dtype=np.float32)
        present = np.zeros(3, dtype=np.float32)
        for i, body in enumerate(self.sim.pucks):
            positions[i] = p.getBasePositionAndOrientation(body)[0]
            present[i] = 1
        for j, body in enumerate(self.sim.opponents):
            positions[3 + j] = p.getBasePositionAndOrientation(body)[0]
        return np.concatenate(
            (positions.ravel(), present, [min(self.sim.shot_number, 3) / 3], self.history.ravel(), TARGET)
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        episode_seed = int(self.np_random.integers(0, 2**31 - 1))
        with contextlib.redirect_stdout(io.StringIO()):
            if self.sim is None:
                self.sim = ControlledSimulation(gui=self.gui, seed=episode_seed)
            else:
                self.sim.rng = np.random.default_rng(episode_seed)
                self.sim.reset()
        self.history.fill(0)
        self.finished = False
        return self.observation(), {}

    def step(self, action):
        if self.finished:
            raise RuntimeError("Reset the environment before another shot.")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Action must contain two finite numbers.")
        action = np.clip(action, -1, 1)
        angle, speed = float(action[0] * 16), float(0.75 + action[1] * 0.20)
        index = self.sim.shot_number - 1
        launched_body = self.sim.puck
        if self.gui:
            print(f"Shot {index + 1}: angle={angle:+.1f} deg, speed={speed:.3f} m/s", flush=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.sim.launch(angle, speed)
            while not self.sim.done and not self.sim.waiting:
                start = time.perf_counter()
                if self.gui:
                    if not p.isConnected(self.sim.client):
                        raise KeyboardInterrupt
                    keys = p.getKeyboardEvents()
                    if keys.get(27, 0) & p.KEY_WAS_TRIGGERED:
                        raise KeyboardInterrupt
                self.sim.step()
                if self.gui:
                    time.sleep(max(0, DT - (time.perf_counter() - start)))
        pos = p.getBasePositionAndOrientation(launched_body)[0]
        release = self.sim.shots[index]["release_speed"] if len(self.sim.shots) > index else 0
        self.history[index] = [*action, release, pos[0], pos[1]]
        self.finished = self.sim.done
        reward = float(self.sim.reward) if self.finished else 0.0
        # Terminal data is for logging only; hidden parameters are not returned.
        info = {}
        if self.finished:
            info = dict(
                final_reward=reward,
                reason=self.sim.result["reason"],
                valid_shots=sum(s["valid"] for s in self.sim.shots),
                collision_pairs=self.sim.result["collision_pairs"],
            )
        return self.observation(), reward, self.finished, False, info

    def close(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None
