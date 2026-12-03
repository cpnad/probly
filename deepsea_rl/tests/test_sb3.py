"""Tests für probly_rl.sb3: Deep Sea als gymnasium-Umgebung, Weltmodell-Bonus, Optimistic SAC."""

import pytest

pytest.importorskip("stable_baselines3")

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import torch

from envs import make_env
from probly_rl.sb3 import GymFromEnv, OptimisticSAC, WorldModelBonus, to_gym


def test_deepsea_as_gymnasium_env():
    env = to_gym(make_env("deepsea10"))
    assert isinstance(env, GymFromEnv) and env.action_space.n == 2 and env.observation_space.shape == (100,)
    obs, _ = env.reset(seed=3)
    assert obs.dtype == np.float32 and obs.sum() == 1.0
    for t in range(10):
        obs, r, term, trunc, _ = env.step(0)
    assert term or trunc
    cartpole = gym.make("CartPole-v1")
    assert to_gym(cartpole) is cartpole


def test_world_model_bonus_grows_with_novelty():
    env = WorldModelBonus(gym.make("CartPole-v1"), beta=0.1, warmup=100, train_every=100, train_steps=20, seed=0)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    bonuses = []
    for _ in range(600):
        _, r, term, trunc, info = env.step(int(rng.integers(2)))
        bonuses.append(info["bonus"])
        assert r == pytest.approx(info["env_reward"] + info["bonus"])
        if term or trunc:
            env.reset()
    assert bonuses[50] == 0.0 and max(bonuses[100:]) > 0.0 and max(bonuses) <= 0.1 * env.clip + 1e-9
    seen = env.x[0]
    far = seen.copy()
    far[:4] *= 50  # weit außerhalb der gesehenen Zustände
    assert env.sigma(far) > env.sigma(seen)


def test_world_model_bonus_decays_and_works_with_ppo():
    env = WorldModelBonus(to_gym(make_env("deepsea10")), beta=0.2, warmup=50, decay_steps=200, train_every=64, seed=1)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=1, seed=0, verbose=0)
    model.learn(320)
    assert env.steps >= 320 and env.beta_now() == 0.0 and env.sigma_running is not None


def test_world_model_bonus_fallback_and_evaluation_mode():
    calls = []

    def controller(obs):
        calls.append(obs)
        return 0

    env = WorldModelBonus(gym.make("CartPole-v1"), beta=0.1, warmup=100, train_every=100, train_steps=20, seed=0,
                          fallback=controller, fallback_quantile=0.5, fallback_penalty=-0.5)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for t in range(400):
        _, r, term, trunc, info = env.step(int(rng.integers(2)))
        assert (info["fallback"] and t >= 100) or not info["fallback"]  # erst nach dem Aufwärmen
        if info["fallback"]:
            assert info["bonus"] == 0.0 and r == pytest.approx(info["env_reward"] - 0.5)
        if term or trunc:
            env.reset()
    assert np.isfinite(env.threshold()) and len(calls) > 0  # Quantil 0.5: etwa jeder zweite Schritt
    env.training = False  # Bewertung: kein Bonus, keine Strafe, keine neuen Daten
    size = env.size
    env.reset(seed=1)
    _, r, _, _, info = env.step(1)
    assert env.size == size and info["bonus"] == 0.0 and r == info["env_reward"]


def test_optimistic_sac_runs_and_shifts_actions():
    torch.manual_seed(0)
    kwargs = {"learning_starts": 50, "buffer_size": 1000, "batch_size": 32, "seed": 0, "verbose": 0,
              "policy_kwargs": {"n_critics": 3, "net_arch": [32, 32]}}
    oac = OptimisticSAC("MlpPolicy", gym.make("Pendulum-v1"), **kwargs)
    oac.learn(150)
    assert oac.num_timesteps == 150
    action, buffer_action = oac._sample_action(learning_starts=0)
    assert np.all(np.abs(buffer_action) <= 1.0) and action.shape == (1, 1)
    assert np.all(np.abs(action) <= 2.0)  # Pendulum: Drehmoment in [-2, 2]
    # gleiche Critics: sigma = 0 hat keinen endlichen Gradienten, die Aktion muss trotzdem endlich sein
    critics = oac.critic.q_networks
    for c in critics[1:]:
        c.load_state_dict(critics[0].state_dict())
    action, buffer_action = oac._sample_action(learning_starts=0)
    assert np.all(np.isfinite(action)) and np.all(np.isfinite(buffer_action))
    # ohne Verschiebung ist es gewöhnliches SAC
    oac.delta = 0.0
    action, buffer_action = oac._sample_action(learning_starts=0)
    assert np.all(np.abs(buffer_action) <= 1.0)
