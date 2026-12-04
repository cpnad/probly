

import argparse
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# 1. Neuronales Netzwerk
class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, state):
        return self.network(state)


# 2. Replay Buffer
class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append(
            (state, action, reward, next_state, done)
        )

    def sample(self, batch_size, *, rng=None):
        sampler = random if rng is None else rng
        return sampler.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


BASELINE = {
    "environment": "LunarLander-v3",
    "enable_wind": False,
    "episode_limit": 1000,
    "architecture": [8, 64, 64, 4],
    "activation": "ReLU",
    "optimizer": "Adam",
    "loss": "SmoothL1Loss",
    "learning_rate": 0.0005,
    "replay_capacity": 100000,
    "batch_size": 64,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_min": 0.05,
    "epsilon_decay_per_episode": 0.995,
    "target_sync_episodes": 10,
    "mask_truncation": True,
}


def resolve_device(name):
    if name not in ("cpu", "mps"):
        raise ValueError("Training device must be cpu or mps")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this process. Run from an ARM64 macOS Terminal with Metal access.")
    return torch.device(name)


def update_dqn(agent, target_network, optimizer, loss_function, batch, *, gamma, device):
    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.tensor(
        np.array(states), dtype=torch.float32, device=device
    )
    actions = torch.tensor(actions, dtype=torch.int64, device=device)
    rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
    next_states = torch.tensor(
        np.array(next_states), dtype=torch.float32, device=device
    )
    dones = torch.tensor(dones, dtype=torch.float32, device=device)

    # Vorhersage der Q-Werte
    predicted_q = agent(states).gather(
        1, actions.unsqueeze(1)
    ).squeeze(1)

    # Ziel-Q-Werte
    with torch.no_grad():
        next_q = target_network(next_states).max(dim=1).values
        target_q = rewards + gamma * next_q * (1 - dones)

    # Fehler berechnen
    loss = loss_function(predicted_q, target_q)

    # Gewichte aktualisieren
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()


def train(env, *, seed=None, max_episodes=None, max_steps=None,
          on_episode=None, on_step=None, device="cpu", config=None, on_loss=None):
    device = resolve_device(device)
    if config is None:
        config = BASELINE
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env.action_space.seed(seed)
    agent = DQN()
    target_network = DQN()
    target_network.load_state_dict(agent.state_dict())
    agent.to(device)
    target_network.to(device)
    target_network.eval()

    optimizer = optim.Adam(agent.parameters(), lr=config["learning_rate"])
    loss_function = nn.SmoothL1Loss()
    memory = ReplayBuffer(config["replay_capacity"])
    batch_size = config["batch_size"]
    gamma = config["gamma"]
    epsilon = config["epsilon_start"]

    def train_step():
        if len(memory) < batch_size:
            return

        batch = memory.sample(batch_size)

        loss = update_dqn(agent, target_network, optimizer, loss_function, batch,
                          gamma=gamma, device=device)
        if on_loss is not None:
            on_loss(loss)

    episode = 0
    steps = 0
    updates = 0
    while max_episodes is None or episode < max_episodes:
        state, _ = env.reset(seed=seed if episode == 0 else None)
        episode += 1
        total_reward = 0.0
        for length in range(1, config["episode_limit"] + 1):
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    observation = torch.as_tensor(state, dtype=torch.float32, device=device)
                    action = agent(observation).argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            mask_bootstrap = terminated or (truncated and config["mask_truncation"])
            memory.add(state, action, reward, next_state, mask_bootstrap)
            train_step()
            updates += len(memory) >= batch_size
            steps += 1
            state = next_state
            total_reward += reward
            budget_end = steps == max_steps
            episode_end = done or length == config["episode_limit"]
            if episode_end:
                if episode % config["target_sync_episodes"] == 0:
                    target_network.load_state_dict(agent.state_dict())
            if (episode_end or budget_end) and on_episode is not None:
                on_episode(episode, steps, total_reward, length, terminated,
                           truncated, not episode_end, epsilon, updates)
            if on_step is not None:
                on_step(steps, agent)
            if episode_end or budget_end:
                break
        if budget_end:
            break
        epsilon = max(config["epsilon_min"], epsilon * config["epsilon_decay_per_episode"])
    return agent


def main():
    parser = argparse.ArgumentParser(description="Train the legacy 500-episode DQN.")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    env = gym.make(BASELINE["environment"], enable_wind=BASELINE["enable_wind"])
    rewards = []

    def report(episode, steps, reward, length, terminated, truncated,
               partial, epsilon, updates):
        rewards.append(reward)
        if episode % 10 == 0:
            next_epsilon = max(BASELINE["epsilon_min"],
                               epsilon * BASELINE["epsilon_decay_per_episode"])
            print(f"Episode {episode}/500 | Reward: {reward:.1f} | "
                  f"Average: {np.mean(rewards[-10:]):.1f} | Epsilon: {next_epsilon:.3f}")

    try:
        agent = train(env, max_episodes=500, on_episode=report, device=args.device)
        torch.save({name: value.cpu() for name, value in agent.state_dict().items()},
                   "lunarlander_dqn.pth")
    finally:
        env.close()
    print("Training abgeschlossen! Modell gespeichert.")


if __name__ == "__main__":
    main()
