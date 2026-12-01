"""DQN-Varianten für bsuite Deep Sea.

Ursprünglicher Versuch (Proof of Concept). Der Hauptagent ist jetzt `agents.py`, mit dem die
Ergebnisse in `results/agents/` nachgerechnet wurden. Diese Datei bleibt für die Heatmaps von
Besuchen und sigma (`compare.py`) und damit die ersten Ergebnisse in `results/poc/` nachvollziehbar sind.

Varianten (alle mit gleichem Budget: gleiche Episoden, ein Trainingsschritt pro Umgebungsschritt):

    dqn_eps     einzelnes Q-Netz, epsilon-greedy (Referenz)
    ens_eps     probly-Ensemble (K Mitglieder), Bootstrap-Masken, eigenes Target pro Mitglied,
                Aktionen epsilon-greedy auf dem Mittelwert Q̄
    ens_ucb     wie ens_eps, aber Aktionen per UCB: argmax(Q̄ + beta * sigma), kein Zufall
    ens_switch  wie ens_eps bis Episode `switch_episode`, danach UCB
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from bsuite.environments.deep_sea import DeepSea

from qensemble import QEnsemble

VARIANTS = ("dqn_eps", "ens_eps", "ens_ucb", "ens_switch")
MAPPING_SEED = 42  # immer gleich lassen, sonst liegt "rechts" woanders


@dataclass
class Config:
    size: int = 10
    episodes: int = 1000
    num_members: int = 5  # K
    mask_prob: float = 0.5  # Wahrscheinlichkeit, dass ein Mitglied eine Transition sieht
    beta: float = 2.0  # UCB-Gewicht für sigma
    switch_episode: int = 300  # ens_switch: ab hier UCB
    eps_start: float = 1.0
    eps_end: float = 0.1
    eps_decay_episodes: int = 300
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50_000
    hidden: int = 64
    target_update_steps: int = 250
    eval_every: int = 10  # alle n Episoden eine Episode ohne Zufall spielen


@dataclass
class Result:
    variant: str
    seed: int
    size: int
    eval_episodes: list[int] = field(default_factory=list)
    eval_returns: list[float] = field(default_factory=list)
    hit_episodes: list[int] = field(default_factory=list)  # Episoden mit Belohnung +1
    visits: np.ndarray | None = None  # (size, size) Besuche während des Trainings
    sigma: np.ndarray | None = None  # (size, size) sigma nach dem Training, NaN = unerreichbar
    final_return: float = 0.0

    @property
    def first_hit(self) -> int | None:
        return self.hit_episodes[0] if self.hit_episodes else None


def epsilon(cfg: Config, episode: int) -> float:
    frac = min(1.0, episode / cfg.eps_decay_episodes)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def uses_ucb(variant: str, cfg: Config, episode: int) -> bool:
    return variant == "ens_ucb" or (variant == "ens_switch" and episode >= cfg.switch_episode)


def to_x(ts) -> torch.Tensor:
    return torch.as_tensor(ts.observation).flatten()


def state_of(ts) -> tuple[int, int] | None:
    """(Zeile, Spalte) aus der One-hot-Beobachtung; None am Episodenende."""
    idx = np.flatnonzero(ts.observation)
    if idx.size == 0:
        return None
    return divmod(int(idx[0]), ts.observation.shape[1])


def sigma_grid(q_net: QEnsemble, size: int) -> np.ndarray:
    """Mittlere Standardabweichung über die Mitglieder je Zustand (gemittelt über Aktionen)."""
    grid = np.full((size, size), np.nan)
    if len(q_net.members) == 1:
        return grid
    states = [(r, c) for r in range(size) for c in range(r + 1)]  # nur erreichbare: Spalte <= Zeile
    x = torch.zeros(len(states), size * size)
    for i, (r, c) in enumerate(states):
        x[i, r * size + c] = 1.0
    with torch.no_grad():
        sig = q_net.mean_and_sigma(x)[1].mean(dim=1)  # (B,)
    for (r, c), s in zip(states, sig.tolist()):
        grid[r, c] = s
    return grid


def train(variant: str, seed: int, cfg: Config) -> Result:
    if variant not in VARIANTS:
        raise ValueError(f"Unbekannte Variante {variant!r}, erlaubt: {VARIANTS}")
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = DeepSea(size=cfg.size, deterministic=True, randomize_actions=True, mapping_seed=MAPPING_SEED)
    n_obs, n_actions = cfg.size * cfg.size, env.action_spec().num_values
    k = 1 if variant == "dqn_eps" else cfg.num_members

    q_net = QEnsemble(n_obs, n_actions, k, cfg.hidden)
    target_net = q_net.copy()
    optimizer = torch.optim.Adam(q_net.parameters(), lr=cfg.lr)
    buffer: deque = deque(maxlen=cfg.buffer_size)
    result = Result(variant, seed, cfg.size, visits=np.zeros((cfg.size, cfg.size)))
    steps = 0

    def act(x: torch.Tensor, episode: int) -> int:
        if uses_ucb(variant, cfg, episode):
            with torch.no_grad():
                q_mean, sigma = q_net.mean_and_sigma(x.unsqueeze(0))  # je (1, A)
            score = q_mean[0] + cfg.beta * sigma[0]  # UCB: Q̄ + beta * sigma
            return int(score.argmax())
        if random.random() < epsilon(cfg, episode):
            return random.randrange(n_actions)
        with torch.no_grad():
            return int(q_net(x.unsqueeze(0))[:, 0].mean(0).argmax())

    def train_step() -> None:
        s, a, r, s2, done, mask = zip(*random.sample(buffer, cfg.batch_size))
        s, s2, mask = torch.stack(s), torch.stack(s2), torch.stack(mask).T  # mask: (K, B)
        a = torch.tensor(a)
        r = torch.tensor(r, dtype=torch.float32)
        done = torch.tensor(done, dtype=torch.float32)

        q = q_net(s)  # (K, B, A)
        q = q.gather(2, a.view(1, -1, 1).expand(k, -1, 1)).squeeze(2)  # (K, B)
        with torch.no_grad():
            # eigenes Target pro Mitglied: Mitglied k nutzt nur sein eigenes Target-Netz
            target = r + cfg.gamma * (1 - done) * target_net(s2).max(dim=2).values  # (K, B)
        loss = (mask * (q - target) ** 2).sum() / mask.sum().clamp(min=1)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    for episode in range(cfg.episodes):
        ts = env.reset()
        while not ts.last():
            result.visits[state_of(ts)] += 1
            x = to_x(ts)
            action = act(x, episode)
            ts = env.step(action)
            if ts.reward > 0.5 and (not result.hit_episodes or result.hit_episodes[-1] != episode):
                result.hit_episodes.append(episode)
            # Bootstrap-Maske: welches Mitglied darf aus dieser Transition lernen
            mask = (torch.rand(k) < cfg.mask_prob).float() if k > 1 else torch.ones(1)
            buffer.append((x, action, ts.reward, to_x(ts), ts.last(), mask))
            steps += 1
            if len(buffer) >= cfg.batch_size:
                train_step()
            if steps % cfg.target_update_steps == 0:
                target_net.load_from(q_net)

        if (episode + 1) % cfg.eval_every == 0 or episode + 1 == cfg.episodes:
            result.eval_episodes.append(episode + 1)
            result.eval_returns.append(greedy_return(env, q_net))

    result.final_return = result.eval_returns[-1] if result.eval_returns else greedy_return(env, q_net)
    result.sigma = sigma_grid(q_net, cfg.size)
    return result


def greedy_return(env: DeepSea, q_net: QEnsemble) -> float:
    """Eine Episode ohne Zufall mit argmax Q̄ spielen."""
    ts, total = env.reset(), 0.0
    while not ts.last():
        with torch.no_grad():
            ts = env.step(int(q_net(to_x(ts).unsqueeze(0))[:, 0].mean(0).argmax()))
        total += ts.reward
    return total
