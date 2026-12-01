"""Trainiert den DQN auf Deep Sea mit mehreren Seeds und gibt eine Tabelle aus.

Beispiele:
    python seed_eval.py
    python seed_eval.py --sizes 5 10 20 --episodes 1000 --seeds 20
"""

from __future__ import annotations

import argparse
import copy
import random
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
from bsuite.environments.deep_sea import DeepSea

MAPPING_SEED = 42  # immer gleich lassen, sonst liegt "rechts" woanders


def to_x(ts):
    return torch.as_tensor(ts.observation).flatten()  # (size*size,)


def greedy_return(env, q_net):
    """Eine Episode ohne Zufall spielen und den Return zurückgeben."""
    ts, total = env.reset(), 0.0
    while not ts.last():
        with torch.no_grad():
            ts = env.step(int(q_net(to_x(ts)).argmax()))
        total += ts.reward
    return total


def train_dqn(size, episodes, seed):
    """Trainiert einen DQN mit epsilon-greedy. Gibt die Kennzahlen zurück."""
    torch.set_num_threads(1)  # mehrere Seeds laufen parallel
    random.seed(seed)
    torch.manual_seed(seed)

    env = DeepSea(size=size, deterministic=True, randomize_actions=True, mapping_seed=MAPPING_SEED)
    n_obs = size * size
    n_actions = env.action_spec().num_values

    q_net = nn.Sequential(nn.Linear(n_obs, 64), nn.ReLU(), nn.Linear(64, n_actions))
    target_net = copy.deepcopy(q_net)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=1e-3)
    buffer = deque(maxlen=50_000)
    gamma, batch_size = 0.99, 64
    steps = 0
    first_hit = None  # Episode, in der das Ziel zum ersten Mal erreicht wurde

    def train_step():
        s, a, r, s2, done = zip(*random.sample(buffer, batch_size))
        s, s2 = torch.stack(s), torch.stack(s2)
        a = torch.tensor(a)
        r = torch.tensor(r, dtype=torch.float32)
        done = torch.tensor(done, dtype=torch.float32)

        q = q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target = r + gamma * (1 - done) * target_net(s2).max(dim=1).values
        loss = nn.functional.mse_loss(q, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    start = time.perf_counter()
    for episode in range(episodes):
        eps = max(0.1, 1 - episode / 300)
        ts = env.reset()
        while not ts.last():
            x = to_x(ts)
            if random.random() < eps:
                action = random.randrange(n_actions)
            else:
                with torch.no_grad():
                    action = int(q_net(x).argmax())
            ts = env.step(action)
            if ts.reward > 0.5 and first_hit is None:
                first_hit = episode
            buffer.append((x, action, ts.reward, to_x(ts), ts.last()))
            steps += 1
            if len(buffer) >= batch_size:
                train_step()
            if steps % 250 == 0:
                target_net.load_state_dict(q_net.state_dict())

    return {
        "size": size,
        "seed": seed,
        "return": greedy_return(env, q_net),
        "first_hit": first_hit,
        "seconds": time.perf_counter() - start,
    }


def _run(job):
    return train_dqn(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=20, help="Anzahl Seeds (0 bis n-1)")
    parser.add_argument("--workers", type=int, default=None, help="parallele Prozesse (Standard: alle Kerne)")
    args = parser.parse_args()

    jobs = [(size, args.episodes, seed) for size in args.sizes for seed in range(args.seeds)]
    print(f"{len(jobs)} Läufe, {args.episodes} Episoden pro Lauf ...")

    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(_run, jobs))

    print()
    print(f"{'size':>4} | {'gelöst':>7} | {'Ziel gefunden':>13} | {'erster Treffer (Median)':>23} | {'Zeit/Lauf':>9}")
    print("-" * 70)
    for size in args.sizes:
        rs = [r for r in results if r["size"] == size]
        solved = sum(r["return"] > 0.98 for r in rs)
        hits = [r["first_hit"] for r in rs if r["first_hit"] is not None]
        median_hit = f"Episode {int(np.median(hits))}" if hits else "-"
        secs = np.mean([r["seconds"] for r in rs])
        print(
            f"{size:>4} | {solved:>3}/{len(rs):<3} | {len(hits):>6}/{len(rs):<6} | {median_hit:>23} | {secs:>8.1f}s"
        )
    print()
    print("gelöst = Return 0.99 ohne Zufall nach dem Training")
    print("Ziel gefunden = Belohnung +1 mindestens einmal während des Trainings erreicht")


if __name__ == "__main__":
    main()
