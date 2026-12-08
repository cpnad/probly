"""Matched-budget 3v3 DQN/probly experiments. One transition = one physical shot."""
import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from probly.method.ensemble import ensemble
from probly.representer import representer
from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
from train_three_vs_three import ShotEnv

ROOT = Path(__file__).resolve().parent
# Every algorithm uses the same 45 physical actions and unmodified reward.
ACTIONS = np.array([(a, v) for a in np.linspace(-1, 1, 9)
                    for v in np.linspace(-1, 1, 5)], dtype=np.float32)

def network():
    return nn.Sequential(nn.Linear(39, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Linear(64, len(ACTIONS)))

class Agent:
    def __init__(self, variant, seed):
        torch.manual_seed(seed)
        self.variant = variant
        self.k = 1 if variant == 'dqn' else 5
        self.model = ensemble(network(), num_members=self.k, reset_params=True)
        self.members = list(self.model)
        self.targets = [copy.deepcopy(m).eval() for m in self.members]
        self.optimizers = [torch.optim.Adam(m.parameters(), lr=3e-4) for m in self.members]

    def values(self, obs):
        with torch.no_grad():
            rep = representer(self.model).predict(torch.as_tensor(obs).float().reshape(1, -1))
            mean = rep.tensor.mean(dim=rep.sample_axis).reshape(-1)
            if self.k == 1:
                sigma = torch.zeros_like(mean)
            else:
                sigma = SecondOrderVarianceDecomposition(rep).epistemic.clamp(min=0).sqrt().reshape(-1)
        return mean.numpy(), sigma.numpy()

    def update(self, batch):
        s, a, r, ns, done, masks = map(np.array, zip(*batch))
        s, ns = torch.tensor(s).float(), torch.tensor(ns).float()
        a = torch.tensor(a).long()
        r, done, masks = torch.tensor(r).float(), torch.tensor(done).float(), torch.tensor(masks).float()
        losses = []
        for i, (member, target, opt) in enumerate(zip(self.members, self.targets, self.optimizers)):
            with torch.no_grad():
                y = r + (1-done) * target(ns).max(1).values  # gamma=1, three-shot horizon
            pred = member(s).gather(1, a[:, None]).squeeze(1)
            loss = (nn.functional.smooth_l1_loss(pred, y, reduction='none') * masks[:, i]).sum() / masks[:, i].sum().clamp(min=1)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(member.parameters(), 10)
            opt.step(); losses.append(loss.item())
        return float(np.mean(losses))

    def sync(self):
        for m, t in zip(self.members, self.targets):
            t.load_state_dict(m.state_dict())

    def save(self, path, config):
        torch.save(dict(variant=self.variant, members=[m.state_dict() for m in self.members],
                        actions=ACTIONS.tolist(), config=config), path)

def evaluate(agent, episodes, start_seed, tag):
    env = ShotEnv()
    rows = []
    try:
        for e in range(episodes):
            obs, _ = env.reset(seed=start_seed+e)
            done = False
            rng = np.random.default_rng(start_seed+e+900000)
            while not done:
                if agent is None:
                    a = int(rng.integers(len(ACTIONS)))
                else:
                    a = int(agent.values(obs)[0].argmax())
                obs, reward, done, _, info = env.step(ACTIONS[a])
            rows.append(dict(policy=tag, episode_seed=start_seed+e, reward=reward,
                             valid_shots=info['valid_shots'], reason=info['reason']))
    finally:
        env.close()
    return rows

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def train(args, variant, seed):
    rng = np.random.default_rng(seed)
    sampler = random.Random(seed)
    agent = Agent(variant, seed)
    run = args.output / f'{variant}_seed{seed}'
    run.mkdir(parents=True, exist_ok=True)
    buffer, curves, decisions = [], [], []
    env = ShotEnv()
    start = time.perf_counter()
    episode = 0
    obs, _ = env.reset(seed=seed*100000)
    try:
        for step in range(1, args.steps+1):
            epsilon = max(.1, 1 - .9*step/(args.steps*.6))
            mean, sigma = agent.values(obs)
            ucb = variant == 'ens_ucb' and step > args.steps*.3
            if ucb:
                a = int((mean+args.beta*sigma).argmax())
            elif rng.random() < epsilon:
                a = int(rng.integers(len(ACTIONS)))
            else:
                a = int(mean.argmax())
            if variant == 'ens_ucb':
                decisions.append(dict(step=step, ucb=int(ucb), action=a, greedy=int(mean.argmax()),
                    changed_by_ucb=int(ucb and a != mean.argmax()), q=float(mean[a]), sigma=float(sigma[a])))
            ns, reward, done, _, info = env.step(ACTIONS[a])
            mask = np.ones(1) if agent.k == 1 else (rng.random(agent.k) < .8).astype(float)
            buffer.append((obs.copy(), a, reward, ns.copy(), done, mask))
            if len(buffer) > 50000: buffer.pop(0)
            loss = agent.update(sampler.sample(buffer, 64)) if len(buffer) >= 64 else 0.
            if step % 100 == 0: agent.sync()
            obs = ns
            if done:
                episode += 1
                curves.append(dict(step=step, episode=episode, reward=reward, loss=loss,
                                   elapsed_seconds=time.perf_counter()-start))
                obs, _ = env.reset(seed=seed*100000+episode)
            if step % 300 == 0:
                print(f'{variant} seed={seed} step={step}/{args.steps} recent_reward={np.mean([r["reward"] for r in curves[-50:]]):.3f} seconds={time.perf_counter()-start:.1f}', flush=True)
    finally:
        env.close()
    config = dict(steps=args.steps, seed=seed, beta=args.beta, members=agent.k,
                  switch_fraction=.3, mask_probability=.8, gamma=1, target_interval=100,
                  batch_size=64, learning_rate=.0003, train_seconds=time.perf_counter()-start)
    agent.save(run/'model.pt', config)
    (run/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    if curves: write_csv(run/'training.csv', curves)
    if decisions: write_csv(run/'decisions.csv', decisions)
    rows = evaluate(agent, args.eval_episodes, 9000000, variant)
    for row in rows: row['train_seed'] = seed
    write_csv(run/'evaluation.csv', rows)
    print(f'EVAL {variant} seed={seed} mean={np.mean([r["reward"] for r in rows]):.3f}', flush=True)
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--seeds', type=int, nargs='+', default=[7, 17, 27])
    p.add_argument('--variants', nargs='+', choices=['dqn','ens_eps','ens_ucb'], default=['dqn','ens_eps','ens_ucb'])
    p.add_argument('--eval-episodes', type=int, default=30)
    p.add_argument('--beta', type=float, default=1.)
    p.add_argument('--output', type=Path, default=ROOT/'results')
    args = p.parse_args()
    if args.steps < 3 or args.eval_episodes < 1: p.error('steps >= 3, eval-episodes >= 1 required')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for variant in args.variants: rows.extend(train(args, variant, seed))
    baseline = evaluate(None, args.eval_episodes, 9000000, 'random')
    for row in baseline: row['train_seed'] = -1
    rows.extend(baseline)
    write_csv(args.output/'evaluation_all.csv', rows)
    summary = {}
    for variant in args.variants+['random']:
        rewards = np.array([r['reward'] for r in rows if r['policy']==variant])
        summary[variant] = dict(mean=float(rewards.mean()), win_rate=float((rewards>0).mean()), n=len(rewards))
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == '__main__': main()
