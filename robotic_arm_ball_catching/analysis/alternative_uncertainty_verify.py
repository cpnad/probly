"""Verify cached pilot traces and comparison measure semantics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis.alternative_uncertainty import GROUPS, paths, verify
from scenario_selection.selection import DQNEnsemble, RandomizedBallCatch, reset


def main(out):
    cfg = json.loads((out / 'config.json').read_text())
    data = np.load(out / 'raw.npz')
    torch.set_num_threads(1)
    env = RandomizedBallCatch()
    count = 0
    for gi, group in enumerate(GROUPS):
        model = DQNEnsemble.from_checkpoints(paths(group))
        for batch in sorted({0, cfg['batches'] - 1}):
            for candidate in (0, 7):
                spec = cfg['batches_manifest'][batch][candidate]
                obs = reset(env, spec)
                trace = []
                for _ in range(16):
                    q = model.q_values(obs).numpy()
                    trace.append(q)
                    obs, _, terminated, truncated, _ = env.step(int(q.mean(axis=0).argmax()))
                    if terminated or truncated:
                        break
                trace.append(model.q_values(obs).numpy())
                index = (gi * cfg['batches'] + batch) * 8 + candidate
                start, end = data['offsets'][index:index + 2]
                np.testing.assert_array_equal(np.stack(trace), data['q'][start:end])
                count += 1
    env.close()
    verify(data['q'].transpose(1, 0, 2))
    print(f'{count} deterministic traces and all cached observation scores verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    main(parser.parse_args().out)
