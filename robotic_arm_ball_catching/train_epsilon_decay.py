"""Train the independent decaying scenario epsilon-greedy ensemble."""

from __future__ import annotations

import argparse
import fcntl

from scenario_selection.selection import ROOT, DQNEnsemble, paths, torch
from train import train_member
from train_epsilon import evaluate_stage, initialize

GROUP = "epsilon_decay_selection"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    out = ROOT / ("outputs/epsilon_decay_selection_pilot" if args.pilot else "outputs/epsilon_decay_selection")
    size, stages, n = (800, 2, 2) if args.pilot else (50000, 15, 100)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        pool = initialize(out, size, stages, None, n, group=GROUP)
        evaluate_stage(out, 0, n, group=GROUP)
        for stage in range(stages):
            ensemble = DQNEnsemble.from_checkpoints(paths(GROUP, stage * size, out))
            for member in range(3):
                train_member(out, GROUP, member, stage, size, pool, ensemble)
            evaluate_stage(out, (stage + 1) * size, n, group=GROUP)
    print("Training and evaluation complete", flush=True)


if __name__ == "__main__":
    main()
