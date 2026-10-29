"""Reproduction check: retrain one frozen run and compare the final weights' sha256.

Usage (from the repository root):
    OMP_NUM_THREADS=1 python -B BallCatch/training/reproduce_one_run.py OUT_DIR [--arm B] [--seed 630001]

Trains one run of the replication's main stage (150k transitions, 1 torch thread) with
``run_replication.one_run`` into OUT_DIR, then compares the sha256 of ``final_members.pt`` with the
frozen value in results/02_ucb_exploration_replication/final_weights_sha256.json.
Exit code 0 means bit-identical weights. Takes about 3 to 4 minutes on a laptop.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_replication as run  # noqa: E402

FROZEN = HERE.parent / "results/02_ucb_exploration_replication/final_weights_sha256.json"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--arm", default="B", choices=("A", "B", "C", "D"))
    p.add_argument("--seed", type=int, default=630001)
    a = p.parse_args()
    key = f"arm_{a.arm}_seed_{a.seed}"
    expected = json.loads(FROZEN.read_text())["final_members_sha256"][key]
    a.out.mkdir(parents=True, exist_ok=True)
    run.one_run(a.out, "main", a.arm, a.seed)
    got = json.loads((a.out / "main" / key / "log.json").read_text())["final_members_sha256"]
    print(json.dumps({"run": key, "expected": expected, "got": got, "identical": got == expected}, indent=1))
    sys.exit(0 if got == expected else 1)


if __name__ == "__main__":
    main()
