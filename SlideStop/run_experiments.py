"""Run independent PyBullet processes, then combine the completed results."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--workers", type=int, default=9)
    args = p.parse_args()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    def job(variant, seed):
        dest = results / f"batch_{variant}_{seed}"
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with (results / f"{variant}_{seed}.log").open("w", encoding="utf-8") as log:
            cmd = [
                sys.executable,
                str(ROOT / "train_probly.py"),
                "--steps",
                str(args.steps),
                "--seeds",
                str(seed),
                "--variants",
                variant,
                "--eval-episodes",
                str(args.eval_episodes),
                "--output",
                str(dest),
            ]
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        return variant, seed

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(job, v, s) for s in (7, 17, 27) for v in ("dqn", "ens_eps", "ens_ucb")]
        while futures:
            done, pending = concurrent.futures.wait(futures, timeout=30, return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                print("COMPLETED", f.result(), flush=True)
            futures = list(pending)
            if futures:
                print(f"{len(futures)} runs still active", flush=True)
    subprocess.run([sys.executable, str(ROOT / "report_results.py")], check=True)


if __name__ == "__main__":
    main()
