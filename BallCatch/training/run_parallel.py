"""Runtime-only launcher (added after the freeze): run the remaining main runs with N parallel workers.

Usage: caffeinate -i nice -n 10 env OMP_NUM_THREADS=1 python -B BallCatch/training/run_parallel.py ROOT --workers 4

Each worker is a separate process that calls ``run_replication.one_run`` (the frozen ``run.one_run``) (1 torch thread,
same seeds, same code path), so a run's result does not depend on how many run at once. The jobs
keep the pre-registered order (seed by seed, A B C D); finished runs (``done.json``) are skipped and
an interrupted run restarts from scratch. Crash rule as pre-registered: one rerun with the same seed.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_replication as run  # noqa: E402


def job(root: str, stage: str, arm: str, seed: int) -> str:
    import traceback

    import torch

    torch.set_num_threads(1)
    for attempt in (1, 2):
        try:
            run.one_run(Path(root), stage, arm, seed)
            return f"{arm} {seed} ok (attempt {attempt})"
        except Exception:
            run.say(Path(root), {"crash": f"{stage} {arm} {seed}", "attempt": attempt, "trace": traceback.format_exc()[-2000:]})
            if attempt == 2:
                raise
    return "unreachable"


def run_jobs(root: Path, jobs: list[tuple[str, int]], workers: int, stage: str = "main") -> None:
    run.say(root, {"parallel": True, "stage": stage, "workers": workers, "jobs": len(jobs)})
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(job, str(root), stage, arm, seed) for arm, seed in jobs]
        for f in as_completed(futures):
            print(f.result(), flush=True)
    run.say(root, {"parallel_done": True, "stage": stage})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run.check_freeze(a.root)
    spec = run.STAGES["main"]
    jobs = [(arm, seed) for seed in spec["seeds"] for arm in spec["arms"]
            if not (a.root / "main" / f"arm_{arm}_seed_{seed}" / "done.json").exists()]
    run_jobs(a.root, jobs, a.workers)


if __name__ == "__main__":
    main()
