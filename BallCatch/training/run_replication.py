"""Replication driver: sequential, resumable training and testing of the four agent variants.

Usage (from the repository root, quiet settings):
    OMP_NUM_THREADS=1 python -B BallCatch/training/run_replication.py STAGE ROOT

Stages:
    smoke   A, B, C, D x seed 630201, 30k transitions, dev-200 every 5k.
    parity  A, B, C x seeds 630101-630103, 150k transitions, dev-200 every 15k.
    main    A, B, C, D x seeds 630001-630010, 150k transitions, dev-200 every 15k (after the freeze).
    test    greedy evaluation of the 40 main final models on the frozen test throws (refuses unless
            ROOT/prereg holds the pre-registration with its matching hash and the CONFIRMED marker).

The algorithm lives in ``ucb_ensemble_agent`` (core Probly only). This driver wires in the environment
(``setup/training_environment.py``: pool stream, dev throws, greedy evaluation). Runs are strictly
sequential in this one process. A run with ``done.json`` is skipped; an unfinished run directory is
moved aside and the run restarts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

BALLCATCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BALLCATCH))
from setup.training_environment import (  # noqa: E402
    CURVE_MANIFESTS,
    PoolStreamEnv,
    catch_summary,
    evaluate,
    load_dev,
    load_pool,
    make_env,
    q_stats,
)

from ucb_ensemble_agent.agent_variants import ARMS  # noqa: E402
from ucb_ensemble_agent.training_loop import TrainLog, train  # noqa: E402

torch.set_num_threads(1)
GEOMETRY = "fixed"  # cup wrist fromto .040, as in Step 3
STAGES = {
    "smoke": {"arms": "ABCD", "seeds": (630201,), "steps": 30_000, "every": 5_000},
    "parity": {"arms": "ABC", "seeds": (630101, 630102, 630103), "steps": 150_000, "every": 15_000},
    "main": {"arms": "ABCD", "seeds": tuple(range(630001, 630011)), "steps": 150_000, "every": 15_000},
}


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def say(root: Path, msg: dict) -> None:
    line = json.dumps({"utc": utc(), **msg})
    print(line, flush=True)
    with (root / "progress.log").open("a") as f:
        f.write(line + "\n")


def dev_evaluator(scenarios: list[dict]):
    env = make_env(GEOMETRY)

    def run(members) -> dict:
        with torch.no_grad():
            rows, q = evaluate(list(members), scenarios, env)
        return {"summary": catch_summary(rows), "q_eval_states": q_stats(q)}

    return run


def one_run(root: Path, stage: str, arm: str, seed: int) -> None:
    spec = STAGES[stage]
    out = root / stage / f"arm_{arm}_seed_{seed}"
    if (out / "done.json").exists():
        say(root, {"skip": f"{stage} {arm} {seed}"})
        return
    if out.exists():
        shutil.move(str(out), str(out.with_name(out.name + f"_interrupted_{int(time.time())}")))
    out.mkdir(parents=True)
    releases, _ = load_pool()
    env = PoolStreamEnv(releases, key=seed, base=seed * 100_000, cup_geometry=GEOMETRY)
    started = utc()

    def checkpoint(log: TrainLog, agent) -> None:
        point = log.curve[-1]
        atomic_json(out / "log.json", {"stage": stage, "started_utc": started, **log.__dict__})
        say(root, {"stage": stage, "arm": arm, "seed": seed, "step": point["step"],
                   "dev200": point["eval"]["summary"]["all"]["catch_rate"],
                   "maxQ": round(max(point["eval"]["q_eval_states"]["max"], point["q_replay_states"]["max"]), 2),
                   "wall": round(point["wall_seconds"])})

    t0, cpu0 = time.perf_counter(), time.process_time()
    agent, log = train(ARMS[arm], seed, env, spec["steps"], spec["every"], dev_evaluator(load_dev(CURVE_MANIFESTS)),
                       on_checkpoint=checkpoint)
    torch.save(agent.members.state_dict(), out / "final_members.pt")
    record = {"stage": stage, "started_utc": started, "finished_utc": utc(), **log.__dict__,
              "wall_seconds": time.perf_counter() - t0, "cpu_seconds": time.process_time() - cpu0,
              "updates": agent.updates, "target_syncs": agent.target_syncs,
              "final_members_sha256": hashlib.sha256((out / "final_members.pt").read_bytes()).hexdigest()}
    atomic_json(out / "log.json", record)
    atomic_json(out / "done.json", {"finished_utc": record["finished_utc"]})
    say(root, {"done": f"{stage} {arm} {seed}", "wall": round(record["wall_seconds"])})


def run_stage(root: Path, stage: str) -> None:
    spec = STAGES[stage]
    jobs = [(arm, seed) for seed in spec["seeds"] for arm in spec["arms"]]  # seed by seed: partial results stay paired
    say(root, {"stage": stage, "jobs": len(jobs), "omp": os.environ.get("OMP_NUM_THREADS"),
               "torch_threads": torch.get_num_threads(), "nice": os.nice(0)})
    for arm, seed in jobs:
        for attempt in (1, 2):  # crash rule: rerun the same seed once after a software error
            try:
                one_run(root, stage, arm, seed)
                break
            except Exception:
                say(root, {"crash": f"{stage} {arm} {seed}", "attempt": attempt, "trace": traceback.format_exc()[-2000:]})
                if attempt == 2:
                    raise
    say(root, {"stage_done": stage})


# ------------------------------------------------------------------------------------------- test


def check_freeze(root: Path) -> dict:
    """Refuse unless the pre-registration hash matches and the user's confirmation marker exists."""
    prereg = root / "prereg"
    text = (prereg / "preregistration.md").read_bytes()
    if hashlib.sha256(text).hexdigest() != (prereg / "preregistration.sha256").read_text().split()[0]:
        raise SystemExit("preregistration.md does not match its recorded hash")
    if not (prereg / "CONFIRMED").exists():
        raise SystemExit("pre-registration not confirmed by the user: no CONFIRMED marker")
    meta = json.loads((prereg / "test_throws_meta.json").read_text())
    if hashlib.sha256((prereg / "test_throws.json").read_bytes()).hexdigest() != meta["sha256"]:
        raise SystemExit("test set changed since the freeze")
    return meta


def run_test(root: Path) -> None:
    check_freeze(root)
    scenarios = json.loads((root / "prereg" / "test_throws.json").read_text())
    env = make_env(GEOMETRY)
    out = root / "test"
    out.mkdir(exist_ok=True)
    spec = STAGES["main"]
    say(root, {"stage": "test", "started": True})
    for seed in spec["seeds"]:
        for arm in spec["arms"]:
            path = out / f"arm_{arm}_seed_{seed}.json"
            if path.exists():
                continue
            run_dir = root / "main" / f"arm_{arm}_seed_{seed}"
            log = json.loads((run_dir / "log.json").read_text())
            if hashlib.sha256((run_dir / "final_members.pt").read_bytes()).hexdigest() != log["final_members_sha256"]:
                raise SystemExit(f"final model of {arm} {seed} changed")
            from ucb_ensemble_agent.agent_variants import build_members

            members = build_members(ARMS[arm], seed)
            members.load_state_dict(torch.load(run_dir / "final_members.pt", weights_only=True))
            started, t0 = utc(), time.perf_counter()
            with torch.no_grad():
                rows, _ = evaluate(list(members), scenarios, env)
            for row, sc in zip(rows, scenarios, strict=True):
                row["physics_group"] = sc["physics_group"]
            atomic_json(path, {"arm": arm, "seed": seed, "started_utc": started, "seconds": time.perf_counter() - t0,
                               "rows": rows})
            say(root, {"tested": f"{arm} {seed}", "overall": round(float(np.mean([r["caught"] for r in rows])), 4)})
    say(root, {"stage": "test", "done": True})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=(*STAGES, "test"))
    p.add_argument("root", type=Path)
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    if a.stage == "test":
        run_test(a.root)
    else:
        if a.stage == "main":
            check_freeze(a.root)
        run_stage(a.root, a.stage)


if __name__ == "__main__":
    main()
