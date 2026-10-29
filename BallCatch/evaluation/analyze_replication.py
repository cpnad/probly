"""Pre-registered analysis of the replication. Usage: python BallCatch/evaluation/analyze_replication.py ROOT

ROOT needs main/arm_X_seed_S/log.json and test/arm_X_seed_S.json for all 40 runs (written by
training/run_replication.py). Statistics and verdict rules come unchanged from the first result's
analysis (``verdict_rules.py``: ``paired``,
``verdict``, ``t_quantile``). Primary: H2 = C - B, overall test catch rate (pp), 95% paired t, df 9.
Writes ROOT/results.json and ROOT/test_rows.parquet.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verdict_rules as step3  # noqa: E402

ARMS = ("A", "B", "C", "D")
SEEDS = tuple(range(630001, 630011))
PRIMARY = {"H2": ("C", "B")}
SECONDARY = {"C-A": ("C", "A"), "C-D": ("C", "D"), "B-A": ("B", "A")}
METRICS = ("overall", "ID", "OOD", "feasible_overall", "feasible_ID", "feasible_OOD", "curve_area")
LEVEL = 0.95


def run_metrics(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_run, all_rows = [], []
    for arm in ARMS:
        for seed in SEEDS:
            log_file = root / "main" / f"arm_{arm}_seed_{seed}" / "log.json"
            test_file = root / "test" / f"arm_{arm}_seed_{seed}.json"
            if not (log_file.exists() and test_file.exists()):
                continue
            log, test = json.loads(log_file.read_text()), json.loads(test_file.read_text())
            t = pd.DataFrame(test["rows"]).assign(arm=arm, seed=seed)
            all_rows.append(t)
            feas = t[t.margin >= 0]
            curve = [p["eval"]["summary"]["all"]["catch_rate"] for p in log["curve"]]
            max_q = max(max(p["eval"]["q_eval_states"]["max"], p["q_replay_states"]["max"]) for p in log["curve"])
            per_run.append({
                "arm": arm, "seed": seed,
                "overall": 100 * t.caught.mean(), "ID": 100 * t[t.split == "ID"].caught.mean(),
                "OOD": 100 * t[t.split == "OOD"].caught.mean(),
                "feasible_overall": 100 * feas.caught.mean(), "feasible_ID": 100 * feas[feas.split == "ID"].caught.mean(),
                "feasible_OOD": 100 * feas[feas.split == "OOD"].caught.mean(), "n_feasible": len(feas),
                "curve_area": 100 * float(np.mean(curve)), "dev200_final": 100 * curve[-1],
                "late_slope": 100 * (np.mean(curve[-2:]) - np.mean(curve[-4:-2])), "curve": curve,
                "max_q": max_q, "below_50": bool(t.caught.mean() < 0.5),
                "any_nonfinite": not all(p["params_finite"] and p["q_replay_states"]["finite"] for p in log["curve"]),
                "train_wall_s": log["wall_seconds"], "train_cpu_s": log["cpu_seconds"], "test_eval_s": test["seconds"],
                "test_started_utc": test["started_utc"], "updates": log["updates"], "target_syncs": log["target_syncs"],
            })
    return pd.DataFrame(per_run), pd.concat(all_rows, ignore_index=True)


def compare(runs: pd.DataFrame, a: str, b: str, metric: str) -> dict:
    wide = runs.pivot(index="seed", columns="arm", values=metric).dropna(subset=[a, b])
    return step3.paired((wide[a] - wide[b]).tolist(), LEVEL) | {"seeds": wide.index.tolist()}


def main(root: Path) -> None:
    runs, rows = run_metrics(root)
    rows.to_parquet(root / "test_rows.parquet", index=False)
    out = {"level": LEVEL, "min_useful_pp": step3.MIN_USEFUL_PP, "n_runs": len(runs), "primary": {}, "secondary": {}, "per_arm": {}}
    for name, (a, b) in PRIMARY.items():
        ci = compare(runs, a, b, "overall")
        out["primary"][name] = ci | {"comparison": f"{a} - {b}", "verdict": step3.verdict(ci),
                                     "split": {m: compare(runs, a, b, m) for m in METRICS if m != "overall"}}
        print(f"{name} {a} - {b} {ci['mean']:+.2f} pp [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {out['primary'][name]['verdict']}")
    for name, (a, b) in SECONDARY.items():
        out["secondary"][name] = {m: compare(runs, a, b, m) for m in METRICS}
        o = out["secondary"][name]["overall"]
        print(f"{name} {o['mean']:+.2f} pp [{o['lo']:+.2f}, {o['hi']:+.2f}]")
    for arm in ARMS:
        r = runs[runs.arm == arm]
        if r.empty:
            continue
        slope = r.late_slope.to_numpy()
        half = step3.t_quantile(LEVEL, len(slope) - 1) * slope.std(ddof=1) / np.sqrt(len(slope))
        lo, hi = float(slope.mean() - half), float(slope.mean() + half)
        out["per_arm"][arm] = {
            "n_runs": len(r), **{m: float(r[m].mean()) for m in (*METRICS, "dev200_final", "train_wall_s", "train_cpu_s", "test_eval_s")},
            "late_slope": {"mean": float(slope.mean()), "lo": lo, "hi": hi,
                           "reading": "flattened" if lo <= 0 <= hi else ("still rising" if lo > 0 else "declining")},
            "curve_mean": np.mean(np.stack(r.curve.to_list()), axis=0).tolist(),
            "max_q_max": float(r.max_q.max()), "runs_below_50": int(r.below_50.sum()), "runs_nonfinite": int(r.any_nonfinite.sum()),
        }
    out["per_run"] = runs.drop(columns=["curve"]).to_dict("records")
    out["curves"] = {f"{x.arm}_{x.seed}": x.curve for x in runs.itertuples()}
    out["test_started_utc_first"] = min(runs.test_started_utc) if len(runs) else None
    (root / "results.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
