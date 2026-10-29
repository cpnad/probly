"""Copy of the first result's (Step 3) analysis script; only this docstring line and the usage path are new.

Step 3 analysis, exactly as pre-registered. Usage: python BallCatch/evaluation/verdict_rules.py RUN_ROOT

Reads RUN_ROOT/runs/arm_{X}_seed_{S}/log.json and RUN_ROOT/test/arm_{X}_seed_{S}.json, writes
RUN_ROOT/results.json and RUN_ROOT/test_rows.parquet.

Primary: per seed, the overall test catch rate (2,000 scenarios, ID + OOD pooled) of the 150k model.
H1 = B - A and H2 = C - B: mean paired difference over seeds in percentage points, paired t interval
with df = n - 1 at 97.5% (Bonferroni over two primaries). Verdict rules in the order listed; the
first rule that holds is the verdict. Secondary: 95% paired t intervals, unadjusted.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("A", "B", "C", "D")
SEEDS = tuple(range(620001, 620011))
PRIMARY = {"H1": ("B", "A"), "H2": ("C", "B")}
SECONDARY = {"C-D": ("C", "D"), "D-B": ("D", "B"), "C-A": ("C", "A"), "D-A": ("D", "A")}
MIN_USEFUL_PP = 2.0
# two-sided t quantiles for df = 9 (verified by numerical integration of the t density)
T_975 = {9: 2.262157162740992}
T_9875 = {9: 2.685010846}


def t_quantile(level: float, df: int) -> float:
    table = T_9875 if level == 0.975 else T_975
    if df in table:
        return table[df]
    msg = f"no t quantile tabulated for df={df}; pre-registered design has df=9"
    raise ValueError(msg)


def paired(diffs: list[float], level: float) -> dict:
    d = np.asarray(diffs, float)
    n = len(d)
    half = t_quantile(level, n - 1) * d.std(ddof=1) / math.sqrt(n)
    return {"n": n, "mean": float(d.mean()), "lo": float(d.mean() - half), "hi": float(d.mean() + half),
            "level": level, "per_seed": d.tolist()}


def verdict(ci: dict) -> str:
    est, lo, hi = ci["mean"], ci["lo"], ci["hi"]
    if lo > 0 and est >= MIN_USEFUL_PP:
        return "SUPPORTED"
    if lo > 0 and est < MIN_USEFUL_PP:
        return "POSITIVE, BELOW USEFUL"
    if hi < 0:
        return "HARMFUL"
    if hi < MIN_USEFUL_PP:
        return "NO USEFUL GAIN"
    return "INSUFFICIENT EVIDENCE"


def run_metrics(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_run, rows = [], []
    for arm in ARMS:
        for seed in SEEDS:
            log_file = root / "runs" / f"arm_{arm}_seed_{seed}" / "log.json"
            test_file = root / "test" / f"arm_{arm}_seed_{seed}.json"
            if not (log_file.exists() and test_file.exists()):
                continue
            log = json.loads(log_file.read_text())
            test = json.loads(test_file.read_text())
            t = pd.DataFrame(test["rows"])
            rows.append(t)
            feas = t[t.margin >= 0]
            curve = [c["eval"]["all"]["catch_rate"] for c in log["curve"]]
            per_run.append({
                "arm": arm, "seed": seed,
                "overall": 100 * t.caught.mean(),
                "ID": 100 * t[t.split == "ID"].caught.mean(),
                "OOD": 100 * t[t.split == "OOD"].caught.mean(),
                "feasible_overall": 100 * feas.caught.mean(),
                "feasible_ID": 100 * feas[feas.split == "ID"].caught.mean(),
                "feasible_OOD": 100 * feas[feas.split == "OOD"].caught.mean(),
                "curve_area": 100 * float(np.mean(curve)),  # mean dev-200 catch over the 10 checkpoints
                "late_slope": 100 * (float(np.mean(curve[-2:])) - float(np.mean(curve[-4:-2]))),
                "dev200_final": 100 * curve[-1],
                "train_wall_s": log["train_seconds"], "train_cpu_s": log["train_cpu_seconds"],
                "dev_eval_s": log["eval_seconds"], "test_eval_s": test["seconds"],
                "max_q": log["max_q_overall"], "any_nan": log["any_nan"],
                "below_50": bool(t.caught.mean() < 0.5),
                "test_started_utc": test["started_utc"],
            })
    return pd.DataFrame(per_run), pd.concat(rows, ignore_index=True)


def compare(runs: pd.DataFrame, a: str, b: str, metric: str, level: float) -> dict:
    x = runs[runs.arm == a].set_index("seed")[metric]
    y = runs[runs.arm == b].set_index("seed")[metric]
    seeds = sorted(set(x.index) & set(y.index))
    return {**paired([x[s] - y[s] for s in seeds], level), "seeds": seeds}


def main(root: Path) -> None:
    runs, rows = run_metrics(root)
    rows.to_parquet(root / "test_rows.parquet", index=False)
    res = {"primary": {}, "secondary": {}, "per_arm": {}, "per_run": runs.to_dict(orient="records")}
    for name, (a, b) in PRIMARY.items():
        ci = compare(runs, a, b, "overall", 0.975)
        res["primary"][name] = {"comparison": f"{a} - {b}", **ci, "verdict": verdict(ci),
                                "split": {m: compare(runs, a, b, m, 0.95) for m in ("ID", "OOD", "feasible_overall", "curve_area")}}
    for name, (a, b) in SECONDARY.items():
        res["secondary"][name] = {m: compare(runs, a, b, m, 0.95)
                                  for m in ("overall", "ID", "OOD", "feasible_overall", "feasible_ID", "feasible_OOD", "curve_area")}
    for arm in ARMS:
        r = runs[runs.arm == arm]
        res["per_arm"][arm] = {
            "n_runs": len(r),
            **{m: float(r[m].mean()) for m in ("overall", "ID", "OOD", "feasible_overall", "feasible_ID", "feasible_OOD",
                                                "curve_area", "dev200_final", "train_wall_s", "train_cpu_s", "test_eval_s", "max_q")},
            "late_slope": {**paired(r.late_slope.tolist(), 0.95)},
            "runs_below_50": int(r.below_50.sum()),
            "runs_with_nan": int(r.any_nan.sum()),
            "curve_mean": np.mean([[c["eval"]["all"]["catch_rate"] for c in json.loads((root / "runs" / f"arm_{arm}_seed_{s}" / "log.json").read_text())["curve"]]
                                   for s in r.seed], axis=0).tolist(),
        }
    res["test_started_utc_first"] = min(runs.test_started_utc)
    (root / "results.json").write_text(json.dumps(res, indent=1))
    for name, p in res["primary"].items():
        print(name, p["comparison"], f"{p['mean']:+.2f} pp [{p['lo']:+.2f}, {p['hi']:+.2f}]", p["verdict"])
    for name, s in res["secondary"].items():
        o = s["overall"]
        print(name, f"{o['mean']:+.2f} pp [{o['lo']:+.2f}, {o['hi']:+.2f}]")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
