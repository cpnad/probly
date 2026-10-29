"""Catch-rate reporting shared by every arm (foundation audit fix 4).

Each evaluated episode is a dict with at least ``split`` (e.g. "ID" or "OOD"), ``caught`` and
``margin`` (the scenario's privileged margin in seconds). Reported per split: the overall catch rate
and the catch rate on feasible throws (margin >= 0). Infeasible throws stay in the overall rate.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def catch_summary(rows: Iterable[dict]) -> dict[str, dict]:
    """Per split and for all rows: n, catch rate, feasible n and feasible catch rate."""
    rows = list(rows)
    out = {}
    splits = sorted({r["split"] for r in rows})
    for split in [*splits, "all"]:
        sub = [r for r in rows if split in ("all", r["split"])]
        feasible = [r for r in sub if r["margin"] >= 0]
        out[split] = {
            "n": len(sub),
            "catch_rate": sum(r["caught"] for r in sub) / len(sub) if sub else math.nan,
            "n_feasible": len(feasible),
            "catch_rate_feasible": sum(r["caught"] for r in feasible) / len(feasible) if feasible else math.nan,
        }
    return out
