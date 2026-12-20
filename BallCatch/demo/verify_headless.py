"""Headless check: run B and C on the 6 demo throws exactly as live_compare.py does (two separate
simulations stepped in lockstep), without rendering, and compare with expected_outcomes.json
(caught, steps and return of each arm in the replication's test stage).

From the repository root, with the BallCatch environment set up (see README.md):

    python BallCatch/demo/verify_headless.py

Writes verify_headless.json next to this file. Exit code 0 means all 12 outcomes match.
"""

from __future__ import annotations

import json
import sys

# Title the models as live_compare.py does, so the checked models are the displayed ones.
from demo_paths import ARMS
from demo_sim import HERE, Robot, expected_outcomes, load_throws


def main() -> int:
    throws = load_throws()
    robots = {arm: Robot(arm, title=ARMS[arm]["label"]) for arm in ("B", "C")}
    expected = {arm: expected_outcomes(arm) for arm in robots}
    report, all_match = [], True
    for t in throws:
        for robot in robots.values():
            robot.reset(t)
        while any(not r.done for r in robots.values()):  # lockstep: one decision each per tick
            for robot in robots.values():
                if not robot.done:
                    robot.step()
        entry = {k: t[k] for k in ("throw", "scenario", "physics_type", "physics_group", "kind")}
        for arm, robot in robots.items():
            got, ref = robot.result(), expected[arm][t["scenario"]]
            match = got["caught"] == ref["caught"] and got["steps"] == ref["steps"] and got["return"] == ref["return"]
            all_match &= match
            entry[arm] = {"demo": got, "expected": {k: ref[k] for k in ("caught", "steps", "return")}, "match": match}
        report.append(entry)

    (HERE / "verify_headless.json").write_text(json.dumps({"all_match": all_match, "throws": report}, indent=1) + "\n")
    word = {True: "caught", False: "missed"}
    print(f"{'#':>2}  {'scenario':<32} {'physics':<20} {'kind':<9} {'B demo/exp':<15} {'C demo/exp':<15} match")
    for e in report:
        phys = e["physics_type"] + (f" ({e['physics_group']})" if e["physics_group"] != e["physics_type"] else "")
        cells = [f"{word[e[a]['demo']['caught']]}/{word[e[a]['expected']['caught']]}" for a in ("B", "C")]
        steps = [f"{e[a]['demo']['steps']}/{e[a]['expected']['steps']}" for a in ("B", "C")]
        ok = "yes" if e["B"]["match"] and e["C"]["match"] else "NO"
        print(
            f"{e['throw']:>2}  {e['scenario']:<32} {phys:<20} {e['kind']:<9} {cells[0]:<15} {cells[1]:<15} {ok}"
            f"   steps B {steps[0]}, C {steps[1]}"
        )
    n_match = sum(e[a]["match"] for e in report for a in ("B", "C"))
    print(
        f"ALL MATCH: {n_match}/{2 * len(report)} outcomes (caught, steps and return bit-identical)"
        if all_match
        else f"MISMATCH: only {n_match}/{2 * len(report)} outcomes match"
    )
    return 0 if all_match else 1


if __name__ == "__main__":
    sys.exit(main())
