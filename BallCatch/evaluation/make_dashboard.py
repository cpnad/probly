"""Replication dashboard: self-contained offline HTML. Presentation only (not part of the analysis).

Usage: python BallCatch/evaluation/make_dashboard.py ROOT   (reads ROOT/results.json, writes ROOT/dashboard.html)

Reuses the first result's chart helpers unchanged (``dashboard_layout.py``); every number comes from
results.json, plus the first result's H2 (results/01_ucb_exploration_first_result/results.json) for
the side-by-side replication panel.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRST_RESULT = HERE.parent / "results/01_ucb_exploration_first_result/results.json"
sys.path.insert(0, str(HERE))
import dashboard_layout as d3  # noqa: E402


def tile(key: str, ci: dict, detail: str) -> str:
    return (f'<div class="tile"><div class="k">{d3.esc(key)}</div><div class="v">{ci["mean"]:+.2f} pp</div>'
            f'<div class="d">{d3.esc(detail)}</div></div>')


def main(root: Path) -> None:
    res = json.loads((root / "results.json").read_text())
    s3 = json.loads(FIRST_RESULT.read_text())["primary"]["H2"]
    h2, runs = res["primary"]["H2"], res["per_run"]
    tiles = [
        tile("Replication H2 · C − B · overall test catch", h2, f"95% CI [{h2['lo']:+.2f}, {h2['hi']:+.2f}] · {h2['verdict']}"),
        tile("Step 3 H2 (shared learner) · C − B", s3, f"97.5% CI [{s3['lo']:+.2f}, {s3['hi']:+.2f}] · {s3['verdict']}"),
    ]
    for name in ("C-A", "C-D", "B-A"):
        ci = res["secondary"][name]["overall"]
        tiles.append(tile(f"{name.replace('-', ' − ')} · secondary", ci, f"95% CI [{ci['lo']:+.2f}, {ci['hi']:+.2f}] · descriptive"))
    body = [
        '<div class="viz-root">',
        "<h1>BallCatch360 · Own implementation on core Probly: replication of Step 3</h1>",
        ('<p class="sub">Independent code (ballcatch360/own, no shared learner). 10 paired seeds per arm, 150k transitions, '
         "final model only. Fresh test set: 2,000 throws (1,000 ID + 1,000 OOD) never used before, greedy on mean Q. "
         "All intervals are 95% paired t (df 9).</p>"),
        f'<div class="tiles">{"".join(tiles)}</div>',
        "<h2>Test catch rate per seed</h2>",
        '<p class="sub">Dots: one seed each. Bar: arm mean with 95% t interval over seeds (descriptive).</p>',
        '<div class="grid3">' + d3.dot_plot(runs, "overall", "Overall (ID + OOD)") + d3.dot_plot(runs, "ID", "ID (nominal + familiar)")
        + d3.dot_plot(runs, "OOD", "OOD (unseen physics)") + "</div>",
        "<h2>Paired differences (overall test catch rate)</h2>",
        '<div class="grid3">' + d3.diff_plot(h2, "H2 · C − B (UCB vs ε-greedy) · primary", "95% CI")
        + d3.diff_plot(res["secondary"]["C-A"]["overall"], "C − A (UCB ensemble vs DQN)", "95% CI")
        + d3.diff_plot(res["secondary"]["C-D"]["overall"], "C − D (UCB vs greedy, both no ε)", "95% CI")
        + d3.diff_plot(res["secondary"]["B-A"]["overall"], "B − A (ensemble vs DQN, both ε)", "95% CI") + "</div>",
        "<h2>Learning curves (dev-200)</h2>", d3.curves(res),
        "<h2>Compute</h2>", d3.compute(res),
        '<p class="note">All 40 runs ran strictly one at a time (1 thread, nice 10) on one laptop, so wall clock is close to CPU time.</p>',
        "</div>",
    ]
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>BallCatch360 own-implementation replication</title><style>{d3.CSS}</style></head><body>{''.join(body)}</body></html>")
    (root / "dashboard.html").write_text(page)
    print(root / "dashboard.html", len(page), "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
