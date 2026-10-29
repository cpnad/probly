"""Copy of the first result's (Step 3) dashboard script; only this docstring line and the usage path are new.

Step 3 dashboard: self-contained offline HTML (inline SVG, no external assets). Presentation only.

Usage: python BallCatch/evaluation/dashboard_layout.py ROOT   (reads ROOT/results.json, writes ROOT/dashboard.html)

Every number shown comes from results.json (analyze.py); the only computation here is the per-arm
mean and its 95% t interval for the seed-level dot plots, which is labelled as descriptive.
"""

from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path

ARMS = ("A", "B", "C", "D")
ARM_NAME = {"A": "A · DQN", "B": "B · ensemble ε", "C": "C · ensemble UCB", "D": "D · ensemble greedy"}
SLOT = {"A": "--series-1", "B": "--series-2", "C": "--series-3", "D": "--series-4"}
T95_DF9 = 2.262157162740992

CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666666;
--grid:#e6e6e3;--axis:#b8b8b4;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;--ref:#8a8a86;
font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;background:var(--surface-1);color:var(--text-primary);
max-width:1120px;margin:0 auto;padding:24px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222221;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2e2e2c;--axis:#55554f;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--ref:#8a8a86}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222221;--text-primary:#efefef;--text-secondary:#9c9c9c;
--grid:#2e2e2c;--axis:#55554f;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--ref:#8a8a86}
body{margin:0;background:var(--surface-1)}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:28px 0 6px} p.sub{color:var(--text-secondary);margin:0 0 14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px}
.tile{background:var(--surface-2);border-radius:8px;padding:14px 16px}
.tile .k{color:var(--text-secondary);font-size:12px;letter-spacing:.01em}
.tile .v{font-size:26px;font-weight:600;margin:4px 0} .tile .d{color:var(--text-secondary);font-size:13px}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px}
.card{background:var(--surface-2);border-radius:8px;padding:12px}
.card h3{font-size:14px;margin:0 0 4px} svg{display:block;width:100%;height:auto}
svg text{fill:var(--text-secondary);font-size:11px} svg .lbl{fill:var(--text-primary);font-size:12px}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--text-primary);font-size:13px;margin:6px 0}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
details{margin:8px 0} summary{cursor:pointer;color:var(--text-secondary)}
table{border-collapse:collapse;font-size:12.5px;margin-top:6px} th,td{padding:3px 10px;text-align:right;border-bottom:1px solid var(--grid)}
th:first-child,td:first-child{text-align:left} th{color:var(--text-secondary);font-weight:500}
.note{color:var(--text-secondary);font-size:12.5px}
"""


def esc(s) -> str:
    return html.escape(str(s))


def mean_ci(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    h = T95_DF9 * sd / math.sqrt(n) if n == 10 else float("nan")
    return m, m - h, m + h


def scale(v, lo, hi, a, b):
    return a + (v - lo) / (hi - lo) * (b - a) if hi > lo else (a + b) / 2


def ticks(lo, hi, n=5):
    step = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(step)) if step > 0 else 1
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= step), default=mag)
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 6))
        t += step
    return out


def y_axis(lo, hi, top, bottom, left, right, fmt="{:g}"):
    parts = []
    for t in ticks(lo, hi):
        y = scale(t, lo, hi, bottom, top)
        parts.append(f'<line x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)"/>'
                     f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{fmt.format(t)}</text>')
    return "".join(parts)


def dot_plot(runs, metric, title):
    w, h, left, right, top, bottom = 340, 230, 44, 330, 12, 200
    vals = [r[metric] for r in runs]
    lo, hi = math.floor(min(vals) - 2), math.ceil(max(vals) + 2)
    svg = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">', y_axis(lo, hi, top, bottom, left, right)]
    rows = []
    for i, arm in enumerate(ARMS):
        cx = left + (i + 0.5) * (right - left) / 4
        xs = [r for r in runs if r["arm"] == arm]
        for j, r in enumerate(sorted(xs, key=lambda r: r["seed"])):
            jx = cx - 18 + 36 * j / max(1, len(xs) - 1)
            y = scale(r[metric], lo, hi, bottom, top)
            svg.append(f'<circle cx="{jx:.1f}" cy="{y:.1f}" r="4" fill="var({SLOT[arm]})" stroke="var(--surface-2)" stroke-width="2">'
                       f'<title>{esc(ARM_NAME[arm])} seed {r["seed"]}: {r[metric]:.2f}%</title></circle>')
        m, a, b = mean_ci([r[metric] for r in xs])
        ya, yb, ym = (scale(v, lo, hi, bottom, top) for v in (a, b, m))
        svg.append(f'<line x1="{cx + 26}" x2="{cx + 26}" y1="{ya:.1f}" y2="{yb:.1f}" stroke="var(--text-primary)" stroke-width="2"/>'
                   f'<line x1="{cx + 20}" x2="{cx + 32}" y1="{ym:.1f}" y2="{ym:.1f}" stroke="var(--text-primary)" stroke-width="2">'
                   f'<title>{esc(ARM_NAME[arm])} mean {m:.2f}% [95% CI {a:.2f}, {b:.2f}]</title></line>')
        svg.append(f'<text class="lbl" x="{cx}" y="{bottom + 18}" text-anchor="middle">{arm}</text>')
        rows.append(f"<tr><td>{esc(ARM_NAME[arm])}</td><td>{m:.2f}</td><td>{a:.2f}</td><td>{b:.2f}</td><td>{min(r[metric] for r in xs):.2f}</td><td>{max(r[metric] for r in xs):.2f}</td></tr>")
    svg.append("</svg>")
    table = ("<details><summary>Table</summary><table><tr><th>Arm</th><th>Mean %</th><th>95% lo</th><th>95% hi</th><th>Min</th><th>Max</th></tr>"
             + "".join(rows) + "</table></details>")
    return f'<div class="card"><h3>{esc(title)}</h3>{"".join(svg)}{table}</div>'


def diff_plot(ci, title, level_label):
    w, h, left, right, top, bottom = 340, 210, 40, 330, 12, 182
    d = ci["per_seed"]
    lo = math.floor(min([*d, ci["lo"], -1.0, 0]) - 1)
    hi = math.ceil(max([*d, ci["hi"], 3.0]) + 1)
    svg = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">', y_axis(lo, hi, top, bottom, left, right, "{:+g}")]
    for v, dash, name in ((0, "", "0"), (2.0, "4 3", "+2 pp (useful)")):
        y = scale(v, lo, hi, bottom, top)
        svg.append(f'<line x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--ref)" stroke-width="1.5" stroke-dasharray="{dash}"/>'
                   f'<text x="{right}" y="{y - 4:.1f}" text-anchor="end">{esc(name)}</text>')
    cx = (left + right) / 2
    for j, (s, v) in enumerate(zip(ci["seeds"], d, strict=True)):
        x = left + 30 + j * (cx - left - 40) / max(1, len(d) - 1)
        y = scale(v, lo, hi, bottom, top)
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="var(--series-1)" stroke="var(--surface-2)" stroke-width="2"><title>seed {s}: {v:+.2f} pp</title></circle>')
    ya, yb, ym = (scale(v, lo, hi, bottom, top) for v in (ci["lo"], ci["hi"], ci["mean"]))
    mx = cx + 70
    svg.append(f'<line x1="{mx}" x2="{mx}" y1="{ya:.1f}" y2="{yb:.1f}" stroke="var(--text-primary)" stroke-width="2"/>'
               f'<circle cx="{mx}" cy="{ym:.1f}" r="5" fill="var(--text-primary)"><title>mean {ci["mean"]:+.2f} pp [{level_label} {ci["lo"]:+.2f}, {ci["hi"]:+.2f}]</title></circle>'
               f'<text class="lbl" x="{mx + 10}" y="{ym + 4:.1f}">{ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}]</text>'
               f'<text x="{left + 30}" y="{bottom + 18}">per seed</text><text x="{mx - 14}" y="{bottom + 18}">mean, {esc(level_label)}</text>')
    svg.append("</svg>")
    rows = "".join(f"<tr><td>{s}</td><td>{v:+.2f}</td></tr>" for s, v in zip(ci["seeds"], d, strict=True))
    return (f'<div class="card"><h3>{esc(title)}</h3>{"".join(svg)}<details><summary>Table</summary><table><tr><th>Seed</th><th>Difference (pp)</th></tr>'
            f"{rows}</table></details></div>")


def curves(res):
    w, h, left, right, top, bottom = 1060, 300, 48, 960, 14, 268
    steps = [15 * (i + 1) for i in range(10)]
    allv = [v for a in ARMS for v in res["per_arm"][a]["curve_mean"]]
    lo, hi = max(0, math.floor(min(allv) * 10) * 10), min(100, math.ceil(max(allv) * 10) * 10)
    svg = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Learning curves">', y_axis(lo, hi, top, bottom, left, right, "{:g}%")]
    for s in steps:
        x = scale(s, 15, 150, left, right)
        svg.append(f'<text x="{x:.1f}" y="{bottom + 18}" text-anchor="middle">{s}k</text>')
    ends = []
    for arm in ARMS:
        ys = [100 * v for v in res["per_arm"][arm]["curve_mean"]]
        pts = " ".join(f"{scale(s, 15, 150, left, right):.1f},{scale(v, lo, hi, bottom, top):.1f}" for s, v in zip(steps, ys, strict=True))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="var({SLOT[arm]})" stroke-width="2" stroke-linejoin="round"/>')
        for s, v in zip(steps, ys, strict=True):
            svg.append(f'<circle cx="{scale(s, 15, 150, left, right):.1f}" cy="{scale(v, lo, hi, bottom, top):.1f}" r="7" fill="transparent">'
                       f"<title>{esc(ARM_NAME[arm])} at {s}k: {v:.1f}%</title></circle>")
        ends.append([scale(ys[-1], lo, hi, bottom, top), arm, ys[-1]])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 15 px apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
    for y, arm, v in ends:
        svg.append(f'<text class="lbl" x="{right + 8}" y="{y + 4:.1f}">{arm} {v:.1f}%</text>')
    svg.append("</svg>")
    rows = "".join(f"<tr><td>{esc(ARM_NAME[a])}</td>" + "".join(f"<td>{100 * v:.1f}</td>" for v in res["per_arm"][a]["curve_mean"]) + "</tr>" for a in ARMS)
    legend = "".join(f'<span><i style="background:var({SLOT[a]})"></i>{esc(ARM_NAME[a])}</span>' for a in ARMS)
    return (f'<div class="card"><h3>Dev-200 catch rate during training (mean of 10 seeds)</h3><div class="legend">{legend}</div>{"".join(svg)}'
            f'<details><summary>Table</summary><table><tr><th>Arm</th>{"".join(f"<th>{s}k</th>" for s in steps)}</tr>{rows}</table></details></div>')


def compute(res):
    w, h, left, right = 1060, 150, 170, 980
    mx = max(res["per_arm"][a]["train_wall_s"] for a in ARMS)
    svg = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Training wall clock per run">']
    for i, a in enumerate(ARMS):
        y = 10 + i * 34
        v = res["per_arm"][a]["train_wall_s"]
        x2 = scale(v, 0, mx, left, right)
        svg.append(f'<text class="lbl" x="{left - 10}" y="{y + 15}" text-anchor="end">{esc(ARM_NAME[a])}</text>'
                   f'<rect x="{left}" y="{y}" width="{x2 - left:.1f}" height="22" rx="4" fill="var({SLOT[a]})"><title>{esc(ARM_NAME[a])}: {v:.0f} s per run</title></rect>'
                   f'<text class="lbl" x="{x2 + 8:.1f}" y="{y + 15}">{v / 60:.1f} min</text>')
    svg.append("</svg>")
    rows = "".join(f"<tr><td>{esc(ARM_NAME[a])}</td><td>{res['per_arm'][a]['train_wall_s']:.0f}</td><td>{res['per_arm'][a]['train_cpu_s']:.0f}</td>"
                   f"<td>{res['per_arm'][a]['test_eval_s']:.0f}</td></tr>" for a in ARMS)
    return (f'<div class="card"><h3>Training wall clock per run (mean of 10; 10 jobs in parallel)</h3>{"".join(svg)}'
            f'<details><summary>Table</summary><table><tr><th>Arm</th><th>Train wall s</th><th>Train CPU s</th><th>Test eval s</th></tr>{rows}</table></details></div>')


def main(root: Path) -> None:
    res = json.loads((root / "results.json").read_text())
    runs = res["per_run"]
    tiles = []
    for name, p in res["primary"].items():
        tiles.append(f'<div class="tile"><div class="k">{name} · {esc(p["comparison"])} · overall test catch</div>'
                     f'<div class="v">{p["mean"]:+.2f} pp</div><div class="d">97.5% CI [{p["lo"]:+.2f}, {p["hi"]:+.2f}] · {esc(p["verdict"])}</div></div>')
    cd = res["secondary"]["C-D"]["overall"]
    tiles.append(f'<div class="tile"><div class="k">C − D · σ vs no-ε control</div><div class="v">{cd["mean"]:+.2f} pp</div>'
                 f'<div class="d">95% CI [{cd["lo"]:+.2f}, {cd["hi"]:+.2f}] · descriptive</div></div>')
    body = [
        '<div class="viz-root">',
        "<h1>BallCatch360 · Step 3: DQN vs Probly ensemble vs Probly UCB</h1>",
        ('<p class="sub">10 paired seeds per arm, 150k transitions, final model only. Test: 2,000 pre-registered scenarios '
        "(1,000 ID + 1,000 OOD), greedy on mean Q. Primary intervals are 97.5% paired t (df 9); others are 95%.</p>"),
        f'<div class="tiles">{"".join(tiles)}</div>',
        "<h2>Test catch rate per seed</h2>",
        '<p class="sub">Dots: one seed each. Bar: arm mean with 95% t interval over seeds (descriptive).</p>',
        '<div class="grid3">' + dot_plot(runs, "overall", "Overall (ID + OOD)") + dot_plot(runs, "ID", "ID (nominal + familiar)")
        + dot_plot(runs, "OOD", "OOD (unseen physics)") + "</div>",
        "<h2>Paired differences (overall test catch rate)</h2>",
        '<div class="grid3">' + diff_plot(res["primary"]["H1"], "H1 · B − A (ensemble vs DQN)", "97.5% CI")
        + diff_plot(res["primary"]["H2"], "H2 · C − B (UCB vs ε-greedy)", "97.5% CI")
        + diff_plot(res["secondary"]["C-D"]["overall"], "C − D (UCB vs greedy, both no ε)", "95% CI") + "</div>",
        "<h2>Learning curves</h2>", curves(res),
        "<h2>Compute</h2>", compute(res),
        '<p class="note">Wall clock is machine- and load-dependent: all 40 runs ran 10 at a time on one 12-core laptop, interleaved by seed.</p>',
        "</div>",
    ]
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>BallCatch360 Step 3 comparison</title><style>{CSS}</style></head><body>{''.join(body)}</body></html>")
    (root / "dashboard.html").write_text(page)
    print(root / "dashboard.html", len(page), "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
