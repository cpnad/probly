# BallCatch live demo

Two trained robots catch the same throws side by side, each in its own MuJoCo window:
left "Random exploring (B)", right "Probly + UCB (C)" (seed 630001, final models in `models/`).

The 6 throws were drawn at random with seed 2026122001 before filming, and both robots catch all 6.

## Start

Set up the BallCatch environment first (see `BallCatch/README.md`), then from the repository root:

    python BallCatch/demo/live_compare.py

## Options

- `--speed S`: playback speed; 1 = real time, 0.5 = slow motion (default 1).
- `--throw N`: replay only throw N (1-6), repeatedly, until a window is closed or Ctrl+C.
- `--pause P`: seconds between throws (default 2).
- `--times K`: with `--throw`, stop after K replays (default: keep repeating).

Example: `python BallCatch/demo/live_compare.py --speed 0.5 --throw 5 --times 3`

## macOS

MuJoCo viewer windows on macOS must run under `mjpython`, which `pip install mujoco` puts next to
the venv's `python`. Start the demo with the venv's plain `python` as shown above: it launches the
two windows with `mjpython` itself. If it reports that `mjpython` was not found, you are not using
the venv in which mujoco is installed.

## Check without windows

    python BallCatch/demo/verify_headless.py

runs both robots on the 6 throws without rendering and compares caught/missed, steps and return (bit-identical) with
`expected_outcomes.json` (exit code 0 if all 12 match). The model hashes are in `models/SHA256SUMS`
(`cd BallCatch/demo/models && shasum -a 256 -c SHA256SUMS`).
