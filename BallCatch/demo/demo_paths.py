"""Fixed locations and hashes for the BallCatch side-by-side demo (nothing here is written to).

All paths are relative to this file, so the demo runs from any clone of the repository.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_BALLCATCH = HERE.parent

# The frozen test set of the replication, as committed in the repository.
TEST_SET = REPO_BALLCATCH / "results" / "02_ucb_exploration_replication" / "prereg" / "test_throws.json"
TEST_SET_SHA256 = "870f3b80bd766d4d0537d04fd7067db4ca227c7d59fc923ec80ae5481948986c"

# Expected test-stage outcome (caught, steps, return) of arms B and C on the 6 demo throws.
EXPECTED_OUTCOMES = HERE / "expected_outcomes.json"

SEED = 630001
ARMS = {
    "B": {
        "label": "Random exploring (B)",
        "sha256": "388e3e968b2f0a65d90996d75ab791cde8716994b4de922dfd81ef1795a632c4",
    },
    "C": {"label": "Probly + UCB (C)", "sha256": "025ca7371c12c095da7422654f808df1de3e610d1ddbb92a5d47d7835f6e55ef"},
}


def model_path(arm: str) -> Path:
    """Final 150k ensemble of ``arm`` for seed 630001 (its sha256 is also listed in models/SHA256SUMS)."""
    return HERE / "models" / f"arm_{arm}_seed_{SEED}_final_members.pt"
