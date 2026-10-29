"""Test selection check: regenerate the 2,000 frozen test throws and compare them with the frozen file.

Usage (from the repository root):
    python -B BallCatch/evaluation/check_test_throws.py

The replication's test throws were drawn once, before any test evaluation, from the original throw
generator (``environment/throw_scenarios.py``) with a new seed: ``scenarios(1000, 2026121901)``,
keeping nominal cases 0-499, familiar 0-499 and unseen 0-999 (even cases standard, odd cases
challenge, so every group is 50:50). This script repeats that draw and checks every throw's id, full
scenario hash and release hash against the frozen file, and the file's sha256 and id-list sha256
against its metadata.

Not repeated here: the disjointness check against all earlier training pools and evaluation sets
(its result is stored under ``disjointness`` in test_throws_meta.json, all overlaps 0) and the
privileged movement margin, which is stored with each throw as ``privileged_margin_s``. Both need
data and code from the earlier project checkouts. The feasible-throw metric reads the stored margins.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

BALLCATCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BALLCATCH))
from setup.training_environment import release_hash, scenario_hash, scenario_rows  # noqa: E402

PREREG = BALLCATCH / "results/02_ucb_exploration_replication/prereg"
SEED = 2026121901
N = 1000
QUOTA = {"nominal": 500, "familiar": 500, "unseen": 1000}


def main() -> None:
    raw = (PREREG / "test_throws.json").read_bytes()
    meta = json.loads((PREREG / "test_throws_meta.json").read_text())
    frozen = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == meta["sha256"], "test_throws.json differs from its recorded sha256"
    rows = [r for r in scenario_rows(N, SEED, split="own_test") if r["case"] < QUOTA[r["physics_group"]]]
    assert len(rows) == len(frozen) == meta["n"] == 2000, (len(rows), len(frozen))
    for new, old in zip(rows, frozen, strict=True):
        assert new["scenario"] == old["scenario"], (new["scenario"], old["scenario"])
        assert scenario_hash(new["release"], new["physics"], new["seed"]) == old["hash"], new["scenario"]
        assert release_hash(new["release"]) == old["release_hash"], new["scenario"]
    ids = hashlib.sha256("\n".join(r["scenario"] for r in rows).encode()).hexdigest()
    assert ids == meta["ids_sha256"], "id list differs"
    assert meta["disjointness"]["all_disjoint"]
    print(json.dumps({"throws": len(rows), "identical_to_frozen": True, "ids_sha256": ids,
                      "feasible_by_stored_margin": sum(r["privileged_margin_s"] >= 0 for r in frozen)}, indent=1))


if __name__ == "__main__":
    main()
