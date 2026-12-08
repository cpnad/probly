"""Check delivered training artifacts, checkpoint integrity and matched test scenarios."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from agents import Agent
import torch

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    torch.set_num_threads(1)
    original = ROOT / "provenance" / "pilot_original"
    for name, digest in json.loads((original / "source_hashes.json").read_text()).items():
        assert hashlib.sha256((original / name).read_bytes()).hexdigest() == digest, name
    records = []
    expected = None
    for seed in [7, 17, 27]:
        for variant in ["dqn", "ens_eps", "ens_ucb"]:
            run = ROOT / "results" / f"batch_{variant}_{seed}" / f"{variant}_seed{seed}"
            checkpoint = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
            cfg = checkpoint["config"]
            assert cfg["steps"] > 0
            assert cfg == json.loads((run / "config.json").read_text())
            evaluation = rows(run / "evaluation.csv")
            scenarios = [r["episode_seed"] for r in evaluation]
            if expected is None:
                expected = scenarios
            assert scenarios == expected and len(scenarios) > 0
            assert all(-3 <= float(r["reward"]) <= 3 for r in evaluation)
            agent = Agent(variant, seed)
            changed = []
            for member, state in zip(agent.members, checkpoint["members"]):
                original = member.state_dict()
                changed.append(any(not torch.equal(original[k], v) for k, v in state.items()))
                assert all(torch.isfinite(v).all() for v in state.values())
                member.load_state_dict(state)
            assert len(changed) == agent.k and all(changed)
            record = dict(
                variant=variant,
                seed=seed,
                trained_members=agent.k,
                all_members_updated=True,
                test_episodes=len(evaluation),
                matched_scenarios=True,
            )
            if variant == "ens_ucb":
                decisions = rows(run / "decisions.csv")
                assert len(decisions) == cfg["steps"]
                switch_step = cfg["steps"] * cfg.get("switch_fraction", 0.3)
                assert all(int(r["ucb"]) == int(int(r["step"]) > switch_step) for r in decisions)
                record["ucb_changed_actions"] = sum(int(r["changed_by_ucb"]) for r in decisions)
            records.append(record)
    (ROOT / "validation_refactor.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(
        f"Verified {len(records)} checkpoints: trained members, finite weights, {len(expected)} matched held-out scenarios each."
    )


if __name__ == "__main__":
    main()
