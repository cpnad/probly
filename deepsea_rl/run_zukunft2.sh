#!/bin/sh
# Folgeversuche zum Blick in die Zukunft (T22, T23), siehe docs/versuche/2026-12-02_blick_in_die_zukunft.md.
# Im Ordner deepsea_rl mit aktiver ../.venv starten:
#   sh run_zukunft2.sh
# Vergleich gegen ens_switch_prior ohne Zusatz (liegt in results/agents/deepsea10 und deepsea15);
# für die ε-greedy-Läufe wird die Basis ens_eps_prior ohne Bonus mitgerechnet.
set -e
SEEDS="0 1 2 3 4 5 6 7 8 9"
for name in "bonus1_decay05 ens_switch_prior --target-bonus 1.0 --target-bonus-decay 0.5" \
            "eps_prior ens_eps_prior" \
            "eps_prior_bonus1 ens_eps_prior --target-bonus 1.0" \
            "nstep2 ens_switch_prior --n-step 2" \
            "nstep3_epsphase ens_switch_prior --n-step 3 --n-step-frac 0.3"; do
  set -- $name
  out=$1; variant=$2; shift 2
  python benchmark.py --envs deepsea10 --variants $variant --seeds $SEEDS --steps 10000 "$@" --out results/zukunft/$out/d10
  python benchmark.py --envs deepsea15 --variants $variant --seeds $SEEDS --steps 30000 "$@" --out results/zukunft/$out/d15
done
# Dritte Runde: kleiner Bonus, damit er über den ganzen Weg unter der Zielbelohnung 1 bleibt.
for name in "bonus01_clip01 ens_switch_prior --target-bonus 0.1 --target-bonus-clip 0.1" \
            "eps_prior_bonus01_clip01 ens_eps_prior --target-bonus 0.1 --target-bonus-clip 0.1"; do
  set -- $name
  out=$1; variant=$2; shift 2
  python benchmark.py --envs deepsea10 --variants $variant --seeds $SEEDS --steps 10000 "$@" --out results/zukunft/$out/d10
  python benchmark.py --envs deepsea15 --variants $variant --seeds $SEEDS --steps 30000 "$@" --out results/zukunft/$out/d15
done
