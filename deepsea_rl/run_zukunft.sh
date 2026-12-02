#!/bin/sh
# Messläufe für den Blick in die Zukunft (T22, T23). Im Ordner deepsea_rl mit aktiver ../.venv starten:
#   sh run_zukunft.sh
# Vergleich jeweils gegen ens_switch_prior ohne Zusatz (liegt schon in results/agents/deepsea10 und deepsea15).
set -e
SEEDS="0 1 2 3 4 5 6 7 8 9"
for name in "bonus05 --target-bonus 0.5" "bonus1 --target-bonus 1.0" "bonus2 --target-bonus 2.0" \
            "nstep3 --n-step 3" "bonus1_nstep3 --target-bonus 1.0 --n-step 3"; do
  set -- $name
  out=$1; shift
  python benchmark.py --envs deepsea10 --variants ens_switch_prior --seeds $SEEDS --steps 10000 "$@" --out results/zukunft/$out/d10
  python benchmark.py --envs deepsea15 --variants ens_switch_prior --seeds $SEEDS --steps 30000 "$@" --out results/zukunft/$out/d15
done
# Kontrolle: schadet es in Umgebungen mit dichter oder anderer Belohnung?
python benchmark.py --envs cartpole acrobot --variants ens_switch_prior --seeds 0 1 2 --budget short --out results/zukunft/kontrolle_aus
python benchmark.py --envs cartpole acrobot --variants ens_switch_prior --seeds 0 1 2 --budget short --target-bonus 1.0 --n-step 3 --out results/zukunft/kontrolle_an
