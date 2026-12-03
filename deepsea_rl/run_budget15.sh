#!/bin/sh
# T46: Budget-Kurve auf Deep Sea 15×15. Standard (ens_rainbow) und Basis (ens_switch_prior) mit 15.000 und
# 45.000 Schritten, 20 Seeds. 30.000 Schritte gibt es aus der Testreihe (results/suite/short, 40 Seeds),
# 60.000 aus T12 (results/skalierung). Im Ordner deepsea_rl mit aktiver .venv: sh run_budget15.sh
set -e
for STEPS in 15000 45000; do
  python benchmark.py --envs deepsea15 --variants ens_rainbow ens_switch_prior --seeds $(seq 0 19) \
    --steps $STEPS --out results/budget15/$STEPS
  echo "$STEPS fertig $(date +%H:%M)"
done
