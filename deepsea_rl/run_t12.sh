#!/bin/sh
# T12: Skalierung auf Deep Sea. Standard (ens_rainbow), Basis (ens_switch_prior) und DQN auf
# N = 10, 15, 20, 25 mit dem langen Budget (30k, 60k, 100k, 150k Schritte), 20 Seeds,
# 20 Bewertungspunkte, damit sich die Schritte bis zur ersten Lösung ablesen lassen.
# Im Ordner deepsea_rl mit aktiver .venv: sh run_t12.sh
set -e
for N in 10 15 20 25; do
  python benchmark.py --envs deepsea$N --variants ens_rainbow ens_switch_prior dqn --seeds $(seq 0 19) \
    --budget long --eval-points 20 --out results/skalierung
  echo "deepsea$N fertig $(date +%H:%M)"
done
