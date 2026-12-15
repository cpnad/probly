#!/bin/zsh
# Sport-Test im ETH-Modell für alle fertig trainierten Agenten, je 4 Läufe gleichzeitig, danach Zusammenfassung.
#   zsh tools/run_eval_eth.sh                      # Schnelltest A-D und 1500k mit probly
#   zsh tools/run_eval_eth.sh ohne_probly          # 1500k ohne probly (erst wenn agent.zip existiert)
# Ergebnisse: <lauf>/eval_eth/summary.csv, Zusammenfassung in runs/eth_sport/tabellen.md
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python
PARALLEL=${PARALLEL:-4}
PIDS=()

if [[ "$1" == "ohne_probly" ]]; then
  RUNS=(runs/compare/1500k_2seeds_ohne_probly/seed*/*(/))
else
  RUNS=(runs/quick_transfer/quick_*_2026*(/) runs/compare/1500k_2seeds/seed*/*(/))
fi

for d in $RUNS; do
  if [[ ! -f $d/agent.zip ]]; then
    echo "übersprungen (noch kein agent.zip): $d"
    continue
  fi
  while true; do  # höchstens PARALLEL Läufe gleichzeitig (jobs zählt in $(...) unter zsh nicht)
    n=0; for p in $PIDS; do kill -0 $p 2>/dev/null && (( n++ )); done
    (( n < PARALLEL )) && break
    sleep 5
  done
  echo "starte $d"
  $PY -W ignore eval_eth.py $d --episodes 2 > $d/eval_eth.log 2>&1 &
  PIDS+=($!)
done
wait

$PY tools/eth_report.py runs/eth_sport "runs/quick_transfer/quick_*_2026*" "runs/compare/1500k_2seeds/seed*/*" \
  "runs/compare/1500k_2seeds_ohne_probly/seed*/*" > runs/eth_sport_report.log 2>&1
echo FERTIG
