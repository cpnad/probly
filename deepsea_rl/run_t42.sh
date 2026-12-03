#!/bin/sh
# T42: neuer Standard auf frischen Seeds 20-39 (Basis, D + P + T + εz, ohne σ in der Priorität).
# T43: D + T + εz ohne Prioritized Replay mit 20 Seeds (Seeds 0-9 aus T34, Basis aus T36).
# Im Ordner deepsea_rl mit aktiver .venv (eigene Umgebung, siehe README): sh run_t42.sh
set -e
BEST="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0"
DTE="ens_switch_prior:dueling=1,directed=thompson_ucb,eps_repeat_mu=2.0"

python suite.py --name summary_t42 --basis ens_switch_prior --seeds $(seq 20 39) --setups ens_switch_prior "$BEST" "$BEST,per_sigma=0.0"
echo "T42 fertig $(date +%H:%M)"
python suite.py --name summary_t43 --basis ens_switch_prior --seeds $(seq 0 19) --setups ens_switch_prior "$BEST" "$DTE"
echo "T43 fertig $(date +%H:%M)"
