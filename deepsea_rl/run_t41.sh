#!/bin/sh
# T41: BEST without sigma in the PER priority, 20 seeds (basis and BEST seeds 10-19 come from T36)
set -e
BEST="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0"
python suite.py --name summary_t41 --basis ens_switch_prior --seeds $(seq 0 19) --setups ens_switch_prior "$BEST" "$BEST,per_sigma=0.0"
echo "T41 fertig $(date +%H:%M)"
