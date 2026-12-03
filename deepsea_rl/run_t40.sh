#!/bin/sh
# T40: D + T + eps-z with 10 % epsilon phase, 20 seeds (basis and BEST seeds 10-19 come from T36)
set -e
BEST="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0"
DTE10="ens_switch_prior:dueling=1,directed=thompson_ucb,eps_repeat_mu=2.0,switch_frac=0.1,eps_decay_frac=0.1"
python suite.py --name summary_t40 --basis ens_switch_prior --seeds $(seq 0 19) --setups ens_switch_prior "$BEST" "$DTE10"
echo "T40 fertig $(date +%H:%M)"
