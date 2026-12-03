#!/bin/sh
# Letzte Runde 03.12. (bis 10 Uhr): Rolle von σ in der Priorität, beste Einstellung ohne Prioritized
# Replay mit kurzer ε-Phase, zweiter Glukose-Patient. Im Ordner deepsea_rl mit aktiver ../.venv:
# sh run_morgen2.sh
set -e
S10="0 1 2 3 4 5 6 7 8 9"
BEST="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0"
DTE="ens_switch_prior:dueling=1,directed=thompson_ucb,eps_repeat_mu=2.0"

# T38: σ in der Priorität weglassen; D + T + εz mit 10 % ε-Phase
python suite.py --name summary_runde3 --basis ens_switch_prior --seeds $S10 --setups ens_switch_prior "$BEST" "$DTE" \
  "$BEST,per_sigma=0.0" "$DTE,switch_frac=0.1,eps_decay_frac=0.1"

# T39: zweiter Glukose-Patient (nicht abgestimmt), 10 Seeds
python suite.py --name summary_adult1 --basis ens_switch_prior --envs glucose-adult1 --seeds $S10 \
  --setups ens_switch_prior "$BEST" "$DTE" dqn
