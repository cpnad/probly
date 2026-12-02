#!/bin/sh
# Kombinationen des UCB/probly-Teils mit anderen RL-Verfahren auf der Testreihe.
# Im Ordner deepsea_rl mit aktiver ../.venv starten: sh run_kombinationen.sh
# Basis: ens_switch_prior (und dqn für die DQN-Kombinationen), beide aus der Ausgangslage.
set -e
python suite.py --name summary_kombinationen --basis ens_switch_prior --setups ens_switch_prior \
  "ens_switch_prior:target_pessimism=0.5" \
  "ens_switch_prior:eps_repeat_mu=2.0" \
  "ens_switch_prior:directed=ids" \
  "ens_ucb_prior:directed=ids" \
  "ens_switch_prior:directed=thompson_ucb" \
  "ens_ucb_prior:directed=thompson_ucb" \
  "ens_switch_prior:dueling=1" \
  "ens_switch_prior:per_alpha=0.6" \
  "dqn:eps_repeat_mu=2.0" \
  "dqn:noisy=1,eps_start=0.0,eps_end=0.0"
python suite.py --report-only --name summary_kombinationen_dqn --basis dqn --setups dqn \
  "dqn:eps_repeat_mu=2.0" "dqn:noisy=1,eps_start=0.0,eps_end=0.0"
