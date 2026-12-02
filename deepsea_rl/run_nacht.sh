#!/bin/sh
# Nachtlauf 03.12. nach den Kombinationen (T29): bestätigen, zusammensetzen, feineinstellen.
# Im Ordner deepsea_rl mit aktiver ../.venv starten: sh run_nacht.sh
# Fertige Läufe werden übersprungen; jeder Teil schreibt einen eigenen Bericht nach results/suite/short/.
set -e
SEEDS="0 1 2 3 4 5 6 7 8 9"

# A (T30): die vier besten Kombinationen, 10 % ε-Phase und DQN mit 10 Seeds überall
python suite.py --name summary_bestaetigung --basis ens_switch_prior --seeds $SEEDS --setups ens_switch_prior \
  "ens_switch_prior:dueling=1" \
  "ens_switch_prior:eps_repeat_mu=2.0" \
  "ens_switch_prior:directed=thompson_ucb" \
  "ens_switch_prior:per_alpha=0.6" \
  "ens_switch_prior:switch_frac=0.1,eps_decay_frac=0.1" \
  dqn

# B (T31): Bausteine zusammen, 10 Seeds überall
python suite.py --name summary_zusammen --basis ens_switch_prior --seeds $SEEDS --setups ens_switch_prior \
  "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb" \
  "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0" \
  "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,switch_frac=0.1,eps_decay_frac=0.1"

# C (T32): Feineinstellung, Seeds wie in T28
python suite.py --name summary_fein --basis ens_switch_prior --setups ens_switch_prior \
  "ens_switch_prior:target_pessimism=0.1" \
  "ens_switch_prior:target_pessimism=0.2" \
  "ens_switch_prior:eps_repeat_mu=1.5" \
  "ens_switch_prior:directed=ids,ids_lambda=0.03" \
  "ens_switch_prior:directed=ids,ids_lambda=0.3"
