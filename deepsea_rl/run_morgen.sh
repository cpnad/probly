#!/bin/sh
# Morgen 03.12. nach T31: Ablation, mehr Seeds, Deep Sea mit 30 Seeds.
# Im Ordner deepsea_rl mit aktiver ../.venv starten: sh run_morgen.sh
set -e
S10="0 1 2 3 4 5 6 7 8 9"
S20="$S10 10 11 12 13 14 15 16 17 18 19"
S30="$S20 20 21 22 23 24 25 26 27 28 29"
BEST="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0"

# T34: Ablation der besten Einstellung und dieselben Bausteine auf DQN (ohne probly)
python suite.py --name summary_ablation --basis ens_switch_prior --seeds $S10 --setups ens_switch_prior "$BEST" \
  "ens_switch_prior:dueling=1,directed=thompson_ucb,eps_repeat_mu=2.0" \
  dqn "dqn:dueling=1,per_alpha=0.6,eps_repeat_mu=2.0"

# T35: Deep Sea 15x15 mit 30 Seeds
python suite.py --name summary_deepsea30 --basis ens_switch_prior --envs deepsea15 --seeds $S30 \
  --setups ens_switch_prior "ens_switch_prior:dueling=1" "ens_switch_prior:directed=thompson_ucb" "$BEST" \
  "$BEST,switch_frac=0.1,eps_decay_frac=0.1"

# T36: beste Einstellung, Basis und DQN mit 20 Seeds überall
python suite.py --name summary_20seeds --basis ens_switch_prior --seeds $S20 --setups ens_switch_prior "$BEST" dqn

# T37: εz-greedy mit μ = 3 (kürzere Wiederholungen), allein und in der besten Einstellung, 10 Seeds
python suite.py --name summary_mu3 --basis ens_switch_prior --seeds $S10 --setups ens_switch_prior "$BEST" \
  "ens_switch_prior:eps_repeat_mu=3.0" \
  "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=3.0"
