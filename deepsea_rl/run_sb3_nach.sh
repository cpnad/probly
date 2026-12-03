#!/bin/sh
# T33: PPO/SAC-Vergleich nachschärfen. Im Ordner deepsea_rl mit aktiver ../.venv: sh run_sb3_nach.sh
set -e
SEEDS="0 1 2 3 4 5 6 7 8 9"
python sb3_vergleich.py --envs deepsea10 mountaincar_cont --seeds $SEEDS
python sb3_vergleich.py --envs mountaincar_cont --runs sac5 oac5 --seeds $SEEDS
python sb3_vergleich.py --envs mountaincar --runs ppo_bonus_b05 ppo_bonus_b1 --seeds 0 1 2 3 4
python sb3_vergleich.py --report-only --seeds $SEEDS
