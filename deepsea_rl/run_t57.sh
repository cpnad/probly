#!/bin/sh
# T57: Sicherheits-Fallback auf LunarLander und Bootstrap-Regel aus dem Atari-Branch. Etwa 3 bis 4 Stunden.
# Im Ordner deepsea_rl mit aktiver .venv: caffeinate -i sh run_t57.sh > results/t57_log.txt 2>&1
STD15="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"

# 1. LunarLander, Zoo-Einstellungen, kurzes Budget, Seeds 0 bis 19:
#    Fallback nach sigma (nur Training / auch im Test), Fallback zufällig mit gleicher Rate (Standard und DQN),
#    dazu der Standard mit Bootstrap nach dem Mittel auf allen vier Zoo-Umgebungen.
python ohne_probly.py --budget kurz --seeds $(seq 0 19) --setups standard_zoo_fb standard_zoo_fb_test \
  standard_zoo_fb_zufall dqn_zoo_fb_zufall dqn_zoo_fb_zufall_test standard_zoo_mittel
echo "T57 LunarLander und Zoo fertig $(date +%H:%M)"

# 2. Testreihe: Standard mit Bootstrap nach dem Mittel, Seeds 0 bis 19, gegen Standard und Basis.
python suite.py --seeds $(seq 0 19) --name summary_t57_mittel --basis "$STD15" \
  --setups "$STD15" "$STD15,bootstrap_action=mean" ens_switch_prior
echo "T57 Testreihe fertig $(date +%H:%M)"
