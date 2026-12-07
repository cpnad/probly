#!/bin/sh
# Nacht 07./08.12.: T58 (Bandit über die Stärke der Erkundung) und T59 (bessere Voreinstellungen), dann Füller.
# Im Ordner deepsea_rl mit aktiver .venv: caffeinate -i sh run_nacht_0712.sh > results/nacht_0712_log.txt 2>&1
# Abbrechen ist jederzeit möglich; derselbe Befehl überspringt fertige Läufe.
STD15="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"
A="beta_arms=0/0.5/2"
B="hidden=256,layers=2,batch_size=128,lr=0.00063,target_update_steps=250,train_every=4,updates_per_step=4"
echo "Start $(date +%H:%M)"

# 1. T58 auf dem Problemfall: Standard mit Zoo-Einstellungen und Bandit, vier Zoo-Umgebungen, Seeds 0 bis 19
#    (dort schadet probly auf LunarLander). Etwa 1 Stunde.
python ohne_probly.py --budget kurz --seeds $(seq 0 19) --setups standard_zoo_bandit
echo "T58 Zoo fertig $(date +%H:%M)"

# 2. T58 und T59 auf der Testreihe, Seeds 0 bis 19: Standard mit Bandit (A), mit größeren Voreinstellungen (B),
#    mit beidem, und DQN mit B (damit der Gewinn durch probly ehrlich bleibt). Etwa 3,5 Stunden.
python suite.py --seeds $(seq 0 19) --name summary_t58_t59 --basis "$STD15" \
  --setups "$STD15" "$STD15,$A" "$STD15,$B" "$STD15,$A,$B" dqn "dqn:$B"
echo "T58 und T59 Testreihe fertig $(date +%H:%M)"

# 3. Füller: ab 10:00 kein neuer Lauf, damit um 10:30 alles beendet ist (Mac wird gebraucht). Zoo-Budget, Seeds 20 bis 39 (T54).
python ohne_probly.py --budget zoo --seeds $(seq 20 39) --bis 10:00 \
  --setups standard sb3_dqn sb3_ppo sb3_zaehler dqn_zoo standard_zoo
echo "Nacht fertig $(date +%H:%M)"
