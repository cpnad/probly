#!/bin/sh
# Nacht 04./05.12., bis etwa 11:30: Tuning T16 zu Ende und bestätigen, dann T54 (probly gegen die besten Verfahren
# ohne probly) mit Zoo-Budget, spätem Wechsel und mehr Seeds.
# Im Ordner deepsea_rl mit aktiver .venv: caffeinate -i sh run_nacht_0512.sh > results/nacht_0512_log.txt 2>&1
# Abbrechen ist jederzeit möglich; derselbe Befehl überspringt fertige Läufe.
# ohne set -e: schlägt ein Teil fehl, läuft der Rest weiter (Meldung im Log)
# Zeiten geschätzt für einen Start gegen 20:30.
echo "Start $(date +%H:%M)"

# 1. T16: die restlichen 15 von 30 Tuning-Versuchen (etwa 2 Stunden).
python tuning.py --versuche 30 --bis 23:15
echo "T16 Tuning fertig $(date +%H:%M)"

# 2. T16: bester Versuch je Variante (DQN, Basis, Standard) auf der Testreihe mit den Seeds 0 bis 39, neben den
#    ungetunten Einstellungen (etwa 3 Stunden). Bericht: results/suite/short/summary_t16_bestaetigung.txt
python tuning.py --bestaetigen --seeds $(seq 0 39)
echo "T16 Bestätigung fertig $(date +%H:%M)"

# 3. T54 mit Zoo-Budget (CartPole 50k, MountainCar 120k, Acrobot und LunarLander 100k, Deep Sea 60k), Seeds 0 bis 19,
#    ohne Basis und basis_zoo (etwa 4 Stunden).
python ohne_probly.py --budget zoo --seeds $(seq 0 19) --bis 11:00 \
  --setups standard sb3_dqn sb3_ppo sb3_zaehler dqn_zoo standard_zoo
echo "T54 Zoo-Budget fertig $(date +%H:%M)"

# 4. T54: Standard mit Zoo-Einstellungen, aber Wechsel zu UCB erst nach 30 % (LunarLander-Frage), kurzes Budget (etwa 1 Stunde).
python ohne_probly.py --budget kurz --seeds $(seq 0 19) --bis 11:00 --setups standard_zoo_spaet
echo "T54 später Wechsel fertig $(date +%H:%M)"

# 5. T54: kurzes Budget mit den Seeds 20 bis 39, damit +0.16 [+0.00, +0.30] enger wird (etwa 1,5 Stunden).
python ohne_probly.py --budget kurz --seeds $(seq 20 39) --bis 11:00 \
  --setups sb3_dqn sb3_ppo sb3_zaehler dqn_zoo standard_zoo
python ohne_probly.py --budget kurz --seeds $(seq 0 39) --report-only
echo "T54 kurz mit 40 Seeds fertig $(date +%H:%M)"

# 6. Füllt die Zeit bis 11:00 (letzte Läufe enden bis etwa 11:30): Zoo-Budget mit den Seeds 20 bis 39 (wird wohl nicht ganz fertig; derselbe Befehl
#    macht in der nächsten Nacht weiter).
python ohne_probly.py --budget zoo --seeds $(seq 20 39) --bis 11:00 \
  --setups standard sb3_dqn sb3_ppo sb3_zaehler dqn_zoo standard_zoo
python ohne_probly.py --budget zoo --seeds $(seq 0 19) --report-only
echo "Nacht fertig $(date +%H:%M)"
