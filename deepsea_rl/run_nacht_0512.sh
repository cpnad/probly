#!/bin/sh
# Nacht 04./05.12.: T54 mit Zoo-Budget (Basis und Standard gegen die besten Verfahren ohne probly),
# danach Tuning T16 bis 10:30.
# Im Ordner deepsea_rl mit aktiver .venv: caffeinate -i sh run_nacht_0512.sh > results/nacht_0512_log.txt 2>&1
# Abbrechen ist jederzeit möglich; derselbe Befehl überspringt fertige Läufe.
# ohne set -e: schlägt ein Teil fehl, läuft der Rest weiter (Meldung im Log)

# T54, Zoo-Budget: CartPole 50k, MountainCar 120k, Acrobot und LunarLander 100k, Deep Sea 15x15 60k.
# Ohne Basis und basis_zoo (spart Zeit, die Basis war im kurzen Budget nicht entscheidend). Etwa 4 Stunden auf 10 Kernen.
python ohne_probly.py --budget zoo --seeds $(seq 0 19) --setups standard sb3_dqn sb3_ppo sb3_zaehler dqn_zoo standard_zoo
echo "T54 Zoo-Budget fertig $(date +%H:%M)"

# T16: Tuning weiter (15 von 30 Versuchen waren am 04.12. fertig).
python tuning.py --versuche 30 --bis 10:30
echo "T16 fertig $(date +%H:%M)"
