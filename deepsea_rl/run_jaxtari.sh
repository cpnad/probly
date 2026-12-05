#!/bin/sh
# JAXtari mit probly: erst prüfen, dann ein kurzer Probelauf, dann Freeway mit DQN, Basis und Standard.
# Im Ordner deepsea_rl mit aktiver .venv. Vorher einmalig: python -m jaxtari.install_sprites
#   caffeinate -i sh run_jaxtari.sh > results/jaxtari_log.txt 2>&1
# Abbrechen ist jederzeit möglich; derselbe Befehl überspringt fertige Läufe.
STD15="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"

# 1. Sprites da? Tempo und Bezugswerte je Spiel (Freeway, Pong, Breakout) -> results/jaxtari/pruefung.txt
python jaxtari_pruefen.py || exit 1
echo "Prüfung fertig $(date +%H:%M)"

# 2. Probelauf: läuft alles durch? (300 Schritte, 1 Seed)
python suite.py --envs jaxtari-freeway --budget smoke --seeds 0 --out results/jaxtari/smoke \
  --basis ens_switch_prior --setups dqn ens_switch_prior "$STD15" || exit 1
echo "Probelauf fertig $(date +%H:%M)"

# 3. Freeway mit 50.000 Schritten, 10 Seeds: DQN, Basis, Standard.
#    Die Bezugswerte von Freeway in suite.py vorher mit pruefung.txt abgleichen (untere = beste feste Aktion).
python suite.py --envs jaxtari-freeway --seeds $(seq 0 9) --out results/jaxtari/short --name summary_freeway \
  --basis ens_switch_prior --setups dqn ens_switch_prior "$STD15"
echo "Freeway fertig $(date +%H:%M)"
