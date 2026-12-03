#!/bin/sh
# Nacht 03./04.12.: Folgeversuche zu T12/T46 (T47 bis T53), danach Tuning T16 bis 10:30.
# Im Ordner deepsea_rl mit aktiver .venv: caffeinate -i sh run_nacht_0412.sh
# Abbrechen ist jederzeit möglich; derselbe Befehl überspringt fertige Läufe.
# ohne set -e: schlägt ein Teil fehl, laufen die übrigen weiter (Meldung im Log)
STD="ens_switch_prior:dueling=1,per_alpha=0.6,per_sigma=0.0,directed=thompson_ucb,eps_repeat_mu=2.0"
STD15="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"  # Ordner der Testreihe
S20=$(seq 0 19); S40=$(seq 20 39)

# T47: Welcher Baustein bremst oder trägt? Standard je ohne einen Baustein.
# 10×10 mit langem Budget (30.000, wie T12) und 15×15 mit dem Budget der Testreihe (30.000).
python suite.py --envs deepsea10 --budget long --seeds $S20 --out results/ablation_deepsea --name summary_t47_deepsea10 \
  --basis "ens_switch_prior:eval_points=20" --setups "ens_switch_prior:eval_points=20" "$STD,eval_points=20" \
  "$STD,dueling=0,eval_points=20" "$STD,per_alpha=0.0,eval_points=20" "$STD,directed=ucb,eval_points=20" \
  "$STD,eps_repeat_mu=0.0,eval_points=20"
echo "T47 10x10 fertig $(date +%H:%M)"
python suite.py --envs deepsea15 --seeds $S20 --name summary_t47_deepsea15 --basis ens_switch_prior \
  --setups ens_switch_prior "$STD15" "$STD15,dueling=0" "$STD15,per_alpha=0.0" "$STD15,directed=ucb" "$STD15,eps_repeat_mu=0.0"
echo "T47 15x15 fertig $(date +%H:%M)"

# T48: Scheitert DQN auf 20×20 auch mit fünfmal so viel Budget?
python benchmark.py --envs deepsea20 --variants dqn --seeds $S20 --steps 500000 --eval-points 20 --out results/dqn_lang
echo "T48 fertig $(date +%H:%M)"

# T49: Skalierung mit fester ε-Phase (5.000 Schritte statt 30 % des Budgets), 30 Seeds.
for NB in "10 30000" "15 60000" "20 100000" "25 150000"; do
  set -- $NB
  FRAC=$(python -c "print(round(5000 / $2, 6))")
  python benchmark.py --envs deepsea$1 --variants ens_rainbow ens_switch_prior --seeds $(seq 0 29) --steps $2 \
    --eval-points 20 --switch-frac $FRAC --eps-decay-frac $FRAC --out results/skalierung_fest
  echo "T49 deepsea$1 fertig $(date +%H:%M)"
done

# T50: Budget-Kurve auf 15×15 auf 40 Seeds (30.000 hat die Testreihe schon mit 40).
for STEPS in 15000 45000; do
  python benchmark.py --envs deepsea15 --variants ens_rainbow ens_switch_prior --seeds $S40 --steps $STEPS \
    --out results/budget15/$STEPS
done
python benchmark.py --envs deepsea15 --variants ens_rainbow ens_switch_prior --seeds $S40 --budget long \
  --eval-points 20 --out results/skalierung
echo "T50 fertig $(date +%H:%M)"

# T51: 25×25 mit 20 weiteren Seeds (dann 40).
python benchmark.py --envs deepsea25 --variants ens_rainbow ens_switch_prior --seeds $S40 --budget long \
  --eval-points 20 --out results/skalierung
echo "T51 fertig $(date +%H:%M)"

# T52: MountainCar mit doppeltem Budget (100.000 statt 50.000 Schritte).
python benchmark.py --envs mountaincar --variants ens_rainbow ens_switch_prior --seeds $S20 --steps 100000 \
  --out results/budget_mountaincar/100000
echo "T52 fertig $(date +%H:%M)"

# T53: Testreihe mit den Seeds 40 bis 59 (Kernzahl dann mit 60 Seeds).
python suite.py --name summary_t53 --basis ens_switch_prior --seeds $(seq 40 59) --setups ens_switch_prior "$STD15"
echo "T53 fertig $(date +%H:%M)"

# T16: Tuning, bis 10:30; in den nächsten Nächten mit demselben Befehl weiter.
python tuning.py --versuche 30 --bis 10:30
echo "Nacht fertig $(date +%H:%M)"
