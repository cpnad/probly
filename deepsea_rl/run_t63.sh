#!/bin/sh
# T63: Subensemble nachgeschärft (für die Nacht 08./09.12.). Etwa 3 bis 4 Stunden auf 10 Kernen.
# Im Ordner deepsea_rl mit aktiver .venv: caffeinate -i sh run_t63.sh > results/t63_log.txt 2>&1
# Vergleich mit Standard (STD15), Basis und Standard mit größeren Voreinstellungen (B, aus T59) auf denselben Seeds.
STD15="ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"
STD="dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"
B="hidden=256,layers=2,batch_size=128,lr=0.00063,target_update_steps=250,train_every=4,updates_per_step=4"

# Subensemble: wie am 02.12. (Basis-Einstellung), mit normiertem sigma, mit dem Standard (jetzt mit Dueling-Köpfen),
# mit dem Standard und den größeren Voreinstellungen. Testreihe, Seeds 0 bis 19.
python suite.py --seeds $(seq 0 19) --name summary_t63 --basis "$STD15" \
  --setups "$STD15" ens_switch_prior "$STD15,$B" \
  sub_switch_prior "sub_switch_prior:ucb_scale=sigma" "sub_switch_prior:$STD" "sub_switch_prior:$STD,$B"
echo "T63 fertig $(date +%H:%M)"
