#!/bin/sh
# T7: Unsicherheit in der Aktionswahl (UCB) oder als Bonus auf die Belohnung, Deep Sea 10x10 und 15x15, 30 Seeds.
# Im Ordner deepsea_rl mit aktiver .venv (eigene Umgebung, siehe README): sh run_t7.sh
set -e
python bonus_oder_ucb.py --envs deepsea10 deepsea15 --seeds $(seq 0 29)
echo "T7 fertig $(date +%H:%M)"
