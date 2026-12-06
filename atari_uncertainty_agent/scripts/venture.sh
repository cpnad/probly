#!/bin/bash
# venture (human score 1187.5). Status: Running (see PROGRESS.txt); needs: python venture_maps.py --install
# Same agent and settings as every other game (run_game.sh); only the target differs.
bash "$(dirname "$0")/run_game.sh" venture 1187.5 50000000 "$@"
