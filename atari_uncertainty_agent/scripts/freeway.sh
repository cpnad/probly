#!/bin/bash
# freeway (human score 29.6). Status: Reached human at 2.5M steps; final test 31.08
# Same agent and settings as every other game (run_game.sh); only the target differs.
bash "$(dirname "$0")/run_game.sh" freeway 29.6 50000000 "$@"
