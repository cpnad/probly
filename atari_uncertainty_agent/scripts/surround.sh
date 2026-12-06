#!/bin/bash
# surround (human score 6.5). Status: Reached human at 2.5M steps; final test 7.92
# Same agent and settings as every other game (run_game.sh); only the target differs.
bash "$(dirname "$0")/run_game.sh" surround 6.5 50000000 "$@"
