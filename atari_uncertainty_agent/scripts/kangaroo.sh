#!/bin/bash
# kangaroo (human score 3035). Status: Reached human at 2.5M steps; final test 8770
# Same agent and settings as every other game (run_game.sh); only the target differs.
bash "$(dirname "$0")/run_game.sh" kangaroo 3035 50000000 "$@"
