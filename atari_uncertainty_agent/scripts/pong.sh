#!/bin/bash
# pong (human score 14.6). Status: Reached human at 2.5M steps; final test 20.25
# Same agent and settings as every other game (run_game.sh); only the target differs.
bash "$(dirname "$0")/run_game.sh" pong 14.6 50000000 "$@"
