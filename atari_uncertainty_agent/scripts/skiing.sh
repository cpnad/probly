#!/bin/bash
# skiing (human score -4336.9). Status: Stopped at 13.9M steps, best test -8343 (clipped rewards hide the gate penalty)
# Same agent and settings as every other game (run_game.sh); only the target differs.
bash "$(dirname "$0")/run_game.sh" skiing -4336.9 50000000 "$@"
