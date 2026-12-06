#!/bin/bash
# beamrider (human score 16926.5). Status: Queued
# Same agent and settings as every other game (run_game.sh); only the target differs.
bash "$(dirname "$0")/run_game.sh" beamrider 16926.5 50000000 "$@"
