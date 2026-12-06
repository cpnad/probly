#!/bin/bash
# The current agent on one JAXtari game (the recipe used for every game in PROGRESS.txt):
# 8 score heads + random priors, curiosity network, Model 3, combined curiosity bonus
# (head disagreement + Model 3's predicted error), PQN-style updates, prioritised replay,
# mixed reward memory, colour screens, 256 games x 8 steps per update.
# Stops at the first 64-game test (every TOTAL/20 steps) whose average reaches TARGET,
# or at TOTAL agent steps (1 agent step = 4 frames); then the 64-game final test.
#   bash run_game.sh <game> <target score> [total steps, default 50M] [extra options]
# Pause: create runs/<name>_s0/PAUSE (snapshot saved, exit 3); rerun to resume.
GAME=$1; TARGET=$2; TOTAL=${3:-50000000}; shift 3 2>/dev/null; EXTRA="$*"
cd "$(dirname "$0")/.." || exit 1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAXTARI_SKIP_SPRITE_UPDATE=1
NAME=${NAME:-jx_human_$GAME}
python -u model.py --game "$GAME" --color 1 --bonus both --bonus_mixed 1 --int_scale 10 \
    --num_heads 8 --prior_scale 0.5 --mask_prob 0.5 --double_q 0 \
    --num_envs 256 --num_steps 8 --num_epochs 4 --num_minibatches 8 --lr_final 0 --desync_steps 4000 \
    --replay 1 --replay_steps 512 --replay_ratio 3 --reward_memory 64 --reward_memory_lead 256 \
    --reward_memory_keep mixed \
    --eval_steps 27000 --total_steps "$TOTAL" --num_checkpoints 20 \
    --stop_at_target 1 --target_score "$TARGET" --name "$NAME" --seeds 0 $EXTRA
status=$?
[ $status -eq 0 ] && python -u eval_suite.py "${NAME}_s0" --games 64 | tee "runs/${NAME}_s0/test_results.txt"
exit $status
