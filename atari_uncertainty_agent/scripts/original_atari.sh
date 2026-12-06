#!/bin/bash
# Original Atari games (ale-py ROMs; the emulator runs on the CPU, 8 games at once).
# The earlier, simpler agent: 1 score head, Model 3 error bonus, curiosity network,
# replay + reward memory, grayscale. Results (1 seed, 10M steps): Beam Rider 7,251
# (without replay), Venture 681 (with replay), Montezuma 162.5 (with reward memory).
#   bash original_atari.sh <game, e.g. venture> [extra options]
GAME=$1; shift
cd "$(dirname "$0")/.." || exit 1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAXTARI_SKIP_SPRITE_UPDATE=1
python -u model.py --game "$GAME" --ale 1 --color 0 --bonus error --bonus_mixed 1 --int_scale 10 \
    --num_heads 1 --prior_scale 0 --mask_prob 1.0 --double_q 0 \
    --num_envs 8 --num_steps 128 --num_epochs 4 --num_minibatches 4 --lr_final 0 --desync_steps 0 \
    --replay 1 --replay_steps 32768 --replay_ratio 3 --reward_memory 64 \
    --eval_steps 28000 --total_steps 10000000 --num_checkpoints 10 --name "${GAME}_ale" --seeds 0 "$@"
