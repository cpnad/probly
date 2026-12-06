#!/bin/bash
# Montezuma's Revenge (JAXtari, our rebuilt maps; human score 4,753 is for the original game).
# Needs: python montezuma_maps.py --install (once, see setup_sprites.sh).
# Run 1 (local): this exact recipe with --double_q 0 for 0-35.0M steps, mixed reward memory
#   from 29.3M (before: fifo). Paused at 35.0M; tests 169/195/342/272/161/112/108.
# Run 2 (Colab A100/L4): the same run continued from the 35.0M snapshot with --double_q 2
#   (name montezuma_jx_dq2); see PROGRESS.txt.
# Usage: bash montezumarevenge.sh [extra options, e.g. --double_q 2]
cd "$(dirname "$0")/.." || exit 1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAXTARI_SKIP_SPRITE_UPDATE=1
NAME=${NAME:-montezuma_jx_8heads_256}
python -u model.py --game montezumarevenge --color 1 --bonus both --bonus_mixed 1 --int_scale 10 \
    --num_heads 8 --prior_scale 0.5 --mask_prob 0.5 --double_q 0 \
    --num_envs 256 --num_steps 8 --num_epochs 4 --num_minibatches 8 --lr_final 0 --desync_steps 4000 \
    --replay 1 --replay_steps 512 --replay_ratio 3 --reward_memory 64 --reward_memory_lead 256 \
    --reward_memory_keep mixed \
    --eval_steps 5000 --total_steps 100000000 --num_checkpoints 20 --name "$NAME" --seeds 0 "$@"
