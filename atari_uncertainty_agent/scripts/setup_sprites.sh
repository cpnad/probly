#!/bin/bash
# One-time setup on a new machine: JAXtari's replacement sprite pack (for people who
# don't own the original ROMs), then our rebuilt Montezuma and Venture maps (the pack's
# own maps for these games are broken: unreachable key / walls over the doors).
cd "$(dirname "$0")/.." || exit 1
python -c "from jaxtari.install_sprites import download_and_extract; download_and_extract(accepted_ownership=False)"
python montezuma_maps.py --install
python venture_maps.py --install
