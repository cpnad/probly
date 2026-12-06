"""Playable Montezuma's Revenge room maps for the replacement sprite pack.

JAXtari builds Montezuma's walls and floors from map files in the sprite folder
(any pixel with red > 0 is solid). In the replacement pack, five of them are just
"open strip on top, solid below", so in the start room the player can only climb
up and down the middle ladder: the key, the other ladders and the lower floors
can't be reached (checked 2026-11-30: random play never scores or ends a game).

The pack also ships a reference picture of all 24 rooms
(montezuma/full_map_dificulty_1.png), at 1:1 scale, with the proper floors,
ledges, pits and walls. This script cuts the five rooms out of it, removes
everything the game draws by itself (ladders, ropes, doors, items, enemies,
conveyors, moving floors, per-room side walls), and writes
  - the collision maps (255 where solid), and
  - the room pictures, in the pack's own colours (no new colours),
for: the start room (mid_room level 0), the two-door room (mid_room level 1),
the rope rooms of level 2 (room_0, room_6) and the pit rooms.
The corridor (base) maps and the bonus room are already correct and unchanged.

    python montezuma_maps.py            # writes previews to montezuma_maps/
    python montezuma_maps.py --install  # copies into the sprite folder
                                        # (originals kept in replacement_backup/)
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

SPRITES = Path.home() / ".local/share/jaxtari/sprites/montezuma"
BG = SPRITES / "backgrounds"
OUT = Path(__file__).parent / "montezuma_maps"

# Where each room sits in the reference picture (left x, first row of its band)
REF_POS = {4: (691, 34), 12: (692, 189), 17: (199, 342), 23: (1186, 342), 19: (528, 342)}

# Things the game draws itself, as rectangles (x0, x1, y0, y1), end exclusive.
# Positions are JAXtari's own room data (montezuma_revenge/rooms.py).
OBJECTS = {
    4: [  # start room
        (72, 88, 49, 91), (128, 144, 92, 133), (16, 32, 92, 133),   # ladders
        (110, 114, 48, 90),                                         # rope
        (16, 28, 6, 46), (136, 148, 6, 46),                         # doors
        (11, 22, 50, 70),                                           # key
        (53, 112, 117, 133),                                        # skull's path
        (56, 106, 86, 96),                                          # conveyor
    ],
    12: [  # two-door room
        (72, 88, 127, 150),                                         # ladder
        (40, 43, 49, 78), (124, 128, 48, 102),                      # ropes
        (54, 62, 85, 124), (98, 106, 85, 124),                      # doors
        (75, 85, 5, 20),                                            # sword
        (46, 117, 67, 83),                                          # enemy's path
        (56, 104, 45, 52),                                          # conveyor
    ],
    17: [  # level 2, rope room with side steps
        (79, 82, 50, 101),                                          # rope
        (75, 86, 5, 25),                                            # key
        *[(x, x + 12, y, y + 4) for x in (4, 144)
          for y in (56, 66, 76, 86, 106, 116)],                     # moving steps
        (0, 4, 3, 151),                                             # its left wall
    ],
    23: [  # level 2, two ropes and a key
        (72, 88, 123, 151),                                         # ladder
        (70, 73, 49, 99), (86, 90, 49, 83),                         # ropes
        (74, 85, 62, 82),                                           # key
        (156, 160, 3, 151),                                         # its right wall
    ],
    19: [  # pit room (map shared by rooms 19, 27, 29, 31)
        (36, 124, 47, 53),                                          # vanishing floor
        (72, 88, 5, 47),                                            # ladder
        (13, 24, 5, 25),                                            # gem
        (0, 4, 3, 46),                                              # its left wall
    ],
}

# Which files each room's map goes to
FILES = {
    4: ("mid_room_collision_level_0", ["mid_room_level_0", "mid_room_level_0_diff_2",
                                       "mid_room_level_0_diff_3"]),
    12: ("mid_room_collision_level_1", ["mid_room_level_1", "mid_room_level_1_diff_2",
                                        "mid_room_level_1_diff_3"]),
    17: ("room_0_collision_level_2", ["room_0_level_2", "room_0_level_2_diff_2",
                                      "room_0_level_2_diff_3"]),
    23: ("room_6_collision_level_2", ["room_6_level_2", "room_6_level_2_diff_2",
                                      "room_6_level_2_diff_3"]),
    19: ("pitroom_collision_map", ["pitroom", "pitroom_level_2", "pitroom_level_3_diff_2",
                                   "pitroom_level_3_diff_3"]),
}


def source(name):
    """The pack's original file (from the backup once installed)."""
    backup = BG / "replacement_backup" / f"{name}.npy"
    return np.load(backup if backup.exists() else BG / f"{name}.npy")


def room_mask(ref, room, height):
    """Solid pixels of one room: drawn, and not something the game draws itself."""
    x0, y_band = REF_POS[room]
    # align on the ceiling line: the first full row is room row 0
    y0 = next(y for y in range(y_band, y_band + 8)
              if (ref[y, x0:x0 + 160].sum(-1) > 40).sum() > 150)
    crop = ref[y0:y0 + height, x0:x0 + 160]
    solid = crop.sum(-1) > 40
    for xa, xb, ya, yb in OBJECTS[room]:
        solid[ya:yb, xa:xb] = False
    return solid


def recolour(old, solid):
    """Paint the solid pixels in the pack's own colours for this file."""
    colours, counts = np.unique(old.reshape(-1, 3), axis=0, return_counts=True)
    keep = colours.sum(-1) > 0
    main = colours[keep][counts[keep].argmax()]
    new = np.zeros_like(old)
    # where the old picture had a (non-black) colour there, keep it; else main
    has = old.sum(-1) > 0
    new[solid & has] = old[solid & has]
    new[solid & ~has] = main
    return new


def build():
    ref = np.asarray(Image.open(SPRITES / "full_map_dificulty_1.png").convert("RGB")).astype(int)
    out = {}
    for room, (col_name, pic_names) in FILES.items():
        shape = source(col_name).shape
        solid = room_mask(ref, room, shape[0])
        col = np.zeros(shape, np.uint8)
        col[solid] = 255
        out[col_name] = col
        for name in pic_names:
            old = source(name)
            s = solid[:old.shape[0]]
            if s.shape[0] < old.shape[0]:
                s = np.pad(s, ((0, old.shape[0] - s.shape[0]), (0, 0)))
            out[name] = recolour(old, s)
    return out


def preview(maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in maps if "collision" not in n and "diff" not in n]
    fig, axes = plt.subplots(2, len(names), figsize=(4 * len(names), 7))
    for i, n in enumerate(names):
        axes[0, i].imshow(maps[n], interpolation="nearest")
        axes[0, i].set_title(n, fontsize=9)
        col = [c for c in maps if "collision" in c][[0, 0, 1, 2, 3, 4][min(i, 5)]]
        axes[1, i].imshow(source(n), interpolation="nearest")
        axes[1, i].set_title("pack's version", fontsize=9)
    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "preview.png", dpi=80)


def install(maps):
    backup = BG / "replacement_backup"
    backup.mkdir(exist_ok=True)
    for name, arr in maps.items():
        if not (backup / f"{name}.npy").exists():
            shutil.copy(BG / f"{name}.npy", backup / f"{name}.npy")
        np.save(BG / f"{name}.npy", arr)
    print(f"installed {len(maps)} files into {BG} (originals in {backup})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--install", action="store_true")
    args = p.parse_args()
    maps = build()
    OUT.mkdir(exist_ok=True)
    for name, arr in maps.items():
        np.save(OUT / f"{name}.npy", arr)
    preview(maps)
    print("wrote", len(maps), "maps and", OUT / "preview.png")
    if args.install:
        install(maps)
