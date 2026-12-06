"""Our own Venture maps and monster corpses, for JAXtari's replacement sprites.

JAXtari builds Venture's walls from its map sprites (any non-black pixel is a
wall). In the replacement sprite pack every hallway door lies inside a wall, so
no room can ever be entered. These maps are drawn from scratch as plain
rectangles around the positions JAXtari's code already uses (doors, where the
player appears, treasures, monsters), so the game logic needs no changes. They
are our own layout, not the original game's art.

Corpses: in the original game a shot monster becomes a decaying corpse that is
still deadly. In the replacement pack several corpse sprites are exact copies
of the live monster, so the agent cannot see that a monster died. Every corpse
here keeps the pack's corpse shape but is hollow: a full-colour outline around a
dim inside.

    python uncertainty_agent/venture_maps.py            # write maps + preview
    python uncertainty_agent/venture_maps.py --install  # also copy into JAXtari

--install keeps the replacement pack's files in venture/replacement_backup/.
A JAXtari sprite update can overwrite these files; run --install again then.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

H, W = 210, 160
OUT = Path(__file__).parent / "venture_maps"

# One colour per room (hallway block and room walls match), per world
COLOURS = {
    1: [(200, 120, 60), (90, 160, 220), (190, 80, 170), (220, 200, 70)],
    2: [(80, 190, 120), (230, 110, 110), (150, 130, 230), (200, 160, 110)],
}

# Hallway: rooms are solid blocks, each door is a notch cut into the block's
# edge at exactly JAXtari's door rectangle (x, y, w, h). Touching it enters.
HALLWAY = {
    1: [  # (blocks as (x0, y0, x1, y1), doors as (x, y, w, h))
        ([(20, 44, 52, 72)], [(20, 60, 4, 4), (48, 52, 4, 4)]),
        ([(88, 32, 140, 60)], [(88, 44, 4, 4), (136, 44, 4, 4)]),
        ([(24, 96, 44, 160), (24, 142, 64, 160)], [(32, 96, 5, 4), (60, 148, 4, 4)]),
        ([(96, 84, 144, 124)], [(108, 120, 5, 4), (140, 120, 4, 4)]),
    ],
    2: [
        ([(16, 32, 64, 52)], [(16, 40, 4, 4), (60, 40, 4, 4)]),
        ([(96, 52, 124, 76)], [(112, 72, 5, 4)]),
        ([(72, 88, 96, 112)], [(80, 108, 5, 4)]),
        ([(16, 132, 144, 152)], [(16, 144, 4, 4), (140, 144, 4, 4)]),
    ],
}

# Rooms: a 4-pixel wall frame around the inside box (x0, y0, x1, y1), with a gap
# where each exit is: (side, start, end). Walking into the gap leaves the room.
# extra: more wall boxes inside the room.
ROOMS = {
    1: [
        ((24, 40, 136, 176), [("left", 96, 112), ("right", 96, 112)], []),
        ((12, 24, 148, 176), [("left", 48, 64), ("right", 48, 64)], []),
        ((8, 24, 148, 176), [("top", 52, 64), ("right", 144, 160)], []),
        # the exit at (60, 76) is a hatch in the floor, framed on three sides
        ((8, 24, 148, 176), [("right", 44, 60)],
         [(52, 72, 56, 88), (68, 72, 72, 88), (52, 84, 72, 88)]),
    ],
    2: [
        ((12, 24, 148, 176), [("left", 40, 56), ("right", 40, 56)], []),
        ((8, 24, 152, 180), [("bottom", 72, 88)], []),
        ((8, 24, 152, 180), [("bottom", 72, 88)], []),
        ((12, 24, 148, 176), [("left", 96, 112), ("right", 96, 112)], []),
    ],
}


def blank():
    return np.zeros((H, W, 4), np.uint8)


def fill(img, box, colour):
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = (*colour, 255)


def hallway(world):
    img = blank()
    for (blocks, doors), colour in zip(HALLWAY[world], COLOURS[world]):
        for b in blocks:
            fill(img, b, colour)
        for x, y, w, h in doors:
            img[y:y + h, x:x + w] = 0
    return img


def room(world, i):
    (x0, y0, x1, y1), gaps, extra = ROOMS[world][i]
    colour, t = COLOURS[world][i], 4
    img = blank()
    for box in [(x0 - t, y0 - t, x1 + t, y0), (x0 - t, y1, x1 + t, y1 + t),
                (x0 - t, y0, x0, y1), (x1, y0, x1 + t, y1)] + extra:
        fill(img, box, colour)
    for side, a, b in gaps:
        if side == "left":
            img[a:b, x0 - t:x0] = 0
        elif side == "right":
            img[a:b, x1:x1 + t] = 0
        elif side == "top":
            img[y0 - t:y0, a:b] = 0
        else:
            img[y1:y1 + t, a:b] = 0
    return img


CORPSES = ["monster2", "monster3", "monster4",
           "monster21", "monster22", "monster23", "monster24"]


def corpse(dead_sprite):
    """Hollow copy of the pack's corpse sprite (same shape): a full-colour outline
    around a dim inside, so it stays visible but differs from the solid monster."""
    img = dead_sprite.copy()
    on = img[..., 3] > 0
    p = np.pad(on, 1)
    inside = on & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    img[inside, :3] = (img[inside, :3].astype(float) * 0.25).astype(np.uint8)
    return img


def all_corpses(sprite_dir):
    """Corpses built from the pack's originals (kept in replacement_backup/)."""
    out = {}
    for name in CORPSES:
        f = f"{name}_dead.npy"
        src = sprite_dir / "replacement_backup" / f
        out[f] = corpse(np.load(src if src.exists() else sprite_dir / f))
    return out


def all_maps():
    maps = {}
    for world in (1, 2):
        suffix = "" if world == 1 else "2"
        maps[f"map{suffix}.npy"] = hallway(world)
        for i in range(4):
            maps[f"room{suffix}{i + 1}.npy"] = room(world, i)
    return maps


def preview(maps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(maps)
    fig, axes = plt.subplots(2, 5, figsize=(15, 8))
    for ax, name in zip(axes.flat, names):
        ax.imshow(maps[name][..., :3], interpolation="nearest")
        ax.set_title(name)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=70)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    maps = all_maps()
    OUT.mkdir(exist_ok=True)
    for name, img in maps.items():
        np.save(OUT / name, img)
    preview(maps, OUT / "preview.png")
    print(f"wrote {len(maps)} maps and preview.png to {OUT}")
    if args.install:
        from jaxtari.rendering import jax_rendering_utils as r
        target = Path(r.get_base_sprite_dir()) / "venture"
        backup = target / "replacement_backup"
        backup.mkdir(exist_ok=True)
        corpses = all_corpses(target)
        for name, img in corpses.items():
            np.save(OUT / name, img)
        maps.update(corpses)
        for name in maps:
            if not (backup / name).exists():
                shutil.copy2(target / name, backup / name)
            shutil.copy2(OUT / name, target / name)
        print(f"installed into {target} (replacement files kept in {backup})")


if __name__ == "__main__":
    main()
