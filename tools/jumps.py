#!/usr/bin/env python3
"""Compare neighboring frames and print every jump.

  python tools/jumps.py films/NAME [--preview] [--ratio 2.5]

JUMP    the whole picture, or one part of it, changes much more than in the frames around it
FROZEN  a frame is identical to the one before it
Exit code 1 if anything was printed. A planned cut is also reported as a jump.
"""
import argparse, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("film", type=Path)
ap.add_argument("--preview", action="store_true")
ap.add_argument("--ratio", type=float, default=2.5, help="how many times above its neighbors counts as a jump")
ap.add_argument("--floor", type=float, default=0.6, help="ignore changes smaller than this (0-255 levels)")
a = ap.parse_args()

folder = a.film / "frames" / ("preview" if a.preview else "final")
frames = sorted(folder.glob("f_*.png"))
if len(frames) < 3:
    sys.exit(f"Need at least 3 frames in {folder}")
num = [int(p.stem.split("_")[1]) for p in frames]
missing = sorted(set(range(num[0], num[-1] + 1)) - set(num))
if missing:
    sys.exit(f"{len(missing)} frames missing, first: {missing[:10]}. Finish the render first.")

ROWS, COLS = 9, 16


def load(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def tiles(d):
    """Mean change in each cell of a 16x9 grid."""
    h, w = d.shape[0] // ROWS * ROWS, d.shape[1] // COLS * COLS
    return d[:h, :w].reshape(ROWS, h // ROWS, COLS, w // COLS).mean(axis=(1, 3))


change, frozen = [], []
with ThreadPoolExecutor(4) as pool:
    prev = load(frames[0])
    for start in range(1, len(frames), 16):
        for k, cur in enumerate(pool.map(load, frames[start:start + 16]), start):
            d = np.abs(cur - prev)
            if not d.any():
                frozen.append(num[k])
            change.append(tiles(d.mean(axis=2)))
            prev = cur
change = np.array(change)                      # change[k] lies between frames k and k+1


def around(series, k, reach=4):
    """Median change in the steps near k, without k itself."""
    near = [j for j in range(max(0, k - reach), min(len(series), k + reach + 1)) if j != k]
    return np.median(series[near], axis=0)


def trail(k, steps):
    """Largest change in the 5x5 cells around each cell, in the given steps from k."""
    near = [change[k + j] for j in steps if 0 <= k + j < len(change)]
    if not near:
        return np.full((ROWS, COLS), np.inf)
    p = np.pad(np.max(near, axis=0), 2)
    return np.lib.stride_tricks.sliding_window_view(p, (5, 5)).max(axis=(2, 3))


whole = change.mean(axis=(1, 2))
found = 0
for k in range(len(change)):
    base = around(whole, k)
    if whole[k] > a.floor and whole[k] > a.ratio * max(base, 0.05):
        print(f"JUMP    frame {num[k]} -> {num[k + 1]}: whole picture {whole[k]:.2f}, neighbors {base:.2f}")
        found += 1
        continue
    # One part of the frame: something that moves leaves a trail in the cells and steps around it,
    # something that pops in, out or flickers does not. Edge cells are skipped: things may enter there.
    before, after = trail(k, (-3, -2)), trail(k, (2, 3))
    quiet = np.minimum(before, after)
    score = np.where(change[k] > 4 * a.floor, change[k] / np.maximum(quiet, 0.2), 0)
    score[[0, -1]] = 0
    score[:, [0, -1]] = 0
    r, c = np.unravel_index(score.argmax(), score.shape)
    if score[r, c] > 4 * a.ratio:
        print(f"JUMP    frame {num[k]} -> {num[k + 1]}: only near x {100 * (c + .5) / COLS:.0f}%, "
              f"y {100 * (r + .5) / ROWS:.0f}%, {change[k][r, c]:.2f}, surroundings {quiet[r, c]:.2f}")
        found += 1
runs = []
for i in frozen:
    if runs and runs[-1][1] == i - 1:
        runs[-1][1] = i
    else:
        runs.append([i, i])
for i, j in runs:
    print(f"FROZEN  frame {i} is identical to the one before it" if i == j else f"FROZEN  frames {i - 1} to {j} are all identical")
print(f"{len(frames)} frames, {found} jumps, {len(frozen)} frozen. "
      f"Change per step: median {np.median(whole):.2f}, largest {whole.max():.2f} (0-255)")
sys.exit(1 if found or frozen else 0)
