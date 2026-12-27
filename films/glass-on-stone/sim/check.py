#!/usr/bin/env python3
"""Does it move like a fall? Prints the biggest pieces by time, overlaps, early stops and shaking."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import motion
from cache import Cache, matrices

c = Cache(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "cache.npz")
n, rate = int(c.piece.max()) + 1, float(c.rate)
S, M = c.state.astype(float), c.mass
pm = np.bincount(c.piece, M)
pos = np.stack([np.stack([np.bincount(c.piece, M * S[k, :, a]) for a in range(3)], 1) / pm[:, None] for k in range(len(S))])
vel = np.gradient(pos, 1 / rate, axis=0)
speed = np.linalg.norm(vel, axis=2)
big = np.argsort(-pm)[:6]
step = int(rate / 60 * 1.5)
print("Speed in m/s (height of center in mm). Free fall gains 0.245 m/s per row when nothing is touched.")
print("screen s  real ms " + "".join(f"{pm[b] * 1e3:>13.1f} g" for b in big))
for k in range(0, len(S), step):
    s = float(c.start) + k / rate
    print(f"{motion.HIT + s * motion.SLOW:7.2f} {s * 1e3:8.0f}  " + "".join(f"{speed[k, b]:8.2f} ({pos[k, b, 2] * 1e3:3.0f})" for b in big))

low, deep = 1e9, []
for k in range(0, len(S), 4):
    p = np.einsum("nij,nj->ni", matrices(S[k, :, 3:])[c.cell], c.loc) + S[k, c.cell, :3]
    deep.append(p[:, 2].min() - float(c.radius))
print(f"\nLowest point against the floor: {min(deep) * 1e3:.2f} mm (saved states)")
end = speed[-int(rate * 0.02):].mean(0)
cls = [("over 1 g", pm > 1e-3), ("0.1-1 g", (pm <= 1e-3) & (pm > 1e-4)), ("under 0.1 g", pm <= 1e-4)]
for name, sel in cls:
    v = speed[:, sel]
    at = lambda ms: np.median(v[int(ms / 1e3 * rate)])
    print(f"{name:>12}: {sel.sum():4d} pieces, median speed {at(5):.2f} m/s at 5 ms, {at(100):.2f} at 100 ms, {at(300):.2f} at 300 ms; "
          f"fastest ever {np.percentile(v.max(0), 95):.1f}; still moving over 0.05 m/s at the end: {(end[sel] > .05).mean():.0%}")
# shaking: resting pieces whose vertical speed keeps changing sign
w = vel[-int(rate * 0.1):]
rest = (speed[-int(rate * 0.1):].max(0) < .15)
flips = (np.diff(np.sign(w[:, :, 2]), axis=0) != 0).mean(0)
shake = rest & (flips > .3) & (np.abs(w[:, :, 2]).mean(0) > .01)
print(f"Nearly at rest in the last 100 ms: {rest.sum()} of {n}. Shaking on the floor: {shake.sum()}")
