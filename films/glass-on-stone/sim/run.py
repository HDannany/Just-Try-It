#!/usr/bin/env python3
"""Simulate the breaking glass and save it to sim/cache.npz. Lights and camera never need this again.

  python sim/run.py [--cells 700] [--tough 1.0] [--seed 1] [--out sim/cache.npz]
"""
import argparse, ctypes, math, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import motion

ap = argparse.ArgumentParser()
ap.add_argument("--cells", type=int, default=700, help="smallest possible pieces the glass can break into")
ap.add_argument("--tough", type=float, default=1.0, help="times the measured fracture energy")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--dt", type=float, default=1.5e-6)
ap.add_argument("--seconds", type=float, default=(motion.DURATION - motion.HIT) / motion.SLOW + 0.005)
ap.add_argument("--bounce", type=float, default=0.75, help="restitution")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", type=Path, default=HERE / "cache.npz")
a = ap.parse_args()

# The real glass: soda-lime highball, 140 mm high, 61 mm wide, 170 g (see assets/sources.md)
HEIGHT, R_OUT, MASS = 0.140, 0.0305, 0.170
RHO, BASE = 2500.0, 0.006
E_MOD, K_IC = 71e9, 0.75e6
GC = K_IC ** 2 / E_MOD                         # 7.9 J per square meter of crack
MU, REST = 0.40, a.bounce
RATE = 1920                                    # saved states per real second: 4 for each film frame
WALL = (MASS / RHO - math.pi * R_OUT ** 2 * BASE) / (2 * math.pi * (R_OUT - 0.001) * (HEIGHT - BASE))
RAD, STEP = WALL / 2, 0.0016
rng = np.random.default_rng(a.seed)

# Points. uv is the glass unrolled flat: walls outside the base disc, so cells can cross the corner.
rm = R_OUT - WALL / 2
nt, nz = round(2 * math.pi * rm / STEP), round((HEIGHT - BASE) / STEP)
pts, uv, vol, kind = [], [], [], []
frame = []                                     # tile axes: two half edges and the half thickness
for j in range(nz):
    z = BASE + (j + .5) * (HEIGHT - BASE) / nz
    for i in range(nt):
        t = 2 * math.pi * i / nt
        c, s = math.cos(t), math.sin(t)
        pts.append((rm * c, rm * s, z)); uv.append((c, s, rm + z)); kind.append(0)
        hu, hz = math.pi * rm / nt, (HEIGHT - BASE) / nz / 2
        vol.append(4 * hu * hz * WALL)
        frame.append(((-s * hu, c * hu, 0), (0, 0, hz), (c * WALL / 2, s * WALL / 2, 0)))
half = STEP / 2
rings = round((R_OUT - 0.0005) / STEP)
for layer in range(2):
    z = RAD if layer == 0 else BASE - RAD
    for r in range(rings):
        rr = (r + .5) * R_OUT / rings
        n = max(1, round(2 * math.pi * rr / STEP))
        for i in range(n):
            t = 2 * math.pi * (i + .5 * (r % 2)) / n
            c, s = math.cos(t), math.sin(t)
            q = min(rr, R_OUT - RAD)
            pts.append((q * c, q * s, z)); uv.append((c, s, rr)); kind.append(1 + layer)
            hr, hu = R_OUT / rings / 2, math.pi * rr / n
            vol.append(4 * hr * hu * BASE / 2)
            frame.append(((-s * hu, c * hu, 0), (c * hr, s * hr, 0), (0, 0, (-1 if layer == 0 else 1) * BASE / 4)))
pts, uv, vol, kind, frame = map(np.array, (pts, uv, vol, kind, frame))
m = vol * RHO

# At the hit: leaning, landing on the rim of the base
tilt = motion.TILT_HIT
Ry = np.array([[math.cos(tilt), 0, math.sin(tilt)], [0, 1, 0], [-math.sin(tilt), 0, math.cos(tilt)]])
hit_pt = pts[np.argmin((pts @ Ry.T)[:, 2])]

# Shard cells: Voronoi seeds, dense at the hit and coarse far away
near = np.linalg.norm(pts - hit_pt, axis=1)
flat = np.c_[uv[:, :2] * uv[:, 2:3], np.zeros(len(uv))]
w = m / (0.012 + near) ** 1.6
layer0 = kind < 2
w[~layer0] = 0
seeds = rng.choice(len(pts), a.cells, replace=False, p=w / w.sum())


def path(i):
    """Distance along the glass skin from every point to seed i."""
    ds = rm * np.arccos(np.clip(uv[:, 0] * uv[i, 0] + uv[:, 1] * uv[i, 1], -1, 1))
    wall_p, wall_s = kind == 0, kind[i] == 0
    flat_d = np.hypot(*(flat[:, :2] - flat[i, :2]).T)
    on_wall = np.hypot(ds, uv[:, 2] - uv[i, 2])
    return np.where(wall_p & wall_s, on_wall, np.where(wall_p != wall_s, np.minimum(flat_d, on_wall + 1e-3), flat_d))


best, cell = np.full(len(pts), 1e9), np.zeros(len(pts), int)
for k, i in enumerate(seeds):
    # a small random head start per seed, so cracks curve and pieces differ in size
    dd = path(i) + 0.0004 * rng.standard_normal()
    closer = dd < best
    best[closer], cell[closer] = dd[closer], k
_, cell = np.unique(cell, return_inverse=True)
order = np.argsort(cell, kind="stable")
pts, kind, frame, m, cell = pts[order], kind[order], frame[order], m[order], cell[order]
nb, npt = cell.max() + 1, len(pts)

M = np.bincount(cell, m)
com = np.stack([np.bincount(cell, m * pts[:, k]) for k in range(3)], 1) / M[:, None]
loc = pts - com[cell]
I = np.zeros((nb, 3, 3))
r2 = (loc ** 2).sum(1) + 0.4 * RAD ** 2 * 2.5
for x in range(3):
    for y in range(3):
        I[:, x, y] = np.bincount(cell, m * ((r2 if x == y else 0) - loc[:, x] * loc[:, y]))
Iinv = np.linalg.inv(I)

# Bonds between neighboring points of different cells
links = []
grid = {}
S = 1.5 * STEP
for i, p in enumerate(np.floor(pts / 0.0045).astype(int)):
    grid.setdefault(tuple(p), []).append(i)
reach = lambda i, j: 0.0045 if kind[i] + kind[j] == 3 and kind[i] else S
for (x, y, z), mine in grid.items():
    others = np.array([j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                       for j in grid.get((x + dx, y + dy, z + dz), ())])
    for i in mine:
        o = others[(others > i) & (cell[others] != cell[i])]
        dist = np.linalg.norm(pts[o] - pts[i], axis=1)
        links += [(i, j) for j, dd in zip(o, dist) if dd < reach(i, j)]
links = np.array(links, dtype=np.int32)
# Each crack edge has straight and diagonal links: share its area among them
thick = np.where(kind[links].min(1) == 0, WALL, BASE / 2)
area = STEP * thick / 2.6
me = 1 / (1 / M[cell[links[:, 0]]] + 1 / M[cell[links[:, 1]]])
lk = np.minimum(0.01 * me / a.dt ** 2, 2e5)
lE = GC * area * a.tough

# State at the hit
s0 = -1e-4
(shift, lean) = motion.fall(s0)
Ry = np.array([[math.cos(lean), 0, math.sin(lean)], [0, 1, 0], [-math.sin(lean), 0, math.cos(lean)]])
glass_com = (m[:, None] * pts).sum(0) / m.sum()
lift = RAD - ((pts - glass_com) @ Ry.T)[:, 2].min()
X = (com - glass_com) @ Ry.T + np.array([0, 0, lift - motion.V_HIT * s0])
Q = np.tile([math.cos(lean / 2), 0, math.sin(lean / 2), 0], (nb, 1))
W = np.tile([0, motion.SPIN, 0.0], (nb, 1))
V = np.array([motion.SLIDE, 0, -motion.V_HIT]) + np.cross(W, X - np.array([0, 0, lift - motion.V_HIT * s0]))

so = HERE / "build" / "solver.so"
so.parent.mkdir(exist_ok=True)
subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", str(HERE / "solver.c"), "-o", str(so), "-lm"], check=True)
lib = ctypes.CDLL(str(so))
every = round(1 / RATE / a.dt)
dt = 1 / RATE / every
steps = round(a.seconds * RATE) * every
frames = steps // every + 1
out, broken = np.zeros((frames, nb, 7), np.float32), np.zeros(frames, np.int32)
alive, stats = np.ones(len(links), np.int32), np.zeros(4)
P = lambda x, t: np.ascontiguousarray(x, dtype=t)
keep = [P(cell, np.int32), P(loc, float), P(pts, float), P(M, float), P(Iinv, float), P(X, float), P(Q, float), P(V, float), P(W, float), links, P(lk, float), P(lE, float)]
ptr = [k.ctypes.data_as(ctypes.c_void_p) for k in keep]
D = ctypes.c_double
print(f"wall {WALL * 1e3:.2f} mm, mass {M.sum() * 1e3:.1f} g, {npt} points, {nb} cells ({M.min() * 1e3:.3f}-{M.max() * 1e3:.2f} g), {len(links)} bonds, "
      f"energy at hit {0.5 * M.sum() * (motion.V_HIT ** 2 + motion.SLIDE ** 2):.2f} J, energy to break every bond {lE.sum():.3f} J", flush=True)
t0 = time.time()
n = lib.simulate(int(nb), npt, len(links), *ptr, alive.ctypes.data_as(ctypes.c_void_p), D(RAD), D(MU), D(REST), D(motion.G), D(dt),
                 ctypes.c_long(steps), ctypes.c_long(every), out.ctypes.data_as(ctypes.c_void_p), broken.ctypes.data_as(ctypes.c_void_p),
                 stats.ctypes.data_as(ctypes.c_void_p), a.threads)

root = np.arange(nb)
def find(i):
    while root[i] != i:
        root[i] = root[root[i]]; i = root[i]
    return i
for i, j in cell[links[alive == 1]]:
    root[find(i)] = find(j)
piece = np.unique([find(i) for i in range(nb)], return_inverse=True)[1]
np.savez_compressed(a.out, state=out, rate=RATE, start=s0, mass=M, piece=piece, cell=cell, loc=loc.astype(np.float32),
                    frame=frame.astype(np.float32), kind=kind, rest=pts.astype(np.float32), com=com, glass_com=glass_com, lift=lift, radius=RAD, broken=broken)
pm = np.sort(np.bincount(piece, M))[::-1] * 1e3
print(f"{time.time() - t0:.0f} s, {steps} steps, finite: {np.isfinite(out).all()}. Deepest overlap: floor {stats[0] * 1e3:.2f} mm, pieces {stats[1] * 1e3:.2f} mm")
print(f"{len(pm)} pieces, biggest (g): {' '.join(f'{x:.1f}' for x in pm[:8])}; under 0.1 g: {(pm < .1).sum()}; energy spent on cracks {stats[2]:.3f} J")
