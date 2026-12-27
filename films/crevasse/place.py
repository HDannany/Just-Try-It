"""Sizes and shapes of the place, in meters. x right, y forward to the team, z up; (0, 0, 0) is the snow where I start.

The ground is one sheet of points swept along y: near snow, over the lip, down one wall, up the other, far snow.
Large shapes come from USGS elevation data (Mount Baker), snow relief from scanned height maps.
"""
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
A = HERE / "assets"
GAP = (1.6, 5.5)                    # near and far edge at the ladder
RUNG = 0.30                         # between rungs
RUNG_1 = 1.75                       # y of the first rung over the gap
LADDER_Z = 0.055                    # rail center above the snow
SITE = (820, 880)                   # cell in dem/baker.npy: gentle glacier north-west of the summit
HEADING = 84.0                      # compass direction of +y; the summit lies at 106 degrees, right of the ladder
CELL = (6.8, 10.29)                 # meters per cell, east and south


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


_P = np.random.default_rng(7).permutation(256)
_P = np.concatenate([_P, _P, _P]).astype(np.int32)
_G = np.random.default_rng(8).normal(size=(256, 3)).astype(np.float32)
_G /= np.linalg.norm(_G, axis=1, keepdims=True)


def noise(x, y, z=0.0):
    """Gradient noise, about -0.8 to 0.8, one feature per unit."""
    x, y, z = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32), np.asarray(z, np.float32))
    xi, yi, zi = (np.floor(v).astype(np.int32) for v in (x, y, z))
    xf, yf, zf = x - xi, y - yi, z - zi
    xi, yi, zi = xi & 255, yi & 255, zi & 255
    f = lambda t: t * t * t * (t * (6 * t - 15) + 10)
    u, v, w = f(xf), f(yf), f(zf)
    out = 0
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                g = _G[_P[_P[_P[xi + i] + yi + j] + zi + k]]
                d = g[..., 0] * (xf - i) + g[..., 1] * (yf - j) + g[..., 2] * (zf - k)
                out = out + d * (u if i else 1 - u) * (v if j else 1 - v) * (w if k else 1 - w)
    return out * 1.5


def fbm(x, y, z=0.0, octaves=4, gain=0.5):
    return sum(gain ** o * noise(x * 2 ** o + 17 * o, y * 2 ** o - 9 * o, z * 2 ** o + 5 * o) for o in range(octaves))


def ridged(x, y, z=0.0, octaves=3):
    return sum(0.5 ** o * (1 - 2 * np.abs(noise(x * 2 ** o + 3 * o, y * 2 ** o, z * 2 ** o + 7 * o))) for o in range(octaves))


class Scan:
    """A scanned height map that repeats every `size` meters; mean 0, spread 1."""

    def __init__(self, name, size, blur=0):
        im = cv2.imread(str(next((A / name).glob("*isplacement.*"))), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        im = cv2.resize(im, (2048, 2048), interpolation=cv2.INTER_AREA)
        if blur:
            im = cv2.GaussianBlur(im, (0, 0), blur, borderType=cv2.BORDER_REFLECT)
        self.im, self.size = (im - im.mean()) / im.std(), size

    def __call__(self, x, y):
        u, v = np.asarray(x) / self.size * 2048, np.asarray(y) / self.size * 2048
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        a, b = (u - i), (v - j)
        p = lambda di, dj: self.im[(j + dj) % 2048, (i + di) % 2048]
        return (p(0, 0) * (1 - a) + p(1, 0) * a) * (1 - b) + (p(0, 1) * (1 - a) + p(1, 1) * a) * b


_dem = None


def dem(x, y):
    """Real ground height at local x, y, relative to the site."""
    global _dem
    if _dem is None:
        _dem = np.load(A / "dem" / "baker.npy").astype(np.float32)
    h = np.radians(HEADING)
    east = np.asarray(x) * np.cos(h) + np.asarray(y) * np.sin(h)
    south = np.asarray(x) * np.sin(h) - np.asarray(y) * np.cos(h)
    c = (SITE[1] + east / CELL[0]).astype(np.float32)
    r = (SITE[0] + south / CELL[1]).astype(np.float32)
    s = c.shape
    v = cv2.remap(_dem, np.atleast_2d(c), np.atleast_2d(r), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return v.reshape(s) - _dem[SITE]


_scan = {}


def scan(name, size, blur=0):
    k = (name, size, blur)
    if k not in _scan:
        _scan[k] = Scan(*k)
    return _scan[k]


def path_mask(x, y):
    """1 on the trodden path: around the ladder's near end and away from its far end."""
    c = 0.10 * np.sin(y * 0.5) * smooth(y, 6, 9) - 0.016 * np.maximum(y - 7, 0) ** 1.25
    near = np.exp(-((x / 0.75) ** 2)) * smooth(y, -5, -3) * (1 - smooth(y, 1.5, 1.9))
    far = np.exp(-(((x - c) / 0.42) ** 2)) * smooth(y, 5.6, 6.8)
    camp = np.exp(-(((x + .1) / 1.5) ** 2 + ((y - 17.0) / 1.3) ** 2) ** 2)              # trampled where the team waits
    return np.maximum.reduce([near, far, camp])


def ground(x, y):
    """Snow height without the crevasse."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    r = np.hypot(x, y)
    base = dem(x, y) * smooth(r, 14, 70)
    base = base + 0.055 * np.maximum(y - 6.0, 0) * (1 - smooth(r, 30, 90))      # gentle rise beyond the gap
    base = base + 0.42 * fbm(x * .17 + 3, y * .17, octaves=3) * smooth(np.abs(x), .4, 3.5)
    base = base + 0.05 * np.abs(fbm(x * .5, y * .5 + 4, octaves=3)) * smooth(np.abs(x), .3, 1.3)      # hummocks
    drift = 0.05 * scan("snow_field_aerial", 80.0, 3)(x + 25, y + 31)           # scanned wind drifts, true size
    sast = 0.030 * ridged(x * .9 + .5 * y, y * 2.6 - .4 * x, octaves=3) * smooth(fbm(x * .3, y * .3 + 9), -.2, .35)
    p = path_mask(x, y)
    fine = 0.012 * scan("snow_02", 2.0)(x, y)
    lumps = p * (0.045 * fbm(x * 4, y * 4, octaves=4) + 0.016 * np.abs(noise(x * 9, y * 9)) + .010 * np.abs(noise(x * 21, y * 21)) - 0.06)
    crust = .012 * np.abs(fbm(x * 7, y * 7, 2.0, octaves=4)) + .010 * ridged(x * 1.6 + y, y * 5 - x, octaves=4) * smooth(noise(x * .5, y * .5, 4), -.3, .3)
    z = base + (drift + sast) * (1 - .8 * p) * smooth(r, .8, 3) + fine + lumps + crust
    # the ladder lies in a trodden trench
    t = (1 - smooth(np.abs(x), .27, .62)) * smooth(y, -.4, .3) * (1 - smooth(y, 6.9, 7.5))
    return z * (1 - t) + t * (np.minimum(z, .0) * .4 + .010 * fbm(x * 9, y * 9, octaves=3) - .012)


def edges(x):
    """y of the near and far lip along the crevasse. It widens to the left and closes to the right."""
    x = np.asarray(x, np.float64)
    away = smooth(np.abs(x), .35, 1.8)
    near = GAP[0] + away * (0.95 * noise(x * .42, 4.2) + .32 * noise(x * 1.3, 1.1)) + .09 * noise(x * 3.1, 3) + .03 * noise(x * 8, 3)
    far = GAP[1] + away * (1.7 * noise(x * .30, 8.7) + .75 * noise(x * .9, 6.1)) + .16 * noise(x * 2.3, 5) + .05 * noise(x * 7, 5)
    near = near + .22 * np.maximum(x - 1.5, 0) - .10 * np.maximum(-x - 1.5, 0)
    far = far - .10 * np.maximum(x - 2, 0) + .30 * np.maximum(-x - 2, 0)
    return near, np.maximum(far, near + .7)


DEPTH = 24.0


def chunks(x, y, seed):
    """Broken faces: every cell of a random pattern is its own tilted plane. Also returns the distance to the next cell."""
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    best, second = np.full(np.shape(x), 9.0), np.full(np.shape(x), 9.0)
    val = np.zeros(np.shape(x))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            h = _P[_P[_P[(xi + i) & 255] + ((yi + j) & 255)] + seed]
            cx, cy = xi + i + .5 + .45 * _G[h, 0], yi + j + .5 + .45 * _G[h, 1]
            dx, dy = x - cx, y - cy
            d = np.hypot(dx, dy)
            v = .55 * _G[h, 2] + .8 * _G[_P[h], 0] * dx + .8 * _G[_P[h], 1] * dy
            new = d < best
            second = np.where(new, best, np.minimum(second, d))
            val = np.where(new, v, val); best = np.minimum(best, d)
    return val, second - best


def wall(x, d, far):
    """How far the wall stands out toward the gap at depth d, before the lip is rounded; and how snowy it is."""
    k = 11.0 if far else 0.0
    layer = .55 + .30 * noise(x * .7, k) + .12 * noise(x * 2.3, k + 1)           # thickness of the snow on top
    snow = 1 - smooth(d, layer * .8, layer * 1.25)
    band = d * 1.0 + .55 * noise(x * .22, d * .3, k) + .05 * noise(x * .9, d * .8, k)
    saw = (band * 1.35) % 1.0                                                   # broken ledges: slow out, sharp back
    ledge = (saw - .5) * smooth(1 - saw, 0, .14) * (.6 + 1.1 * noise(x * .6, np.floor(band * 1.35) * 3.7, k))
    ribs = ridged(x * .42, d * .10, k + 3, octaves=3)                            # upright buttresses
    blocks = noise(x * .35, d * .30, k + 3) + .55 * noise(x * .95, d * .7, k + 5)
    lean = (.20 if far else .10) * np.maximum(d - .9, 0)
    ice = .20 * ledge + .30 * ribs * smooth(d, .5, 2) + .85 * blocks * smooth(d, .4, 2.2) + .10 * fbm(x * 2.2, d * 4, k, octaves=5) + .07 * np.abs(noise(x * 2.1, d * 3.1, k + 9))
    u, w = x * .75 + .25 * noise(x * .9, d * .9, k + 7), d * .95 + .25 * noise(x * .8, d * .8, k + 8)
    c1, e1 = chunks(u, w, 3 + int(k))
    c2, e2 = chunks(u * 2.7, w * 2.3, 40 + int(k))
    ice = ice + (.24 * c1 + .09 * c2 - .07 * (1 - smooth(e1, 0, .10))) * smooth(d, .5, 1.4)
    crumb = .20 * fbm(x * 1.5, d * 1.8, k + 1, octaves=3) + .06 * np.abs(fbm(x * 6, d * 6, k + 2, octaves=4))
    # old snow breaks in thin layers and small lumps
    q = d * 11 + .9 * noise(x * 1.1, d * .8, k + 4)
    c3, e3 = chunks(x * 9 + 2 * noise(x * 3, d * 3, k), d * 12, 90 + int(k))
    crumb = crumb + (.060 * noise(q, x * .6, k + 6) + .075 * c3 - .045 * (1 - smooth(e3, 0, .16)) + .070 * fbm(x * 11, d * 14, k + 8, octaves=4) + .16 * fbm(x * 3.1, d * 3.6, k + 7, octaves=3)) * smooth(d, .05, .22)
    return lean - .34 * smooth(d, layer * .7, layer * 1.4) + ice * (1 - snow) + crumb * snow, snow


def grow(a, b, step, rate):
    """Points from a to b whose spacing starts at step and grows."""
    out, s = [a], step
    while out[-1] < b:
        out.append(out[-1] + s)
        s *= rate
    return np.array(out)


def sheet(step=0.012):
    """The ground as a grid: positions (rows, columns, 3) and ice depth. step is the finest spacing."""
    half = grow(0, 75, step, 1 + step * .42)
    x = np.concatenate([-half[:0:-1], half])
    yn, yf = edges(x)
    near = 1 - grow(0, 14, step, 1 + step * .35)[::-1] / 14 * 1.0                # 0 far behind .. 1 at the lip
    down = grow(0, DEPTH, step * .8, 1 + step * .22)
    up = down[::-1]
    out = grow(0, 95, step, 1 + step * .30)
    rows, depth, snow = [], [], []
    R = .10                                                                     # rounding of the lip
    for t in near[:-1]:
        y = -13 + t * (yn - R + 13)
        rows.append(np.stack([x, y, ground(x, y)], 1)); depth.append(np.zeros_like(x)); snow.append(np.ones_like(x))
    for far, ds in ((0, down), (1, up)):
        lip = yf if far else yn
        zlip = ground(x, lip + (R if far else -R))
        for d in ds:
            w, s = wall(x, d, far)
            w = w * smooth(d, 0, .30)
            a = min(d / (R * 1.57), 1) * np.pi / 2
            rnd = R * np.sin(a)
            z = zlip - R * (1 - np.cos(a)) - max(d - R * 1.57, 0)
            y = (lip + R - rnd - w) if far else (lip - R + rnd + w)
            rows.append(np.stack([x, y, z], 1)); depth.append(np.full_like(x, d)); snow.append(s)
    for t in out[1:]:
        y = yf + R + t
        rows.append(np.stack([x, y, ground(x, y)], 1)); depth.append(np.zeros_like(x)); snow.append(np.ones_like(x))
    return np.array(rows, np.float32), np.array(depth, np.float32), np.array(snow, np.float32)


def mountains(cell=9.0):
    """Real terrain around, with a hole where the sheet lies. Returns grid positions and rock amount."""
    x = np.arange(-6500, 6500, cell * 1.6)
    y = np.concatenate([np.arange(-400, 60, 12), 60 + np.cumsum(np.linspace(3, 26, 520))])
    X, Y = np.meshgrid(x, y)
    # finer columns in front of the camera: bend x so spacing grows with distance from the axis
    X = np.sign(X) * (np.abs(X) / 6500) ** 1.7 * 6500
    X = X * np.clip((np.abs(Y) + 250) / 3500, .06, 1.6)
    Z = dem(X, Y)
    r = np.hypot(X, Y)
    e = 12.0
    slope = np.hypot(dem(X + e, Y) - dem(X - e, Y), dem(X, Y + e) - dem(X, Y - e)) / (2 * e)
    detail = fbm(X / 60, Y / 60, Z / 60, octaves=5)
    rock = smooth(slope + .34 * fbm(X / 45, Y / 45, Z / 30, octaves=4), .70, .95)
    crag = ridged(X / 38, Y / 38, Z / 22, octaves=4)
    Z = Z + smooth(r, 100, 500) * (3.0 * detail + rock * 7 * crag)
    inside = (np.abs(X) < 60) & (Y > -10) & (Y < 80)
    Z = np.where(inside, Z - 80, Z)
    return np.stack([X, Y, Z], -1).astype(np.float32), rock.astype(np.float32)


def seracs(n=90, seed=5):
    """Broken ice towers on the slope ahead: list of (vertices, faces)."""
    rng, out = np.random.default_rng(seed), []
    k = 26
    a = np.linspace(-1, 1, k)
    for i in range(n):
        far = rng.uniform(0, 1) ** .8
        y = 130 + 260 * far
        x = (rng.normal(.10, .17)) * y
        w, d, h = rng.uniform(5, 13), rng.uniform(5, 12), rng.uniform(9, 24) * (1.15 - .5 * abs(x / y - .10) / .3)
        V, F, c = [], [], 0
        for ax in range(3):
            for s in (-1, 1):
                if ax == 2 and s < 0:
                    continue
                u, v = np.meshgrid(a, a, indexing="ij")
                p = np.empty((k, k, 3)); p[..., ax] = s; p[..., (ax + 1) % 3] = u * s; p[..., (ax + 2) % 3] = v
                V.append(p.reshape(-1, 3))
                g = np.arange(k * k).reshape(k, k) + c; c += k * k
                F.append(np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4))
        V = np.concatenate(V)
        r = np.linalg.norm(V, axis=1, keepdims=True)
        V = V * (.80 + .20 / r * 1.3)
        V = V * (w / 2, d / 2, h / 2)
        q = V / 5.0 + i * 7.3
        dis = np.stack([fbm(*(q + o).T, octaves=4) for o in (0, 31, 67)], 1)
        cut = np.stack([ridged(*(q * .7 + o).T, octaves=3) for o in (11, 43, 5)], 1)
        V = V + dis * (1.9, 1.9, 1.3) + cut * (.9, .9, .3)
        t = rng.uniform(0, 6.28); lean = rng.normal(0, .12, 2)
        V[:, 0] += lean[0] * V[:, 2]; V[:, 1] += lean[1] * V[:, 2]
        V = np.stack([V[:, 0] * np.cos(t) - V[:, 1] * np.sin(t), V[:, 0] * np.sin(t) + V[:, 1] * np.cos(t), V[:, 2]], 1)
        out.append((V + (x, y, float(dem(np.array([x]), np.array([y]))[0]) + h * .22), np.concatenate(F)))
    return out
