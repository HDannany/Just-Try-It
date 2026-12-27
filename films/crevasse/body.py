"""The body, built on Blender Studio's human base meshes: gloved hands that really close, sleeves, trousers, boots.

Hand space (right hand): fingers along -z, back of the hand toward -y, thumb toward +x, meters.
A closed hand holds a rope that runs along x through GRIP.
"""
import numpy as np
import bpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLEND = HERE / "assets" / "body" / "human_base_meshes_bundle.blend"


def px(p):
    return (.0188 + (p[0] - 250) * .00064, -.0633 - (p[1] - 250) * .00064)


# joints in x, z, read off a front view of the mesh: knuckle, middle joint, end joint, tip
FINGERS = {
    "index": [(262, 300), (287, 380), (298, 415), (306, 440)],
    "middle": [(235, 292), (240, 390), (246, 432), (251, 465)],
    "ring": [(200, 290), (200, 378), (202, 418), (203, 447)],
    "pinky": [(172, 285), (152, 350), (146, 380), (142, 405)],
}
THUMB = [(280, 180), (315, 235), (340, 283), (362, 320)]
GRIP = np.array([.004, .029, -.082])


def load(name):
    with bpy.data.libraries.load(str(BLEND)) as (a, b):
        b.objects = [name]
    o = b.objects[0]
    m = o.data
    v = np.empty(len(m.vertices) * 3, np.float32); m.vertices.foreach_get("co", v)
    f = [tuple(p.vertices) for p in m.polygons]
    bpy.data.objects.remove(o)
    return v.reshape(-1, 3).astype(float), f


def smoothing(v, f, n, k=.5, keep=None):
    e = np.array(sorted({tuple(sorted((p[i], p[i - 1]))) for p in f for i in range(len(p))}))
    cnt = np.bincount(e.ravel(), minlength=len(v))[:, None]
    for _ in range(n):
        s = np.zeros_like(v)
        np.add.at(s, e[:, 0], v[e[:, 1]]); np.add.at(s, e[:, 1], v[e[:, 0]])
        d = k * (s / cnt - v)
        v = v + (d if keep is None else d * keep[:, None])
    return v


def normals(v, f):
    n = np.zeros_like(v)
    for p in f:
        c = np.cross(v[p[2]] - v[p[0]], v[p[-1]] - v[p[1]])
        for i in p:
            n[i] += c
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def turn(v, center, axis, angle):
    """Rotate each row of v about center + axis by its own angle (radians)."""
    k = axis / np.linalg.norm(axis)
    d, c, s = v - center, np.cos(angle)[:, None], np.sin(angle)[:, None]
    return center + d * c + np.cross(k, d) * s + k * (d @ k)[:, None] * (1 - c)


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def chain(v, xz):
    """3D joints: x and z given, y from the middle of the flesh there."""
    out = []
    for x, z in map(px, xz):
        d = np.hypot(v[:, 0] - x, v[:, 2] - z)
        near = v[d < .012] if (d < .012).sum() > 3 else v[np.argsort(d)[:6]]
        out.append((x, (near[:, 1].min() + near[:, 1].max()) / 2, z))
    return np.array(out)


def along(v, J):
    """Distance along the joint chain for each vertex, and distance from it."""
    best, s, base = np.full(len(v), 9.0), np.zeros(len(v)), 0.0
    for i, (a, b) in enumerate(zip(J[:-1], J[1:])):
        L = np.linalg.norm(b - a); u = (b - a) / L
        t = (v - a) @ u
        tc = np.clip(t, None if i == 0 else 0, None if i == len(J) - 2 else L)
        d = np.linalg.norm(v - a - tc[:, None] * u, axis=1)
        m = d < best
        best[m], s[m] = d[m], base + tc[m]
        base += L
    return s, best


def hand(curl=(62, 92, 48), thumb=(28, 24, 34), spread=.55, pad=.0055):
    """A gloved right hand. Returns vertices, faces and the open-hand position of each vertex (for the leather pattern)."""
    v, f = load("Hand  - Realistic")
    J = {k: chain(v, p) for k, p in FINGERS.items()}
    T = chain(v, THUMB)
    v = smoothing(v, f, 3, .45)                                    # a glove hides nails and creases
    v = v + normals(v, f) * pad
    rest = v.copy()
    names = list(J)
    S, D = zip(*(along(v, J[k]) for k in names))
    S, D = np.array(S), np.array(D)
    ts, td = along(v, T)
    owner = D.argmin(0)
    is_thumb = (td < D.min(0)) & (rest[:, 0] > px((285, 0))[0] - .1 * (rest[:, 2] + .05))
    out = v.copy()
    for i, k in enumerate(names):
        m = (owner == i) & ~is_thumb
        if not m.any():
            continue
        q, s = v[m], S[i][m]
        L = np.cumsum([0] + [np.linalg.norm(b - a) for a, b in zip(J[k][:-1], J[k][1:])])
        u = J[k][3] - J[k][0]
        side = np.cross(u, (0, 1, 0)); side /= np.linalg.norm(side)
        axis = side if np.cross(side, u)[1] > 0 else -side         # curls toward the palm (+y)
        extra = {"index": -4, "middle": 0, "ring": 3, "pinky": 6}[k]
        for j in (2, 1, 0):
            r = .010 if j else .014
            a = np.radians(curl[j] + extra) * ramp(s, L[j] - r, L[j] + r)
            q = turn(q, J[k][j] + np.array((0, .004 if j else 0, 0)), axis, a)
        fan = -np.arctan2(u[0], -u[2]) * spread                    # fingers close side by side
        q = turn(q, J[k][0], np.array((0., 1, 0)), fan * ramp(s, L[0] - .014, L[0] + .014) * -1)
        out[m] = q
    q, s = v[is_thumb], ts[is_thumb]
    L = np.cumsum([0] + [np.linalg.norm(b - a) for a, b in zip(T[:-1], T[1:])])
    u = T[3] - T[0]
    bend = np.cross(np.array((-.75, .65, -.2)), u); bend = -bend / np.linalg.norm(bend)
    for j in (2, 1, 0):
        q = turn(q, T[j], bend, np.radians(thumb[j]) * ramp(s, L[j] - .014, L[j] + .014))
    out[is_thumb] = q
    keep = np.exp(-((rest[:, 2] + .092) / .022) ** 2) * .8 + .12
    out = smoothing(out, f, 5, .5, keep)
    return out, f, rest


def rows_mesh(rows, close=True):
    """Join rings of equal length to faces."""
    r, c = len(rows), len(rows[0])
    i = np.arange(r * c).reshape(r, c)
    j = np.roll(i, -1, 1) if close else i[:, 1:]
    k = i if close else i[:, :-1]
    return np.concatenate(rows).reshape(-1, 3), np.stack([k[:-1], j[:-1], j[1:], k[1:]], -1).reshape(-1, 4)


def frames_along(P, up=(0, 0, 1)):
    """Directions along a polyline: tangent, side, normal, without twist jumps."""
    P = np.asarray(P, float)
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    n = np.asarray(up, float)
    N = []
    for t in T:
        n = n - t * (n @ t)
        if np.linalg.norm(n) < 1e-6:
            n = np.cross(t, (1, 0, 0))
        n = n / np.linalg.norm(n); N.append(n)
    N = np.array(N)
    return T, np.cross(T, N), N


def pipe(P, r, around=12, up=(0, 0, 1)):
    P = np.asarray(P, float); T, S, N = frames_along(P, up)
    a = np.arange(around) / around * 2 * np.pi
    r = np.broadcast_to(np.asarray(r, float), (len(P),))
    rows = [p + rr * (np.outer(np.cos(a), s) + np.outer(np.sin(a), n)) for p, s, n, rr in zip(P, S, N, r)]
    v, f = rows_mesh(rows)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    rest = np.stack([np.tile(a, len(P)) * r.mean(), np.repeat(d, around), np.zeros(len(P) * around)], 1)
    return v, f, rest


def bezier(points, n=60):
    """Smooth curve through the given points (Catmull-Rom)."""
    P = np.asarray(points, float)
    P = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
    out = []
    for i in range(1, len(P) - 2):
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        a, b, c, d = P[i - 1:i + 3]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.concatenate(out + [P[-2][None]])


_cloth = None


def limb_cloth(kind, P, up=(0, 0, 1), wide=1.0, tuck=0, knee=0):
    """The simulated sleeve or trouser leg laid along the polyline P."""
    global _cloth
    if _cloth is None:
        _cloth = np.load(HERE / "sim" / "cloth.npz")
    v, f, r = (_cloth[f"{kind}_{k}"] for k in "vfr")
    v = v.copy()
    if kind == "sleeve":
        v[:, :2] *= (.60 + .40 * ramp(v[:, 2], .02, .26))[:, None]                # the cuff is drawn in over the glove
    if knee:                                                                   # a bent knee: the tube closes in a dome, 1 at its start, 2 at its end
        u = np.clip((v[:, 2] if knee == 1 else 1 - v[:, 2]) / .13, 0, 1)
        v[:, :2] *= ((1.12 if knee == 1 else 1.0) * np.sqrt(np.maximum(1 - (1 - u) ** 2, 0)))[:, None]
    if tuck:                                                                   # the armhole narrows into the jacket
        v[:, :2] *= (1 - .42 * ramp(v[:, 2], .84, 1.0))[:, None]
    if kind == "leg" and knee != 1:
        v[:, :2] *= (.72 + .28 * ramp(v[:, 2], .02, .20))[:, None]                 # drawn in around the boot
    P = np.asarray(P, float); T, S, N = frames_along(P, up)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); d /= d[-1]
    z = v[:, 2]
    at = lambda A: np.stack([np.interp(z, d, A[:, k]) for k in range(3)], 1)
    w = at(P) + wide * (v[:, :1] * at(S) + v[:, 1:2] * at(N))
    over = np.where(z < 0, z, np.where(z > 1, z - 1, 0))[:, None] * np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    return w + over * at(T), f, np.concatenate([r, np.zeros((len(r), 1))], 1)


# ---------------------------------------------------------------- boot and crampon; y to the toe, z up, origin under the heel

def outline(front, w, n=72):
    """Foot-shaped closed curve from heel (0) to toe (front)."""
    a = np.arange(n) / n * 2 * np.pi
    y = front / 2 - np.cos(a) * front / 2
    u = np.clip(y / .30, 0, 1)
    half = w * (.70 + .32 * ramp(u, .15, .62) - .06 * ramp(u, .75, 1))
    s = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .62
    return np.stack([half * s + .008 * np.sin(np.pi * u), y], 1)


def boot():
    """Parts of a left/right-neutral mountain boot: dict name -> (vertices, faces, rest)."""
    z = [0, .004, .018, .030, .034, .046, .060, .074, .086, .100, .116, .135, .160, .190, .220, .250]
    front = [.292, .302, .304, .300, .298, .296, .286, .262, .236, .214, .197, .184, .174, .170, .170, .172]
    width = [.050, .053, .054, .053, .050, .050, .049, .048, .046, .045, .0445, .044, .044, .046, .049, .052]
    zz = np.concatenate([np.linspace(a, b, 5, endpoint=False) for a, b in zip(z[:-1], z[1:])] + [[z[-1]]])
    F, W = np.interp(zz, z, front), np.interp(zz, z, width)
    k = np.ones(5) / 5
    F = np.convolve(np.pad(F, 2, "edge"), k, "valid"); W = np.convolve(np.pad(W, 2, "edge"), k, "valid")
    rows = []
    for h, fr, w in zip(zz, F, W):
        o = outline(fr, w)
        back = .012 * np.sin(np.clip((h - .03) / .22, 0, 1) * np.pi) + .010 * ramp(h, .2, .25)
        o[:, 1] += back * (1 - np.clip(o[:, 1] / .1, 0, 1))
        rows.append(np.column_stack([o, np.full(len(o), h)]))
    n = len(rows[0])
    top = rows[-1]; bottom = rows[0]
    rows = [bottom * (0, 0, 1) + (0, .15, 0)] + rows + [top * (.8, .8, 1) + (0, .02, -.012)]
    v, f = rows_mesh(rows)
    return v, f, v.copy()


def laces():
    out = []
    slope = lambda t: (np.interp(t, [0, .25, .5, .75, 1], [.262, .222, .194, .178, .172]), np.interp(t, [0, .25, .5, .75, 1], [.078, .101, .127, .160, .205]))
    n = 7
    for i in range(n):
        y0, z0 = slope(i / n); y1, z1 = slope((i + 1) / n)
        for s in (-1, 1):
            w = .023
            P = bezier([(-s * w, y0 - .006, z0 - .001), (-s * w * .4, y0 + .3 * (y1 - y0) + .005, z0 + .3 * (z1 - z0) + .006),
                        (s * w * .4, y0 + .7 * (y1 - y0) + .005, z0 + .7 * (z1 - z0) + .006), (s * w, y1 - .006, z1 - .001)], 8)
            out.append(pipe(P, .0021, 8))
    return join(out)


def join(parts):
    V, F, R, c = [], [], [], 0
    for v, f, r in parts:
        V.append(v); F.append(np.asarray(f) + c); R.append(r); c += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(R)


def plate(a, b, w, t, up=(0, 0, 1)):
    """A flat steel bar from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a; d /= np.linalg.norm(d)
    s = np.cross(d, up); s /= np.linalg.norm(s); n = np.cross(s, d)
    c = [a, b]
    rows = [np.array([p + s * x * w / 2 + n * y * t / 2 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) for p in c]
    rows = [rows[0].mean(0) + (rows[0] - rows[0].mean(0)) * .01] + rows + [rows[1].mean(0) + (rows[1] - rows[1].mean(0)) * .01]
    v, f = rows_mesh(rows)
    return v, f, v.copy()


def spike(a, tip, w, t, side):
    a, tip = np.asarray(a, float), np.asarray(tip, float)
    d = tip - a; s = np.asarray(side, float); s = s - d * (s @ d) / (d @ d); s /= np.linalg.norm(s)
    n = np.cross(d, s); n /= np.linalg.norm(n)
    ring = lambda p, k: np.array([p + s * x * w / 2 * k + n * y * t / 2 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    rows = [ring(a, 1), ring(a + d * .55, .8), ring(tip, .12), ring(tip, .01)]
    v, f = rows_mesh(rows)
    return v, f, v.copy()


def crampon():
    """Steel: front points, frame, down points, wire bails. Straps come separately."""
    st, P = [], []
    L = [(-.047, .262), (-.053, .205), (-.040, .150), (-.026, .118), (-.030, .070), (-.034, .020)]
    for s in (-1, 1):
        q = [(s * -x, y, -.003) for x, y in L]
        for a, b in zip(q[:-1], q[1:]):
            st.append(plate(a, b, .016, .004))
        st.append(plate((s * .047, .262, -.003), (s * .020, .296, -.002), .016, .004))
        st.append(spike((s * .020, .292, -.002), (s * .017, .345, -.022), .015, .004, (0, 0, 1)))
        for x, y in ((.050, .262), (.056, .210), (.043, .155), (.032, .068), (.036, .022)):
            st.append(spike((s * x, y, .004), (s * (x + .003), y + .004, -.034), .017, .003, (0, 1, 0)))
            st.append(plate((s * (x + .001), y - .010, .008), (s * (x + .001), y + .010, .008), .003, .020))
        st.append(plate((s * .054, .215, .004), (s * .056, .218, .045), .010, .003, (1, 0, 0)))
    st.append(plate((-.045, .206, -.003), (.045, .206, -.003), .014, .004))
    st.append(plate((-.034, .066, -.003), (.034, .066, -.003), .014, .004))
    wire = bezier([(-.056, .238, .010), (-.054, .270, .036), (-.034, .297, .046), (0, .307, .048), (.034, .297, .046), (.054, .270, .036), (.056, .238, .010)], 10)
    st.append(pipe(wire, .0026, 10))
    return join(st)


def straps():
    band = lambda Q, w: ribbon(bezier(Q, 14), w)
    a = band([(-.056, .222, .040), (-.050, .226, .078), (-.026, .234, .100), (0, .238, .104), (.026, .234, .100), (.050, .226, .078), (.056, .222, .040)], .019)
    b = band([(-.045, .02, .070), (-.052, .080, .095), (-.046, .150, .125), (-.022, .190, .143), (0, .196, .146), (.022, .190, .143), (.046, .150, .125), (.052, .080, .095), (.045, .02, .070)], .019)
    return join([a, b])


def ribbon(P, w, t=.0022):
    """A webbing strap whose flat side faces away from the boot."""
    P = np.asarray(P, float); c = np.array([0, .15, .06])
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = P - c; N -= T * (N * T).sum(1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True)
    S = np.cross(T, N)
    rows = [np.array([p + s * x * w / 2 + n * y * t for x, y in ((-1, 0), (1, 0), (1, 1), (-1, 1))]) for p, s, n in zip(P, S, N)]
    v, f = rows_mesh(rows)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return v, f, np.stack([np.tile((-w / 2, w / 2, w / 2, -w / 2), len(P)), np.repeat(d, 4), np.zeros(4 * len(P))], 1)


# ---------------------------------------------------------------- glove

def subdivide(v, f, rest, level):
    """Smooth subdivision of a mesh together with its rest positions."""
    out = []
    for q in (v, rest):
        m = bpy.data.meshes.new("tmp"); m.from_pydata(q.tolist(), [], [list(p) for p in f])
        o = bpy.data.objects.new("tmp", m); bpy.context.scene.collection.objects.link(o)
        md = o.modifiers.new("s", "SUBSURF"); md.levels = md.render_levels = level
        e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        a = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get("co", a)
        g = np.empty(len(e.polygons) * 4, np.int32); e.polygons.foreach_get("vertices", g)
        out.append(a.reshape(-1, 3).astype(float))
        bpy.data.objects.remove(o); bpy.data.meshes.remove(m)
    return out[0], g.reshape(-1, 4), out[1]


def quad_normals(v, f):
    c = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]])
    n = np.zeros_like(v)
    for k in range(4):
        np.add.at(n, f[:, k], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


_gloves = {}


def glove(name="grip", level=3, **pose):
    """Right glove with seams and folds: vertices, faces, rest, black (1 on the stretch fabric)."""
    if name in _gloves:
        return _gloves[name]
    from place import noise, fbm, ridged
    v, f, r = hand(**pose)
    v, f, r = subdivide(v, f, r, level)
    n, nr = quad_normals(v, f), quad_normals(r, f)
    if (nr[r[:, 2] < -.02][:, 1] * np.sign(r[r[:, 2] < -.02][:, 1] - r[r[:, 2] < -.02][:, 1].mean())).mean() < 0:
        n, nr = -n, -nr                                                       # point outward
    x, z = r[:, 0], r[:, 2]
    back = -nr[:, 1]
    # stretch fabric: back of the hand and the cuff
    e1 = np.minimum.reduce([(back - .10) * .030, z + .074 + .10 * (x - .01) ** 2 / .03, .012 - z, .045 - x + .35 * (z + .03)])
    cuff = (z - .026) * .5
    side = np.minimum((np.abs(nr[:, 0]) - .72) * .012, -.104 - z)               # black strips between the fingers
    field = np.maximum.reduce([e1, cuff, side]) + .0006 * noise(x * 90, z * 90)
    black = ramp(field, -.0005, .0005)
    # knuckle guard: a padded leather bar
    guard = np.exp(-((z + .086) / .012) ** 2) * ramp(back, .2, .6)
    q = r * 1000
    joint = np.exp(-((z + .125) / .010) ** 2) + np.exp(-((z + .160) / .008) ** 2) + .8 * np.exp(-((z - .010) / .018) ** 2) + .25
    fold = ridged(q[:, 0] / 26, q[:, 1] / 26, q[:, 2] / 8, octaves=3)
    soft = fbm(q[:, 0] / 22, q[:, 1] / 22, q[:, 2] / 22, octaves=3)
    seam = np.exp(-(field / .0009) ** 2) + .8 * np.exp(-((z + .100 + .06 * (x - .015)) / .0010) ** 2) * ramp(back, 0, .3)
    pipe_ = np.exp(-((np.abs(field) - .0022) / .0010) ** 2)
    d = .0011 * fold * np.minimum(joint, 1.3) + .0016 * soft + .0026 * guard - .0016 * seam + .0006 * pipe_ + .0006 * (1 - black)
    v = v + n * d[:, None]
    # wrist: elastic, then the gauntlet
    v = v - n * (.0035 * ramp(z, .044, .062))[:, None]
    w = np.exp(-((z - .036) / .007) ** 2)
    v = v - n * (.0030 * w + .0005 * w * np.sin(q[:, 0] * 2.6))[:, None]
    _gloves[name] = v, f, r, black
    return _gloves[name]


def seat(v, f, side, point, rope, elbow, grip=GRIP):
    """Put a closed hand on a rope: point and direction of the rope (toward the thumb), and where the elbow is.

    side is 1 for the right hand, -1 for the left. Returns placed vertices, faces and the wrist position and direction.
    """
    X = np.asarray(rope, float) / np.linalg.norm(rope)
    Z = np.asarray(elbow, float) - point
    Z -= X * (Z @ X); Z /= np.linalg.norm(Z)
    Y = np.cross(Z, X * side)
    R = np.stack([X, Y, Z], 1)                                                # hand x is measured toward the thumb
    w = lambda p: (np.asarray(p) - grip) @ R.T + point
    return w(v), (f if side > 0 else f[:, ::-1]), w((.018, .004, .030)), Z


# ---------------------------------------------------------------- teammates; local space faces -y, 1.69 m tall before scaling

_man = None


def man():
    global _man
    if _man is None:
        v, f = load("GEO-body_male_realistic")
        _man = smoothing(v, f, 2), f
    return _man


def part(keep, level=1, grow=.0, relax=0):
    """Cut the vertices for which keep(v) is true out of the body and thicken them like clothing."""
    v, f = man()
    k = keep(v)
    g = [p for p in f if all(k[i] for i in p)]
    used = np.unique(np.concatenate([list(p) for p in g])); idx = -np.ones(len(v), int); idx[used] = np.arange(len(used))
    g = [tuple(idx[i] for i in p) for p in g]
    w = smoothing(v[used], g, relax) if relax else v[used]
    w = w + normals(w, g) * grow
    return subdivide(w, g, w, level)


def torso():
    """An insulated jacket: stitched baffles over the chest, open where the sleeves go in."""
    from place import noise
    v, f, r = part(lambda v: (v[:, 2] > .80) & (v[:, 2] < 1.47) & (np.abs(v[:, 0]) < .200), 3, .034, 10)
    n = quad_normals(v, f)
    c = v - np.array([0, -.02, 1.1])
    if (n[:, :2] * c[:, :2]).sum() < 0:
        n = -n
    z = v[:, 2] + .006 * noise(v[:, 0] * 9, v[:, 1] * 9)
    puff = np.abs(np.sin(z / .075 * np.pi)) ** .38
    wr = noise(v[:, 0] * 26, v[:, 1] * 26, v[:, 2] * 60) * .005 + noise(v[:, 0] * 11, v[:, 1] * 11, v[:, 2] * 16) * .010
    front = np.exp(-(v[:, 0] / .012) ** 2) * (v[:, 1] < 0)
    a = np.arctan2(v[:, 0], -v[:, 1])
    r = np.stack([a * .2, v[:, 2], 0 * a], 1)
    return v + n * ((.022 * puff + wr - .010 * front) * (1 - ramp(np.abs(v[:, 0]), .180, .225)))[:, None], f, r


def head_parts():
    """Hood and scarf from the real head, then helmet, goggle lens and goggle frame."""
    v, f, r = part(lambda v: v[:, 2] > 1.38, 1, .010, 3)
    from place import noise
    n = quad_normals(v, f)
    if (n * (v - np.array([0, -.03, 1.56]))).sum() < 0:
        n = -n
    low = 1 - ramp(v[:, 2], 1.50, 1.54)
    v = v + n * (low * (.012 + .008 * noise(v[:, 0] * 14, v[:, 1] * 14, v[:, 2] * 48)))[:, None]
    out = {"scarf": (v, f, v.copy())}
    c = np.array([0, -.028, 1.600])
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    rows = []
    for p in np.linspace(.02, 1.0, 40):
        th = p * np.radians(100)
        cut = .030 * (np.sin(a) < 0) * np.abs(np.sin(a)) * ramp(p, .7, 1)                # higher over the forehead
        rr = 1 + .018 * np.exp(-((np.abs(np.cos(a)) - .45) / .12) ** 2) * ramp(p, .1, .4)
        rows.append(np.stack([.098 * np.sin(th) * np.cos(a) * rr, .122 * np.sin(th) * np.sin(a) * rr, .118 * np.cos(th) + cut], 1) + c)
    rows += [rows[-1] * (1, 1, 1) + (0, 0, -.004), (rows[-1] - c) * (.93, .93, 1) + c, (rows[-6] - c) * .92 + c]
    v, f = rows_mesh(rows); out["helmet"] = v, f, v.copy()
    # goggles: a curved shield around the front of the face
    u, w = np.linspace(-1, 1, 60), np.linspace(-1, 1, 26)
    face = out["scarf"][0]
    reach = -.028 - face[(np.abs(face[:, 2] - 1.585) < .035) & (np.abs(face[:, 0]) < .05)][:, 1].min()
    def shield(grow, off):
        P = []
        for q in w:
            half = 1.12 * grow
            h = .034 * grow * (1 - .10 * np.abs(u) ** 4)
            nose = .014 * np.exp(-(u / .16) ** 2) * (q < 0) * -q
            th = u * half
            P.append(np.stack([(.088 + off) * np.sin(th), -.028 - (reach + off) * np.cos(th) + .004 * q * q, 1.586 + q * h + nose], 1))
        v, f = rows_mesh(P, close=False)
        return v, f, v.copy()
    out["lens"] = shield(1.0, .013)
    out["frame"] = shield(1.16, .008)
    a = np.linspace(0, 2 * np.pi, 90)
    ring = np.stack([.104 * np.cos(a), -.028 + .120 * np.sin(a), 1.592 + 0 * a], 1)
    back = ring[(np.sin(a) > -.50)]
    order = np.argsort(np.arctan2(back[:, 0], back[:, 1] + .028))
    out["band"] = ribbon2(back[order], .034, np.array([0, -.028, 1.592]))
    return out


def ribbon2(P, w, c, t=.003):
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = P - c; N -= T * (N * T).sum(1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True)
    S = np.cross(T, N)
    rows = [np.array([p + s * x * w / 2 + n * y * t for x, y in ((-1, 0), (1, 0), (1, 1), (-1, 1))]) for p, s, n in zip(P, S, N)]
    v, f = rows_mesh(rows)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return v, f, np.stack([np.tile((-w / 2, w / 2, w / 2, -w / 2), len(P)), np.repeat(d, 4), np.zeros(4 * len(P))], 1)


def harness():
    """Backpack shoulder straps and chest strap over the jacket, hip belt and leg loops of the harness."""
    out = []
    for s in (-1, 1):
        out.append(ribbon2(bezier([(s * .10, .13, 1.40), (s * .105, .03, 1.485), (s * .11, -.10, 1.44), (s * .115, -.185, 1.33), (s * .125, -.200, 1.20), (s * .165, -.120, 1.08), (s * .200, .06, 1.08)], 12), .055, np.array([s * .08, 0, 1.2]), .005))
    a = np.linspace(-np.pi, 0, 40)
    out.append(ribbon2(np.stack([.215 * np.cos(a), -.03 + .185 * np.sin(a), .955 + 0 * a], 1), .045, np.array([0, -.03, .955]), .010))
    out.append(ribbon2(bezier([(-.115, -.196, 1.30), (0, -.215, 1.295), (.115, -.196, 1.30)], 12), .020, np.array([0, 0, 1.3]), .004))
    v, f, r = join(out)
    # lay the webbing on the jacket: every cross-section moves to the nearest cloth
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    jv, jf, _ = torso(); jn = quad_normals(jv, jf)
    if (jn[:, :2] * (jv[:, :2] - (0, -.02))).sum() < 0:
        jn = -jn
    tree = cKDTree(jv); n0 = 0
    for part_v, _, _ in out:
        k = len(part_v); q = v[n0:n0 + k].reshape(-1, 4, 3)
        mid = q[:, :2].mean(1)
        _, i = tree.query(mid, k=24)
        out_n = jn[i].mean(1); out_n /= np.linalg.norm(out_n, axis=1, keepdims=True)
        lift = ((jv[i] - mid[:, None]) * out_n[:, None]).sum(2).max(1) + .002
        move = gaussian_filter1d(out_n * lift[:, None], 2.5, axis=0, mode="nearest")
        v[n0:n0 + k] = (q + move[:, None]).reshape(-1, 3); n0 += k
    return v, f, r
