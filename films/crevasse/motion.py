"""All motion of the film, as a function of screen time t (seconds). Meters, degrees.

The film: I am crossing the ladder. My right boot lands on rung 11, skates off and drops between the rungs.
The ropes catch me. I pull the boot back up, look up at the team and go on.

pose(t) returns where everything is; scene.py only draws it. Side 1 is right, -1 is left.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

DURATION = 5.0
LENS = 12.5            # mm on a 36 mm wide sensor: about 110 degrees, like a helmet camera
STAKES = {-1: (-.62, 6.55, .50), 1: (.62, 6.62, .50)}      # where the hand ropes are tied beyond the gap
TAIL = {-1: (-.66, -1.4, .10), 1: (.66, -1.4, .10)}        # and behind me
RUNG_TOP = .075
AXIS_Z = .055                                              # the ladder twists about this height

# events, seconds; sound.py reads these
LEFT_LANDS, RIGHT_LIFTS, RIGHT_LANDS = .45, .85, 1.45
SLIPS, DROPS, CAUGHT = 1.72, 1.80, 2.06
PULLS, PLANTED, LOOKS_UP, LEFT_LIFTS = 3.10, 4.05, 4.15, 4.42


def rung(n):
    """y of rung n, counted from my end of the ladder."""
    return .55 + .30 * (n - 1)


def heel(n):
    """Heel position when the ball of the foot rests on rung n."""
    return rung(n) - .21


def track(*keys):
    """Smooth curve through (time, value, ...) that never overshoots; equal neighbours hold perfectly still."""
    k = np.array(keys, float)
    f = PchipInterpolator(k[:, 0], k[:, 1:], axis=0)
    return lambda t: f(np.clip(t, k[0, 0], k[-1, 0]))


def ring(t, start, size, hertz, fade):
    """A swing that starts from rest at `start` and dies away."""
    q = max(t - start, 0.0)
    return size * np.sin(2 * np.pi * hertz * q) * np.exp(-q * fade)


# ---- feet: heel y, z, pitch (toes up is positive)
R = RUNG_TOP
_right = track((-.2, heel(7), R, 0), (.62, heel(7), R, 0), (.78, heel(7) + .02, R + .035, -12), (1.05, heel(9) - .02, R + .17, -10), (1.30, heel(11) - .05, R + .09, 14),
               (RIGHT_LANDS, heel(11), R, 2), (1.50, heel(11), R, 0), (1.64, heel(11), R, 0), (SLIPS, heel(11) + .010, R, 0),
               # the way through the gap was searched by computer: toe down, 1-2 cm clear of both rungs
               (1.77, 3.45, .108, -4), (1.81, 3.510, .128, -17), (1.85, 3.580, .102, -31), (1.89, 3.600, .020, -32), (1.94, 3.600, -.070, -23), (2.00, 3.600, -.195, -18), (2.07, 3.580, -.300, -10),
               (2.22, 3.595, -.280, -20), (2.46, 3.570, -.300, -6), (2.74, 3.590, -.288, -15), (2.96, 3.575, -.297, -9), (PULLS, 3.575, -.295, -10),
               (3.30, 3.600, -.230, -18), (3.42, 3.600, -.080, -22), (3.52, 3.608, .025, -31), (3.60, 3.545, .135, -28), (3.72, 3.470, .180, -10), (3.95, heel(11) + .02, .12, 3), (PLANTED, heel(11), R, 0), (6, heel(11), R, 0))
_left = track((-.2, heel(6), R + .15, -8), (0, heel(7) - .10, R + .16, -4), (.25, heel(9) - .16, R + .11, 12), (LEFT_LANDS, heel(9), R, 2), (.55, heel(9), R, 0), (LEFT_LIFTS, heel(9), R, 0),
              (4.58, heel(9) + .03, R + .04, -14), (4.85, heel(11) - .03, R + .17, -10), (5.10, heel(13) - .08, R + .11, 12), (5.3, heel(13), R, 0))

_right_x = track((-.2, .092), (SLIPS, .092), (1.86, .035), (2.07, .000), (3.45, .000), (3.60, .03), (3.95, .092), (6, .092))      # the boot falls toward the middle

# ---- where the closed hand sits on the rope, along y; and how far it is open while it slides
_hand_r = track((-.25, 2.12), (-.05, 2.14), (.40, 2.72), (1.22, 2.72), (1.66, 3.40), (4.38, 3.40), (4.85, 3.87), (6, 3.93))
_hand_l = track((-.2, 2.50), (.80, 2.50), (1.40, 3.30), (6, 3.30))
_open_r = track((-.2, .6), (.25, .7), (.40, 0), (1.22, 0), (1.30, .8), (1.58, .7), (1.70, 0), (4.34, 0), (4.46, .8), (4.80, .7), (5, 0))
_open_l = track((-.2, 0), (.76, 0), (.90, .8), (1.26, .7), (1.40, 0), (6, 0))

# ---- body: how far the fall has gone (0 upright, 1 hanging), driven by gravity at first
_eye_y = track((-.3, 1.82), (0, 1.99), (.45, 2.30), (.85, 2.52), (1.45, 2.89), (SLIPS, 2.96), (CAUGHT, 2.94), (2.4, 2.92), (PULLS, 2.92), (3.7, 3.00), (PLANTED, 3.08), (4.42, 3.16), (5.0, 3.46), (5.4, 3.64))
_eye_x = track((-.3, .03), (.1, .02), (.62, -.045), (1.2, -.05), (1.6, .0), (CAUGHT, -.085), (3.0, -.09), (3.6, -.07), (4.2, .0), (4.6, .035), (5.3, .03))
_look = track((-.3, -31, 0), (.2, -34, 0), (.9, -41, -1), (1.45, -45, -2), (SLIPS, -45.5, -2), (1.95, -47, -3), (2.18, -52, -4), (2.6, -49, -2), (PULLS, -48, -1), (3.6, -46, -2),
              (PLANTED, -40, -1), (LOOKS_UP, -38, 0), (4.62, -19, 4), (5.0, -14.5, 9), (5.4, -14, 11))
_roll = track((-.3, 1.2), (.45, -1.0), (1.1, 1.4), (SLIPS, -.5), (1.92, 4.0), (2.16, 8.0), (2.5, 5.5), (PULLS, 4.5), (3.7, 1.5), (PLANTED, 0), (4.6, 1.0), (5.3, -.6))


def _drop_curve():
    """Solve the fall: free for 24 cm, then the ropes pull like a damped spring; they hold me 39 cm down."""
    dt, x, v, out = 1 / 6000, 0.0, 0.0, []
    for i in range(6000 * 4):
        if i % 10 == 0:
            out.append(x / .39)
        rope = 0.0 if x < .24 else 8.2 / .15 * (x - .24) + 4.6 * v
        soft = min(i * dt / .03, 1)                                              # the foot does not lose its hold in an instant
        v += (8.2 * soft - rope) * dt; x += v * dt
    return np.array(out)


_DROP = _drop_curve()


def fall(t):
    """0 while I stand, 1 while I hang in the ropes."""
    q = max(t - SLIPS - .03, 0) * 600
    return float(np.interp(q, np.arange(len(_DROP)), _DROP)) * (1 - float(_rise(t)[0]))


_rise = track((3.05, 0), (3.22, .03), (3.40, .24), (3.52, .40), (3.62, .36), (3.90, .95), (4.15, 1.0))                       # two heaves


def step_bob(t):
    """The head sinks when a foot lands and rises over the standing leg."""
    out = 0.0
    for land in (LEFT_LANDS, RIGHT_LANDS, PLANTED + .02):
        out -= .022 * np.exp(-((t - land - .10) / .10) ** 2)
    for over in (.95, 4.75):
        out += .018 * np.exp(-((t - over) / .28) ** 2)
    return out


def shake(t):
    """Small unsteadiness of a real head, stronger after the shock."""
    k = .55 + 1.5 * np.exp(-max(t - CAUGHT, 0) * 1.3) * (t > SLIPS) * min((t - SLIPS) / .3, 1)
    w = lambda *f: sum(np.sin(2 * np.pi * h * t + p) / (1 + i) for i, (h, p) in enumerate(f))
    return k * np.array([.10 * w((1.3, .4), (2.9, 2.0), (6.1, 1.0)), .12 * w((1.7, 1.1), (3.7, .2), (7.3, 2.2)), .12 * w((1.1, 2.6), (2.3, .9), (5.2, .3))])


def breath(t):
    """Two hard breaths while I hang there."""
    return .015 * np.sin(2 * np.pi * 1.05 * (t - 2.35)) * np.clip((t - 2.35) / .3, 0, 1) * np.clip((4.0 - t) / .5, 0, 1)


def head(t):
    """Eye position, yaw left, pitch up, roll."""
    s = fall(t)
    z = 1.50 - .39 * s + step_bob(t) + breath(t)
    pitch, yaw = _look(t)
    j = shake(t)
    jolt = ring(t, CAUGHT - .05, 4.2, 4.6, 5.5) - ring(t, SLIPS + .02, 2.0, 3.0, 7.0)
    return np.array([float(_eye_x(t)[0]), float(_eye_y(t)[0]), z]), yaw + j[0], pitch + j[1] + jolt, float(_roll(t)[0]) + j[2] - .7 * jolt


def ladder(t):
    """The ladder's sag (m) and twist (degrees) under me."""
    sag = -.010 + ring(t, LEFT_LANDS, .004, 4.2, 6) + ring(t, RIGHT_LANDS, .004, 4.2, 6) - ring(t, DROPS, .017, 3.4, 2.4) - ring(t, PLANTED, .005, 4.2, 6)
    twist = .25 * np.sin(2 * np.pi * .55 * t) + ring(t, DROPS, 3.0, 1.9, 1.3) + ring(t, PLANTED, .5, 2.6, 4)
    return sag, twist


def on_ladder(p, t):
    """Move a point that rests on the ladder along with it."""
    sag, twist = ladder(t)
    a = np.radians(twist)
    x, y, z = p
    z -= AXIS_Z
    return np.array([x * np.cos(a) + z * np.sin(a), y, AXIS_Z + sag - x * np.sin(a) + z * np.cos(a)])


def two_bones(a, b, la, lb, pole):
    """The joint between a and b; both bones grow together when b is out of reach."""
    d = b - a; n = np.linalg.norm(d); u = d / n
    r = 1.02 * n / (la + lb)
    k = (r + 1 + np.sqrt((r - 1) ** 2 + .004)) / 2                               # never snaps straight
    la, lb = la * k, lb * k
    x = np.clip((n * n + la * la - lb * lb) / (2 * n), -la, la)
    p = np.asarray(pole, float); p = p - u * (p @ u); p /= np.linalg.norm(p)
    return a + u * x + p * np.sqrt(max(la * la - x * x, 0)), k


THIGH, SHIN, UPPER, FORE = .46, .47, .30, .36


def pose(t):
    s = fall(t)
    eye, *look = head(t)
    load = np.clip(s, 0, 1.3)
    settle = lambda q: q if q < .7 else .7 + .3 * np.tanh((q - .7) / .3)
    drop = {1: settle(fall(t + .115)), -1: settle(fall(t + .035))}                 # the right hip is pulled down first, then the left
    p = dict(eye=eye, look=look, feet={}, knees={}, hips={}, hands={}, hold={}, open={}, reach={}, load=load, pluck={}, sag=.035 - .026 * min(load, 1))
    for side, f in ((1, _right(t)), (-1, _left(t))):
        y, z, pitch = f
        spread = float(_right_x(t)[0]) if side > 0 else .092
        foot = on_ladder((side * spread, y, z), t)
        p["feet"][side] = foot, -5 * side, pitch - 0.0
        sit = drop[side]
        hip = np.array([side * .10 + .5 * eye[0], _eye_y(t)[0] - .11 + (.38 if side > 0 else .20) * sit, .89 + step_bob(t) + breath(t) - .455 * sit])
        a = np.radians(pitch)
        ankle = foot + np.array([0, .080 * np.cos(a) - .24 * np.sin(a), .080 * np.sin(a) + .24 * np.cos(a)])      # top of the boot
        pole = (side * (.18 + (.02 * min(load, 1) if side < 0 else 1.15 * min(max(load, 1 - spread / .092), 1))), 1.0, .35)
        p["knees"][side], k = two_bones(hip, ankle, THIGH, SHIN - .10, pole)
        p["hips"][side] = hip; p["reach"]["leg", side] = k
    for side, (h, o) in {1: (_hand_r, _open_r), -1: (_hand_l, _open_l)}.items():
        y = float(h(t)[0])
        # a hand rides at the height where the rope is held: chest high while walking, pulled down by my weight
        lift = 1.10 + .02 * np.sin(np.pi * np.clip(o(t)[0], 0, 1))
        low = .72 if side > 0 else .70
        z = lift + (low - lift) * s * .97
        x = side * (.315 - .010 * s)
        point = np.array([x, y + (.055 if side > 0 else .29) * 0 + .06 * s, z])
        shoulder = eye + np.array([side * .235, -.165 + .02 * s, -.27 - .015 * s])
        elbow, k = two_bones(shoulder, point, UPPER, FORE, (side * .8, -.7, -.55))
        p["hands"][side] = point, elbow, shoulder
        # direction of the rope inside the fist: thumb up, wrist in line with the forearm, rope bending over the fist
        F = (elbow - point) / np.linalg.norm(elbow - point)
        d = np.array(STAKES[side]) - point; d = d / np.linalg.norm(d) + np.array([0, 0, .60])
        d = d - .88 * F * (F @ d)
        p["hold"][side] = d / np.linalg.norm(d)
        p["open"][side] = float(o(t)[0]); p["reach"]["arm", side] = k
        p["pluck"][side] = ring(t, CAUGHT - .10, .022, 7.5 + side * .6, 5)
    return p


# ---- snow knocked loose
def crumbs(t, n=230):
    """Position, radius and turn of every piece of snow. A piece waits out of sight until it breaks loose."""
    rng = np.random.default_rng(3)
    born = np.where(rng.random(n) < .84, SLIPS + .02 + .34 * rng.random(n) ** 1.4, np.where(rng.random(n) < .25, RIGHT_LANDS + .02 * rng.random(n), 3.55 + .5 * rng.random(n)))
    r = .0025 + .017 * rng.random(n) ** 4.5
    x = rng.uniform(-.17, .21, n); x[born > 3] = rng.uniform(0, .2, (born > 3).sum())
    p0 = np.stack([x, rung(11) + rng.normal(0, .020, n) + (born > SLIPS) * rng.uniform(-.02, .16, n), np.full(n, R - .005) + rng.uniform(0, .02, n)], 1)
    v0 = np.stack([rng.normal(0, .22, n), rng.normal(.25, .35, n), rng.uniform(-.3, .75, n)], 1)
    v0[born < SLIPS] *= (.6, .4, .8)
    q = np.maximum(t - born, 0)[:, None]
    drag = 1.0 + 6e-3 / r[:, None]                                               # small pieces are slowed by the air
    fall_ = 9.81 / drag * (q - (1 - np.exp(-drag * q)) / drag)
    p = p0 + v0 * (1 - np.exp(-drag * q)) / drag; p[:, 2:] -= fall_
    p[t < born] = (0, 3.0, -60)
    return p, r, rng.normal(0, 7, (n, 3)) * q + rng.uniform(0, 6, (n, 3))


# ---- the team waits beyond the gap; each has a place, a turn, a size and a jacket
TEAM = [dict(at=(-1.75, 16.1), turn=34, size=1.05, color="red"),
        dict(at=(-.15, 18.0), turn=-9, size=1.02, color="blue"),
        dict(at=(1.05, 17.0), turn=-52, size=1.07, color="mustard")]
WAVER = 1


def wave(t):
    """Sideways swing of the waving forearm, meters."""
    return .19 * np.sin(2 * np.pi * 1.4 * t)
