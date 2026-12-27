#!/usr/bin/env python3
"""Check the motion with numbers before anything is rendered: python check.py

Planted feet and closed hands must not move, limbs must keep their length, and no part may jump between frames.
"""
import numpy as np
import motion as m

FPS = 60
T = np.arange(round(m.DURATION * FPS)) / FPS
P = [m.pose(t) for t in T]
bad = 0


def ladder_free(p, t):
    """Undo the ladder's own movement."""
    sag, twist = m.ladder(t); a = np.radians(twist)
    x, y, z = p; z = z - m.AXIS_Z - sag
    return np.array([x * np.cos(a) - z * np.sin(a), y, x * np.sin(a) + z * np.cos(a)])


def hold(name, X, a, b, limit):
    global bad
    k = (T >= a) & (T <= b)
    d = np.linalg.norm(X[k] - X[k][0], axis=1).max() * 1000
    ok = d <= limit; bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {name:34s} {a:.2f}-{b:.2f} s moves {d:.2f} mm")


foot = {s: np.array([ladder_free(p["feet"][s][0], t) for p, t in zip(P, T)]) for s in (1, -1)}
hand = {s: np.array([p["hands"][s][0] for p in P]) for s in (1, -1)}
hold("left foot on rung 9", foot[-1][:, 1:], .55, m.LEFT_LIFTS, .5)
hold("right foot on rung 7", foot[1][:, 1:], 0, .62, .5)
hold("right foot on rung 11", foot[1][:, 1:], 1.50, 1.64, .5)
hold("right foot back on rung 11", foot[1][:, 1:], m.PLANTED, 5, .5)
hold("right hand on the rope", hand[1], .45, 1.20, 1)
hold("left hand on the rope", hand[-1], 1.47, m.SLIPS, 1)
hang = lambda s: hand[s][:, :2]
hold("right hand, sideways, hanging", hang(1), 2.2, 3.0, 60)

# side view of the boot with its crampon (y, z), against the rungs it has to pass between
SIDE = np.array([(-.02, -.035), (.30, -.03), (.315, .0), (.30, .07), (.22, .10), (.17, .16), (.165, .24), (-.01, .24), (-.01, .05)])
worst = (9, 0, 0)
for t in np.arange(1.80, 3.80, 1 / 240):
    y, z, a = m._right(t); a = np.radians(a)
    B = SIDE @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (y, z)
    for n in (11, 12):
        c = np.array([m.rung(n), .058]); A, D = B, np.roll(B, -1, 0)
        u = np.clip(((c - A) * (D - A)).sum(1) / ((D - A) ** 2).sum(1), 0, 1)
        d = np.linalg.norm(A + u[:, None] * (D - A) - c, axis=1).min()
        cr = (D - A)[:, 0] * (c - A)[:, 1] - (D - A)[:, 1] * (c - A)[:, 0]
        inside = sum((A[i, 1] > c[1]) != (D[i, 1] > c[1]) and c[0] < A[i, 0] + (c[1] - A[i, 1]) * (D[i] - A[i])[0] / (D[i] - A[i])[1] for i in range(len(A))) % 2
        p = m.pose(t); K = p["knees"][1][1:]; top = B[6:8].mean(0); w = np.clip((c - top) @ (K - top) / ((K - top) @ (K - top)), 0, 1)
        shin = np.linalg.norm(top + w * (K - top) - c) - .045                    # the trouser leg is soft; 45 mm is the leg inside
        worst = min(worst, (-d if inside else d, t, n), (shin, t, n + .5))
bad += worst[0] < .001
print(f"{'ok ' if worst[0] >= .001 else 'BAD'} boot against the rungs: closest {worst[0] * 1000:.0f} mm at {worst[1]:.2f} s, rung {int(worst[2])}{' (shin)' if worst[2] % 1 else ''}")

parts = dict(eye=np.array([p["eye"] for p in P]))
for s, n in ((1, "right"), (-1, "left")):
    parts |= {f"{n} foot": np.array([p["feet"][s][0] for p in P]), f"{n} knee": np.array([p["knees"][s] for p in P]),
              f"{n} hand": hand[s], f"{n} elbow": np.array([p["hands"][s][1] for p in P])}
print("\npart           top speed m/s     top acceleration m/s2")
for n, X in parts.items():
    v = np.diff(X, axis=0) * FPS; a = np.diff(v, axis=0) * FPS
    sv, sa = np.linalg.norm(v, axis=1), np.linalg.norm(a, axis=1)
    limit = 60 if n == "eye" else 170
    ok = sa.max() < limit; bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {n:12s} {sv.max():5.2f} at {T[sv.argmax()]:.2f} s    {sa.max():6.1f} at {T[sa.argmax() + 1]:.2f} s")
for s, n in ((1, "right"), (-1, "left")):
    H = np.array([p["hold"][s] for p in P]); turn = np.degrees(np.arccos(np.clip((H[1:] * H[:-1]).sum(1), -1, 1))) * FPS
    ok = turn.max() < 420; bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {n} fist turns at most {turn.max():.0f} degrees per second at {T[turn.argmax()]:.2f} s")
look = np.array([p["look"] for p in P])
dv = np.abs(np.diff(look, axis=0)) * FPS
print("fastest head turn, degrees per second: yaw %.0f pitch %.0f roll %.0f" % tuple(dv.max(0)))
print("\nlimb stretched beyond its real length")
for k in P[0]["reach"]:
    r = np.array([p["reach"][k] for p in P]); ok = r.max() < 1.12; bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {k[0]} {'right' if k[1] > 0 else 'left':6s} at most {100 * (r.max() - 1):.0f}% at {T[r.argmax()]:.2f} s")
gap = np.array([[(p["hands"][s][0] - p["eye"])[1] for s in (1, -1)] for p in P])
print("\nhand ahead of the eye (m), every half second: right", gap[::30, 0].round(2), "left", gap[::30, 1].round(2))
print("fall depth, m:", (1.5 - parts["eye"][:, 2])[::20].round(2))
raise SystemExit(f"\n{bad} problems" if bad else "\nall good")
