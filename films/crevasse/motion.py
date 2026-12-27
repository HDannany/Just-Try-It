"""All motion of the film, as a function of screen time t (seconds). So far only the three stills are posed.

pose(t) returns world positions in meters: eye, look (yaw left, pitch up, roll in degrees), feet, hands, team.
A foot is (heel position, yaw left, pitch) and the knee above it; a hand is (point on rope, elbow, shoulder).
"""
import numpy as np

DURATION = 15.0
LENS = 12.5            # mm on a 36 mm wide sensor: about 110 degrees, like a helmet camera
STAKES = {-1: (-.62, 6.55, .50), 1: (.62, 6.62, .50)}      # where the hand ropes are tied beyond the gap
TAIL = {-1: (-.66, -1.4, .10), 1: (.66, -1.4, .10)}        # and behind me
RUNG_TOP = .075

START = dict(
    eye=(0.0, .58, 1.50), look=(0.0, -29.0, -1.2),
    feet={1: ((.100, 1.22, RUNG_TOP + .03), -6, 17), -1: ((-.090, .66, RUNG_TOP), 5, 0)},
    knees={1: (.15, .97, .58), -1: (-.14, .74, .57)}, hips={1: (.10, .56, .90), -1: (-.10, .56, .90)},
    hands={1: ((.30, .93, 1.14), (.45, .62, .99), (.24, .46, 1.28)), -1: ((-.31, .90, 1.13), (-.46, .59, .99), (-.24, .46, 1.28))},
)
SLIP = dict(
    eye=(.03, 2.86, 1.13), look=(-3.0, -44.0, 7.0),
    feet={1: ((.10, 3.62, -.52), -4, 6), -1: ((-.09, 2.74, RUNG_TOP), 8, 4)},
    knees={1: (.11, 3.45, -.03), -1: (-.27, 3.29, .42)}, hips={1: (.10, 3.05, .40), -1: (-.10, 3.02, .43)},
    hands={1: ((.30, 3.39, .73), (.37, 3.08, .66), (.21, 2.80, .86)), -1: ((-.29, 3.41, .72), (-.38, 3.10, .65), (-.19, 2.80, .88))},
    sag=.010, lift=1.0,
    snow=lambda rng: [(.075 + rng.normal(0, .05 + .10 * d), 3.50 + rng.normal(0, .05 + .11 * d), .05 - 2.6 * d ** 1.5, .004 + .022 * rng.random() ** 3)
                      for d in rng.random(150)],
)
GRIP = dict(
    eye=(-.05, 15.62, 1.62), look=(47.0, -10.0, 1.5),
    feet={1: ((.10, 15.5, .03), -5, 0), -1: ((-.12, 15.8, .03), 5, 0)},
    knees={}, hips={}, hands={},
)


def pose(t):
    return START if t < 3 else SLIP if t < 10 else GRIP


def head(t):
    p = pose(t)
    return (p["eye"], *p["look"])


# teammates: feet position, turn (left, degrees), size, jacket, and where each hand is (hand, elbow) in world space
HOLD = np.array([-.36, 16.02, 1.29])      # where the two right hands meet, above the snow


def team(t):
    if t < 10:
        return [dict(at=(-1.25, 16.7), turn=8, size=1.05, color="red", hands={}),
                dict(at=(.35, 17.3), turn=-4, size=1.02, color="blue", hands={}, wave=True),
                dict(at=(1.55, 16.6), turn=-14, size=1.07, color="mustard", hands={})]
    return [dict(at=(-.84, 16.42), turn=44, size=1.05, color="red", hands={}, hold=True),
            dict(at=(-2.55, 16.75), turn=62, size=1.07, color="mustard", hands={}),
            dict(at=(-.85, 18.0), turn=20, size=1.02, color="blue", hands={}, wave=True)]
