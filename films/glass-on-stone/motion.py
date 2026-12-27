"""All motion of the film. Every value is a function of screen time t (seconds).

Real units everywhere: meters, kilograms, seconds. Real time 0 is the hit.
The glass before the hit is exact free fall; after it, the saved simulation is read at real_time(t).
"""
import math

DURATION = 6.0          # seconds on screen
SLOW = 8.0              # slowed down 8 times
HIT = DURATION / 3      # the hit, on screen
G = 9.81
DROP = 0.75             # table height, meters
V_HIT = math.sqrt(2 * G * DROP)          # 3.84 m/s
SLIDE = 0.35            # sideways speed from the push off the table, m/s
TILT_HIT = math.radians(33)              # lean of the glass when it lands
SPIN = TILT_HIT / math.sqrt(2 * DROP / G)  # upright when it left the table, so spin = lean / fall time


def real_time(t):
    return (t - HIT) / SLOW


def fall(s):
    """Free fall before the hit (s <= 0): shift of the glass from its place at the hit, and its lean."""
    return (SLIDE * s, 0.0, -V_HIT * s - 0.5 * G * s * s), TILT_HIT + SPIN * s


def camera(t):
    """Locked off: it is already there when it happens. Eye, target, vertical field of view (degrees)."""
    return (0.16, -1.15, 0.38), (0.085, 0.0, 0.085), 25.5
