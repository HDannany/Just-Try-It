#!/usr/bin/env python3
"""The sound of the film, made from noise and ringing tones; no recordings. Event times come from motion.py.

Heard from inside the helmet: breath and cloth are near and dry, metal rings below me, the crevasse answers with an echo.
"""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt, sosfiltfilt
import motion as m

SR = 48000
N = round(SR * m.DURATION)
T = np.arange(N) / SR
rng = np.random.default_rng(5)
dry, wet = np.zeros((N, 2)), np.zeros((N, 2))          # wet goes through the echo of the crevasse


def band(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x)


def low(x, f):
    return sosfiltfilt(butter(2, f, fs=SR, output="sos"), x)


def rnd(seconds):
    return rng.standard_normal(int(seconds * SR))


def put(at, x, gain=1.0, pan=0.0, echo=.3):
    """Mix a mono sound in at a time; pan -1 left .. 1 right."""
    i = int(at * SR)
    x = x[: max(N - i, 0)] * gain
    a = (pan + 1) * np.pi / 4
    s = np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.2
    dry[i:i + len(x)] += s; wet[i:i + len(x)] += s * echo


def env(n, rise, fall):
    t = np.arange(n) / SR
    return (1 - np.exp(-t / rise)) * np.exp(-t / fall)


def ring_(freqs, fades, seconds):
    t = np.arange(int(seconds * SR)) / SR
    return sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / d) / (1 + .35 * i) for i, (f, d) in enumerate(zip(freqs, fades)))


def clank(at, hard, pan=0.0):
    """Steel spikes on a hollow aluminium rung: a hard click, then the ladder's short, dull ring."""
    f = np.array([412, 655, 1130, 1870, 2960, 4380]) * rng.uniform(.985, 1.015, 6)
    x = ring_(f, np.array([.16, .13, .09, .06, .035, .02]) * (.30 + .35 * hard), .9) * .7
    x += 2.2 * rnd(.9) * env(int(.9 * SR), .0002, .0028)
    x += 3.0 * ring_([92, 141], [.07, .05], .9)
    for d, k in ((.013, .5), (.031, .3)):               # not all spikes touch at once
        c = band(rnd(.02), 1800, 9000) * env(int(.02 * SR), .0002, .002); i = int(d * SR); x[i:i + len(c)] += k * 3 * c
    put(at, x, .036 * hard, pan, .45)


def scrape(at, seconds, gain, pan):
    """Steel sliding over metal: grains that come faster as the boot speeds up, through the ladder's own tones."""
    n = int(seconds * SR); t = np.arange(n) / SR; u = t / seconds
    grains = np.zeros(n); q = 0.0
    while q < seconds:
        grains[int(q * SR) % n] = rng.uniform(.4, 1); q += rng.exponential(1 / (260 + 900 * q / seconds))
    x = band(grains, 1500, 9500) * 3 + .5 * band(rnd(seconds)[:n], 2500, 8000)
    tone = sum(np.sin(2 * np.pi * np.cumsum(f * (1 + .10 * u + .01 * low(rnd(seconds)[:n], 60) * 20)) / SR) for f in (1720, 2630, 3910)) * low(np.abs(rnd(seconds)[:n]), 90)
    put(at, (x + .5 * tone) * np.sin(np.pi * u ** .8) ** .7, gain, pan, .5)


def cloth(at, seconds, gain, pan):
    n = int(seconds * SR)
    e = np.sin(np.pi * np.arange(n) / n) ** 1.5 * (.35 + np.abs(low(rnd(seconds)[:n], 22)) * 14)
    put(at, band(rnd(seconds)[:n], 900, 6500) * e, gain, pan, .05)


def rope_slide(at, seconds, gain, pan):
    n = int(seconds * SR); u = np.arange(n) / n
    braid = .6 + .4 * np.sin(2 * np.pi * np.cumsum(70 + 130 * np.sin(np.pi * u)) / SR)
    put(at, band(rnd(seconds)[:n], 1500, 5200) * braid * np.sin(np.pi * u) ** .8, gain, pan, .08)


def creak(at, seconds, gain, pan, f0=170):
    """A loaded rope: stick and slip, a row of small snaps through a woody tone."""
    n = int(seconds * SR); x = np.zeros(n); q = .0
    while q < seconds:
        x[min(int(q * SR), n - 1)] = rng.uniform(.5, 1); q += (1 / (55 + 70 * np.exp(-q * 5))) * rng.uniform(.75, 1.3)
    x = sum(band(x, f * .9, f * 1.12) for f in (f0 * 2, f0 * 4.1, f0 * 7.3)) * 6
    put(at, x * np.sin(np.pi * np.linspace(0, 1, n) ** .5) ** 1.2, gain, pan, .25)


def breath(at, seconds, gain, inward, voice=0.0):
    """Air through mouth and scarf; in is higher and thinner than out."""
    n = int(seconds * SR); u = np.arange(n) / n; e = np.sin(np.pi * u ** (.8 if inward else .5)) ** 1.6
    w = rnd(seconds)[:n]
    x = (band(w, 1300, 2300) + .7 * band(w, 3000, 5200)) if inward else (band(w, 420, 900) * 1.3 + .8 * band(w, 1000, 1900) + .25 * band(w, 2600, 4200))
    if voice:                                           # a short startled sound in the throat
        f = 128 + 38 * np.sin(np.pi * u) + 1.5 * low(rnd(seconds)[:n], 30) * 10
        saw = (np.cumsum(f) / SR) % 1.0 - .5
        x = x + voice * (band(saw, 480, 760) + .6 * band(saw, 1000, 1350) + .3 * band(saw, 90, 260)) * 5
    put(at, x * e, 1.7 * gain, 0, .12)


# ---- air: wind over the edge and a low, hollow breath from the gap
wind = lambda lo, hi, slow: np.stack([band(rng.standard_normal(N + SR), lo, hi)[SR:] * (.65 + 9 * low(rng.standard_normal(N + SR), slow)[SR:] * np.sqrt(1 / slow) * .5) for _ in range(2)], 1)
dry += wind(160, 520, .9) * .030 + wind(700, 1900, 1.4) * .009
dry += low(rng.standard_normal(N + SR), 85)[SR:, None] * .22
look_down = np.interp(T, [0, m.SLIPS, m.CAUGHT, m.PULLS, m.LOOKS_UP + .3, m.DURATION], [.5, .7, 1.25, 1.0, .4, .3])[:, None]
wet += wind(55, 170, .7) * .035 * look_down

# ---- the walk
rope_slide(.02, m.LEFT_LANDS - .06, .035, .45); cloth(.0, .45, .035, -.2)
clank(m.LEFT_LANDS - .01, .75, -.15); cloth(m.LEFT_LANDS, .3, .025, -.1)
cloth(m.RIGHT_LIFTS - .15, .7, .038, .15); rope_slide(.84, .52, .030, -.45); rope_slide(1.26, .40, .034, .45)
clank(m.RIGHT_LANDS - .01, .95, .12); clank(m.RIGHT_LANDS + .055, .30, .12)
breath(.10, .42, .030, True); breath(.62, .60, .034, False); breath(1.36, .34, .036, True)

# ---- the slip: scrape, gasp, a moment with nothing underneath, ropes and body stop
scrape(m.SLIPS - .02, .21, .060, .12)
clank(m.DROPS + .05, .55, .15)
breath(m.SLIPS + .09, .30, .105, True, .35)
k = int((m.CAUGHT - m.DROPS + .05) * SR); put(m.DROPS, band(rnd(1)[:k], 250, 1100) * np.linspace(0, 1, k) ** 1.5, .055, 0, .05)   # air rushing past
for s, d in ((1, -.055), (-1, -.030)):
    snap = ring_([88 * (1 + .06 * s), 176, 263, 410], [.22, .15, .09, .05], .8) + 1.6 * band(rnd(.8), 700, 4500) * env(int(.8 * SR), .0004, .014)
    put(m.CAUGHT + d, snap, .100, .5 * s, .45)
    creak(m.CAUGHT + .03, .60, .16, .5 * s, 150 + 22 * s); creak(m.PULLS + .10 + .07 * s, .75, .11, .5 * s, 165 + 20 * s)
put(m.CAUGHT - .05, ring_([48, 73], [.13, .09], .6) + .5 * low(rnd(.6), 140) * env(int(.6 * SR), .002, .06) * 8, .26, 0, .25)              # my weight
cloth(m.CAUGHT - .12, .45, .10, 0)
breath(m.CAUGHT + .02, .24, .10, False, .55)
for i, d in enumerate((.10, .24, .41, .62, .88)):       # loose ladder joint rattles while it swings
    clank(m.CAUGHT + d, .34 * .68 ** i, (-.2, .2)[i % 2])
q = m.SLIPS + .55
while q < 3.3:                                          # snow ticking down the walls, further and further away
    away = (q - m.SLIPS - .55) / 1.2
    c = band(rnd(.03), 500, 3500 / (1 + away)) * env(int(.03 * SR), .0008, .006); put(q, c, .05 * rng.uniform(.2, 1) / (1 + 2.2 * away), rng.uniform(-.5, .5), 2.6); q += rng.exponential(.035 + .03 * away)

# ---- hanging: hard breaths, then up again
breath(2.42, .36, .075, True); breath(2.80, .42, .085, False, .10); breath(3.24, .30, .070, True)
breath(3.56, .46, .085, False, .30); cloth(m.PULLS + .1, .85, .060, .1)
clank(3.50, .28, .15); clank(m.PLANTED - .01, .9, .12); clank(m.PLANTED + .05, .35, .12)
breath(4.10, .40, .055, True); breath(4.52, .48, .060, False)
cloth(m.LEFT_LIFTS, .55, .035, -.15); rope_slide(4.42, .44, .032, .45)

# ---- the crevasse answers: hard ice walls four meters apart, open at the top
L = int(1.5 * SR); t = np.arange(L) / SR
echo = np.stack([rng.standard_normal(L) * np.exp(-t / .24) for _ in range(2)], 1)
echo = sosfilt(butter(1, 2600, fs=SR, output="sos"), echo, axis=0) * np.minimum(t / .015, 1)[:, None]
for d, g in ((.011, 7), (.019, 6), (.034, 5), (.047, 3.5)):
    echo[int(d * SR), rng.integers(2)] += g
echo /= np.sqrt((echo ** 2).sum(0)).mean()
mix = dry + .55 * np.stack([fftconvolve(wet[:, i], echo[:, i])[:N] for i in range(2)], 1)
mix = sosfiltfilt(butter(2, 28, "highpass", fs=SR, output="sos"), mix, axis=0)
mix /= np.sqrt((mix ** 2).mean()) / .085
mix = np.tanh(mix * 1.0) * .94                          # soft ceiling
fade = np.minimum(np.minimum(T / .015, (m.DURATION - T) / .06), 1)[:, None]
out = Path(__file__).parent / "sound"; out.mkdir(exist_ok=True)
wavfile.write(out / "mix.wav", SR, (mix * fade * 32767).astype(np.int16))
print(f"peak {np.abs(mix).max():.2f}, average {20 * np.log10(np.sqrt((mix ** 2).mean())):.1f} dB")
