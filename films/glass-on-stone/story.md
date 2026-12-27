# Glass on stone

**In one sentence:** A drinking glass slides off a table and breaks on a stone floor, and its pieces are still travelling when the film ends.
**Length, size, frame rate:** 6 s on screen, 0.75 s of real time (8 times slower), 1080x1350, 60 fps
**Main light:** one, from the left and high; it throws the shadow that gives the warning

## Story by seconds

| Screen | Real time | What we see | What we hear |
|---|---|---|---|
| 0.0-0.9 | -250 to -140 ms | Empty stone floor. Camera locked off, low | Silence |
| 0.9-1.3 | -140 to -90 ms | The warning: a shadow slides in over the stone from the right | A faint breath of air |
| 1.3-2.0 | -90 to 0 ms | The glass drops into frame, leaning | Still nearly silent |
| 2.0 | 0 | The rim of the base hits the stone | The hit |
| 2.0-3.0 | 0 to 125 ms | Small pieces shoot out, the big wall still falls and breaks again | Bright shatter, slowed |
| 3.0-6.0 | 125 to 500 ms | Pieces fly, land, bounce and spin; the heavy base rolls on slowly | Single ticks, one for each landing |

## Real size and weight

| Thing | Value | From |
|---|---|---|
| Glass | 140 mm high, 61 mm wide, 170 g, 350 ml, soda-lime | product page, see assets/sources.md |
| Wall and base | 2.03 mm and 6 mm | worked out so that the weight comes to 170 g; the inside then holds about 340 ml |
| Glass density | 2500 kg/m3 | textbook value |
| Energy to open a crack | 7.9 J/m2 | from toughness 0.75 MPa m^0.5 and stiffness 71 GPa |
| Drop | 0.75 m table, 3.84 m/s at the hit, 1.26 J | free fall |
| Friction, glass on stone | 0.40 | sliding value for glass on glass; no source for glass on stone found |
| Bounce (restitution) | 0.60 | my assumption for shards; solid balls bounce higher |

## Solver

Rigid bodies with breakable bonds: a hit between hard things is contact and fracture, nothing flows, so water (FLIP) and sand or snow (MPM) solvers do not fit.

`python sim/run.py` writes `sim/cache.npz`; `python sim/check.py` prints speeds, overlaps and shaking. Light, camera and look only read the cache.

## Stages

1. Rough clay version, 15-frame sheet. **Waiting for: is the motion good?**
2. More and finer pieces, glass dust. 3 stills with light and materials, one is picked.
3. Final render with motion blur, sound.

## Render time

Final look: not measured, it does not exist yet.

## What looks fake

See the review below.
