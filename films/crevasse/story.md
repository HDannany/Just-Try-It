# Crevasse

**In one sentence:** I cross a ladder over a crevasse, my boot skates off a rung and drops through, the ropes hold me, I pull it out and look up at my team.
**Length, size, frame rate:** 5 s, 1920x1080, 60 fps, one take, first person
**Main light:** one low warm sun, ahead and to the left; cooler sky. Nothing at the camera
**Reference:** one photo, measured in reference.md. No clip, so flicker has no target to compare with

**Picked:** still 2, the slip. The user cut the film to 5 seconds and has no fast computer, so it renders on the cloud machine. Still 3, the run and the grip, is not in this film.

## Place, in meters

Crevasse 3.9 m wide, crossed on two aluminium ladder lengths clamped together at rung 8-9, rungs 0.30 m apart (typical value, not checked against a product page). Rung 1 lies on the near snow, rung 11 hangs over the middle of the gap. Two hand ropes, one in each hand, tied to stakes on the far edge. Team of three waits 11 m beyond the far edge.

## Story by seconds

A foot moves with the opposite hand. Everything not named holds still. The times are the names at the top of motion.py.

| Seconds | What I see | Feet | Hands |
|---|---|---|---|
| 0.0-0.45 | Already in the middle of a step, blue gap below | Left swings and lands on rung 9 | Right moves up its rope and closes |
| 0.6-1.45 | Next step; the ladder dips a little | Right swings from rung 7 and lands on rung 11 | Left moves up, then right |
| 1.72-2.12 | **The slip:** the boot skates off and drops through, I fall 39 cm, my view rolls 8 degrees, ropes snap tight, snow falls into the dark | Right leg hangs between the rungs, left knee bends | Both locked |
| 2.12-3.1 | Two hard breaths, ladder swings and settles | Right leg sways | Both locked |
| 3.1-4.05 | I pull up | Right boot comes out and stands on rung 11 | Both locked, arms bend |
| 4.15-5.0 | Eyes up: sky, ice, three small people, one waves | Left lifts for the next step | Right moves up its rope |

## Render time, measured on the cloud machine (4 processor cores, no GPU)

Stand-in scene: snow surface, ladder, low sun, motion blur, OpenImageDenoise, 1920x1080. No hands, cloth, people or scans yet, so the real film is slower.

| Quality | One frame | 900 frames | Fits in 9 hours |
|---|---|---|---|
| 32 samples, light passing into the snow | about 7 min | about 105 h | 1.3 s of film |
| 16 samples, plain white snow, 3 bounces | 55 s | about 14 h | 9.8 s of film |

Real scene, no motion blur yet, 1920x1080, 48 samples: 4 to 9 minutes for one frame. 900 frames would take about 65 to 135 h here, so the full film does not fit in one night on this machine.

## What looks fake

Two reviewers who had not worked on it compared the stills with the photo.

| Still | First look | Second look | Changed after the second look |
|---|---|---|---|
| 0.6 s | 4 | 5.5 | cloth, boot opening |
| 5.9 s | 3.5 | 4 | bent left leg rebuilt, cloth |
| 14.7 s | 2 | 3 | sun, cuffs, cloth |

Fixed: ropes run through the fists, ladder lies in a trench instead of cutting through the lip, leg really drops through, low sun behind the team, contour lines on the cloth.

Still open, worst first:

1. Teammates look like dummies: same kit, stiff poses, no zips, buckles or creases
2. The two gloves in the clasp are hard to tell apart
3. Gloves: fingers too round, no stitching to see
4. Snow near the camera too smooth, no grains or boot prints
5. Snow edge over the ice looks like wax; the ice does not let light through
6. Rock on the far mountains is blotchy
7. Crampon and boot are simple
