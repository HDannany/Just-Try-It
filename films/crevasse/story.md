# Crevasse

**In one sentence:** I cross a ladder over a crevasse, my foot slips off a rung, I catch myself on the ropes and run to my team.
**Length, size, frame rate:** 15 s, 1920x1080, 60 fps, one take, first person
**Main light:** one low warm sun, ahead and to the left; cooler sky. Nothing at the camera
**Reference:** one photo, measured in reference.md. No clip, so flicker has no target to compare with

The scene and length are the examples from the brief; the user has not changed them.

## Place, in meters

Crevasse 3.9 m wide, crossed on two aluminium ladder lengths clamped together at rung 8-9 and lying flat, rungs 0.30 m apart (typical value, to be checked against a product page). Two hand ropes, one in each hand, tied to stakes on the far edge. Team of three waits about 10 m beyond the far edge, faces behind goggles and scarves.

## Story by seconds

One step is one foot and the opposite hand. Everything not named holds still: planted feet do not move, a closed hand stays locked to its rope.

| Seconds | What I see | Feet | Hands |
|---|---|---|---|
| 0.0-0.9 | Already walking: ladder ahead, blue gap opening under me | Left foot lands on rung 1 | Right hand moves up its rope and closes |
| 0.9-1.8 | Snow edge passes out of view below | Right to rung 3 | Left moves up its rope |
| 1.8-2.7 | Ladder dips a little under my weight | Left to rung 5 | Right |
| 2.7-3.6 | Glance up: team, small, one waves | Right to rung 7 | Left |
| 3.6-4.6 | Head down again, blue walls into the dark | Left to rung 9 | Right |
| 4.6-5.3 | Right boot reaches rung 11, crampon scrapes on metal | Right touches rung 11 | Left moves up its rope |
| **5.3-6.3** | **The slip:** the boot skates off, my view drops 25 cm and rolls, ropes snap tight, snow falls past into the dark | Right leg drops between the rungs; left stays on rung 9, knee bends | Both locked, arms go straight |
| 6.3-7.6 | Pull up, two hard breaths, ladder still swinging and settling | Right back up onto rung 11 | Both locked, elbows bend |
| 7.6-8.4 | Eyes on the far edge | Left to rung 13 | Right |
| 8.4-9.0 | Snow under me again | Right lands on snow | Left lets go of its rope |
| 9.0-13.4 | Run: ropes stream past, team grows, sun flickers behind them | 11 steps of 0.4 s, 0.9 m each | Opposite arm swings with each foot |
| 13.4-14.2 | First teammate steps forward, arm out | Two short braking steps | Right hand reaches |
| 14.2-15.0 | Gloves close on each other, I am pulled in; the others move | Both feet planted | Right locked in theirs, left on their shoulder |

Something new: 0 s ladder, 5.3 s slip, 9 s run, 13.4 s team.

## Three stills

1. Start, 0.6 s: boot on the first rung, the gap below
2. Most dangerous moment, 5.9 s: leg through the ladder, ropes tight
3. End, 14.7 s: the grip, team against the low sun

**Picked:** none yet. Nothing is animated before the pick.

## Render time, measured on the cloud machine (4 processor cores, no GPU)

Stand-in scene: snow surface, ladder, low sun, motion blur, OpenImageDenoise, 1920x1080. No hands, cloth, people or scans yet, so the real film is slower.

| Quality | One frame | 900 frames | Fits in 9 hours |
|---|---|---|---|
| 32 samples, light passing into the snow | about 7 min | about 105 h | 1.3 s of film |
| 16 samples, plain white snow, 3 bounces | 55 s | about 14 h | 9.8 s of film |

Real scene, no motion blur yet, 1920x1080, 48 samples: 4 to 9 minutes for one frame. 900 frames would take about 65 to 135 h here, so the full film does not fit in one night on this machine.

## Rungs

Rung 1 now lies on the near snow at y = 0.55 m, and rung 11 hangs over the middle of the gap. The gap ends after rung 17, so the crossing needs two more steps after the slip than the table says. Fix the table after the pick.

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
