# Putting the NoCurbRamp label on the curb: rule D2 (#169)

`corner_labels.py` finds corners without a curb ramp (docs/corner-labels-169.md) and gives each a
label point computed from maps. That point is off the curb too often to send. Rule D2 moves it to
the curb the panorama shows, or gives the corner no label.

## The rule

`scripts/curb_placement.py`, frozen on 2026-12-23. All numbers are constants there.

1. **View.** A 90-degree view towards the corner, pitched 25 degrees down, from the label's own
   panorama. Mask2Former (Swin-L, Mapillary Vistas, pinned revision) names every pixel.
2. **Ground.** The classes are laid on flat ground, camera 2.5 m up, 10 cm cells, 8 m around the
   map's label point.
3. **Edge.** The street edge nearest the label point. A driveway's cut costs 3 m extra, so a full
   curb nearby wins. A median thinner than about 1.5 m is not an edge.
4. **Decision.** The first view whose edge is within 6 m, with at most 60% of the ground in between
   hidden, decides. The second-ranked panorama is read only when the first cannot. If the edge is
   not a full curb there is no label.
5. **Nudge.** 0.3 m away from the street, onto the curb.
6. **Screens.** No label when under 2.0 m2 of sidewalk is seen within 5 m of the label point, or
   when the label would leave the corner's own sector of the intersection. The sector limit was
   added when the code was ported; it removed none of the labels in the checks below.

## Evidence

One city (Vancouver, WA), Street View only.

| check | who | at the curb | in the street | rest |
|---|---|---|---|---|
| **60 fresh corners, blind, scored once 2026-12-27** | **Jon** | **54 of 60** (Wilson 95%: 0.80 to 0.95) | **0** | 5 on a driveway apron, 1 can't tell |
| 62 labels from 80 fresh corners, 2026-12-23 | a model read, not truth | 56 of 61 decided | 0 | 5 on an apron, 1 can't tell |

The bar, declared before the images were fetched, was 54 of 60 with at most 2 in the street. This is
a **narrow pass**: one more miss would have failed it. Of the 6 dots not at the curb, 5 are on driveway
aprons, where a full curb ends beside a driveway cut. The ratings are not in the repo.

What this does **not** show:

- that the corners lack a ramp or need one. Jon judged where the dot is, not whether the label is
  right. docs/corner-labels-169.md has what is known about that;
- anything about another city, or about Mapillary or Panoramax images;
- how many labels it costs exactly. About 77% of the corners tried got a label (62 of 80, 60 of 78).

The segmenter ran on a laptop CPU in fp32, on panoramas shrunk to 8192 x 4096. Another device or
precision may move a class boundary by a pixel.

## Known limits of the rule

Both were found in review on drawn streets, after the rule was frozen. The rule was **not** changed: a
change needs a new check, declared in advance.

- **A tilted camera can slide the label along the block.** The rule assumes a level camera 2.5 m up and
  does not read the recorded tilt. The label still lands at the street's edge, but not at the corner.
  With the camera 17 m away it is 1.5 m from the corner when level, 6.6 m when tilted nose-up by 2
  degrees and 10.7 m at 3 degrees; from 21 m at 3 degrees, 16.9 m. The rule itself reports a move of
  2.1 to 2.8 m, and the sector check passes, because both use the same wrong ground. In the pilot file
  22 of the 149 labels are more than 15 m from the camera, and 24 panoramas record more than 2 degrees
  of tilt. That tilt is against gravity, not against the road, so this is exposure, not a count of
  misplaced labels. A limit near 15 m would bound it.
- **A curb cut at the corner itself moves the label 3 m instead of withholding it.** The cut costs 3 m
  extra, so a full curb beside it wins. If the cut is a curb ramp that the detector missed, the label
  sits next to a real ramp. The 5 driveway-apron dots above are the same kind of miss.

## The sidewalk layer is a local input

`corner_labels.py build --sidewalk-presence <file>` drops the corners that a file of sidewalks says
have none. The file is an input, not part of this repository, and neither is anything that repeats it
corner by corner: pass a path outside the checkout and write the build outside it too. `build.json`
keeps the layer's path and sha256; `unlabeled.csv` beside it lists the dropped corners and must not be
committed. Without the flag the build works, but also proposes corners that have no sidewalk; D2's own
screen may not remove them all.

## The Vancouver test-server pilot

Rule written on 2026-12-27, before any corner was drawn or any label of it seen.

- **200 labels**, one per intersection, **residential** corners only (at arterials Jon called 22 of
  34 corners not safe to cross, so a missing ramp is not the right label there).
- **Draw:** `nocurbramp_place.py draw`, seed 20261227. A corner is passed over when D2 gives it no label. No corner is dropped by eye.
- **Left out:** the 6 intersections and 6 panoramas of the smoke labels already on the test server
  (89735 to 89740), the intersections of the two earlier placement checks, and the 60 dots Jon
  rated. As in the earlier pilot, corners seen in the galleries or read by a model stay in; the
  pilot's record counts them.
- **Panoramas:** only what is on disk (`--on-disk`: the draw is among corners whose first panorama
  is there; those came from earlier random draws, never from a label's result). A corner that needs a
  second panorama we do not hold is skipped and counted. If this gives fewer than 200, the pilot is
  what it gives. The same draw without `--on-disk` is the order for a full 200.
- **It was not sent.**

**What it gave (2026-12-27): 149 labels, not 200.** The draw had 197 corners; 22 showed no full curb,
17 no sidewalk and 9 no usable view. No label left its sector. The pilot file, the draw and the images are
not in the repo. Its dry run is clean and `presend_guards.py` says it would be sent.

- **133 of the 149 labels are at corners models had already read**, some of them while the rule was
  being made, so this file tests the path to the server better than it tests the rule. 16
  are new.
- **A model looked at 40 of the 149** (seed 40, dots drawn at the pixel the server would get; a
  model read, not truth): 29 clean, 2 plain failures (one in the middle of a driveway, one past the
  end of the curb at a dead end), 8 where a full curb slopes down into a driveway, which a strict
  rater could call an apron, and 1 on a sloped curb it could not settle. None in the street.
- **A full 200 of mostly new corners** needs 237 more corners' panoramas: 447 files, both views.
