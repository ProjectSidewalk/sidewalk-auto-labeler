# NoSidewalk labels from the per-side student (proposal)

**Status: proposal, dry run only.** Part of #220. Nothing here is adopted, `send_to_ps.py` refuses to send
the type (`registry.DRY_RUN_ONLY`), and every quality number is on development data. Code:
`nosidewalk_labels.py` (placement), `detectors/nosidewalk.py` (the student), `scripts/emit_nosidewalk.py`
(the command), `scripts/nosidewalk_label_eval.py` (Laurens). Written by Claude Opus 5.6 (`claude-opus-5-6`).

## The gap

The student answers one question about one view: does this side of the street lack a sidewalk here? Project
Sidewalk needs points: a panorama and a pixel, on the right side, about every 12 m, once per place.

## Design

1. **Views.** Each panorama within 12 m of a street's centreline looks at both sides (90 degrees wide, 30 down,
   the training geometry). No view within 10 m of another street, where a side view looks down it, and none from a
   Mapillary panorama without a real reconstruction, whose image can be rolled by 90 degrees.
2. **Profile.** Each metre of each side gets the mean answer of the views within 8 m along the street, weighted by a
   4 m Gaussian. A metre no view reaches is unknown, never missing.
3. **Stretches.** A metre lacks a sidewalk when that mean exceeds `tau` = 0.5. `side_intervals` (PR 233) joins such
   metres across gaps up to 5 m and drops stretches under 10 m. **There is no score per side**, because
   pooling is what hides a sidewalk that ends partway.
4. **Points.** `round(length / 12)` per stretch, at least one, evenly spaced, each on a metre that itself
   lacks a sidewalk. Sideways: 6 m from the centreline, plus 1.75 m for each lane beyond two, at most 12 m. Dropped: points
   within 8 m of another street's centreline, points facing the median of a divided road (an opposing one-way street within 30 m) or a roundabout's
   island, and the weaker of two points within 6 m.
5. **Host.** Points are made on the ground first, and each goes to exactly one panorama, so two panoramas cannot
   label the same place. The host's own view must also say "missing" and contain the point
   (within 45 degrees of its direction); a point with no such panorama is dropped and counted. Newest month wins, then nearest. The pixel
   inverts the server's placement (`ps_placement`, its 2.34 m camera), so the map position is the intended one.
6. **Expectation.** Jon's rule on #220 (2026-12-12): label every street, rural ones too. The only exclusions are
   limited-access roads (`motorway*`, `motorroad=yes`) and `foot=no`.

## What is wrong with it

- `tau` = 0.5 is the student's natural midpoint and was not tuned. The other constants come from #216/#233 or from
  the expert labels (along-street gap: median 7.8 m, 75th percentile 12.2 m). A sweep on Laurens Mapillary moved
  precision by under 2 points for any spacing from 6 to 24 m.
- A stretch under 10 m gets no label at all.
- The point's sideways offset is a rule, not a measurement. On wide or oddly drawn streets it can land in the
  road or against a building.
- The view is one answer for about 14 m of street, so an end is only known to within several metres.
- Neighbouring panoramas make correlated mistakes. A parked car, a hedge or a curb-side sidewalk hidden by the capture
  car's roof fools all of them alike, and averaging does not help.
- Corners: the 8 m rule also drops the few legitimate points opposite a T junction.
- An old panorama counts as much as a new one in the profile; only the host prefers the newest.
- Existing human NoSidewalk labels are not consulted, so a send would add AI labels beside them.
- A street's own return leg (a loop) is not treated as another street, and an overpass counts as a junction.

## Results

**Laurens is development data, not a fresh test**: the 110 streets two expert auditors completed (#208),
scored from the stored views (at most 5 panoramas per street) against their labels. A label
counts as right when an expert NoSidewalk label lies within 12 m on the same side. 95% intervals resample streets.

| | Mapillary | GSV |
|---|---|---|
| labels | 471 | 571 |
| precision | 0.881 [0.836, 0.921] | 0.835 [0.781, 0.885] |
| precision if every seen place were labelled | 0.520 | 0.513 |
| recall of expert labels, where a view saw the place | 0.794 [0.745, 0.837] | 0.910 [0.870, 0.946] |
| recall of all 1,703 expert labels | 0.518 [0.448, 0.594] | 0.536 [0.461, 0.625] |
| partial sides: recall where seen | 0.717 [0.637, 0.790] | 0.864 [0.778, 0.937] |
| partial sides: the same with one 75th-percentile score per side | 0.372 | 0.626 |

One-score-per-side pooling has the higher precision overall (0.953 / 0.921) because it skips those partial sides.
**Where the sidewalk ends is not established**: only 38% (Mapillary, n 65) and 26% (GSV, n 58) of the expert
"ends abruptly" labels that were seen have an emitted end within 12 m. Precision here mostly measures picking the
right side: about 80% of the places seen on a side with both states are within 12 m of an expert label anyway.

**Juneau, a full run** (Mapillary, 3,896 panoramas, 7,792 views, 1,002 labels, 97 points dropped for want of a host).
No NoSidewalk labels exist there, so the check, written down before any score was read, is OpenStreetMap:

| OSM says the side has | streets | metres seen | called missing | labels per 100 m |
|---|---|---|---|---|
| a sidewalk | 72 | 16,100 | 7.7% [2.1, 13.9] | 0.55 |
| none | 13 | 3,232 | 85.5% [61.1, 96.4] | 5.75 |
| no tag | 91 | 20,432 | 54.1% [44.6, 63.7] | 3.56 |

Claude also looked at 48 random labels from the map-only placement (not ground truth): none on the wrong side and none
beside a plainly visible sidewalk, though in several a parked car or the capture car's roof hides the strip that matters.

## Dots on visible ground (`--segmenter`)

The map-only pixel assumes flat ground, so in steep Juneau half the dots land on a wall, building, rail or plants. With
`--segmenter`, `nosidewalk_ground.py` reads a Mapillary Vistas segmentation of the hosting view along the dot's
bearing: keep a dot already on ground; else the nearest strip of ground, toward the road first; else the line where the
road meets plants, a wall or a rail ("edge"). The first host in the usual order showing ground wins, then the first showing
an edge. If none does (mostly parked cars, or a mapped centreline so far off that the road edge would fall within
1.5 m of it), the label stays put and `labels.csv` says `flagged`. No label is dropped. The idea of reading the
road edge from the image comes from the NoCurbRamp "rule D" work.

The server computes the map position from the pixel, so the label moves on the map too, along its bearing only.

The rule was designed on half of Juneau's streets and frozen. Then a blind model read (Claude Fable, not ground truth)
judged 200 labels from the other 44 streets (40 of them in the sample) once, both placements, shuffled:

| held-back half, n 200 | map only | with segmenter | difference |
|---|---|---|---|
| on ground beside the road | 34.0% [27.3, 41.5] | 66.0% [56.3, 74.2] | +32.0 [23.1, 39.6] |
| wall, building, plants, rail | 50.0% | 22.0% | -28.0 [-35.4, -19.1] |
| roadway or vehicle | 16.0% | 12.0% | -4.0 [-8.5, +0.8] |
| on ground, the 152 not flagged | 41.4% | 83.6% [76.4, 89.7] | +42.1 [31.3, 51.6] |

66 labels got better and 2 got worse. Over all 1,002 labels 211 are flagged; only 10% of flagged ones sit on ground.
On Laurens, precision (0.881 / 0.835) and recall where seen (0.794 / 0.910) do not change when recomputed from
the moved positions, no label changes side, and the distance from the centreline stays about 1.7 m more than the nearest expert label's
(median difference 1.73 to 1.47 m on Mapillary, 1.70 to 1.72 m on GSV). Laurens is flat: 81 to 87% of its dots are kept where they were.
