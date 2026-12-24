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
   within 8 m of another street's centreline, points in the median of a divided road (OSM one-way pair with one name),
   and the weaker of two points within 6 m.
5. **Host.** Points are made on the ground first, and each goes to exactly one panorama, so two panoramas cannot
   label the same place. The host's own view must also say "missing". Newest month wins, then nearest. The pixel
   inverts the server's placement (`ps_placement`, its 2.34 m camera), so the map position is the intended one.
6. **Expectation.** Jon's rule on #220 (2026-12-12): label every street, rural ones too. The only exclusions are
   limited-access roads (`motorway*`, `motorroad=yes`) and `foot=no`.

## What is wrong with it

- `tau` = 0.5 is the student's natural midpoint and was not tuned. The other constants come from #216/#233 or from
  the expert spacing. A sweep on Laurens moved precision by under 2 points for any spacing from 6 to 24 m.
- The point's sideways offset is a rule, not a measurement. On wide or oddly drawn streets it can land in the
  road or against a building.
- The view is one answer for about 14 m of street, so an end is only known to within several metres.
- Neighbouring panoramas make correlated mistakes. A parked car, a hedge or a curb-side sidewalk hidden by the capture
  car's roof fools all of them alike, and averaging does not help.
- Corners: the 8 m rule also drops the few legitimate points opposite a T junction.
- An old panorama counts as much as a new one in the profile; only the host prefers the newest.
- Existing human NoSidewalk labels are not consulted, so a send would add AI labels beside them.
