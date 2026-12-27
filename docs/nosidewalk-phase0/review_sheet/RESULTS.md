# Review sheet results (Jon, 2026-12-11)

Verdicts: `verdicts_jonf_2026-12-11.json` (58 of 58 answered; Shadows 53 was set while rating, which is PS's own
image-adjustment control). Cards are joined to `selection.csv` by card number. All views are on the Laurens
**dev** split; no test-split row was used.

## The question

Dev streets 18, 30, 46, 67 and 82 have both sides "present" (no expert NoSidewalk label), yet several Mapillary
views on them score at or below the Seattle tau. Is the segmenter missing a sidewalk that is there, or is the
sidewalk really absent there but unlabelled?

## Answer

Of the 19 low views on the sheet (17 on focus streets, 2 controls; the rig check's 20th low view, on 98:right, was
not drawn into the sheet):

| Jon's verdict | low views | where |
|---|---|---|
| sidewalk (the model missed it) | 11 | 18 (4 views, all on the two tilted panos), 30 (2), 82 (4), control 33:right (1) |
| partial | 4 | 46:left (1), 67:left (2, gravel alley), control 128:left (1, gravel driveway) |
| none | 3 | 46:left (2), 82:left (1) |
| can't tell | 1 | 82:left (fire station, wide concrete aprons) |

Of the 39 views the model did **not** score low, Jon called 38 sidewalk and 1 partial (card 48, 46:left: "might
just be a residence walkway but maybe an abruptly ending sidewalk").

So the low tail is **mixed**: about 58% model misses (11 of 19), about 37% real gaps (7 of 19) the expert labels do not record.

- **Model misses, three kinds.**
  1. Tilted panoramas: street 18's four low views all come from 625051887284481 and 812899098230806. Mapillary
     gives these two a placeholder, exactly level orientation, but the images are tilted steeply, so the
     segmenter saw a sideways image. 15 of the 762 Laurens study panos carry such a placeholder (14 under the first, rounding-sensitive rule; corrected after PR 224 review 1).
  2. Downtown storefront sidewalks: streets 30 and 82, where pavement runs from building face to curb. Jon's
     notes flag "sidewalk next to storefronts/buildings" repeatedly.
  3. Large driveway and apron areas (82:right, "massive driveways, a gravel area, and railroad tracks").
- **Real but unlabelled gaps.**
  - 46:left looks like a genuinely partial side: 2 none and 2 partial among its 5 views.
  - Gravel alleys and driveways that interrupt a concrete sidewalk (67:left, 128:left) are a **rubric question**.
    Jon: "could be labeled as 'surface problem' or as 'no sidewalk'".

## What it means for the pooling choice (PR 216)

- The Mapillary min2 specificity loss (1.000 to 0.894 at the Seattle tau) is not all model error. Part of it is
  partial sides that the face-level truth calls present. Part is fixable input error: placeholder-pose panos.
- **Not yet measured:** how much the dev numbers move if placeholder-pose views are dropped. That needs a dated
  amendment first (Jon's decision).

## Addendum: what the PS labels say at the same spots (snapshot 2026-12-09)

Labels within 25 m of each pano on the same street edge, from `snapshot_2026-12-09/raw_labels.csv.gz`. Every one
is Jon's, as an expert labeller in PS. Side tags agree with the geometry: left-side labels lie toward the view's
face bearing, right-side labels opposite.

- **Gravel gaps** (cards 15 and 17 on 67:left, card 34 on 128:left): in PS these are **SurfaceProblem
  "sand/gravel"** (with "debris" on 128:left), not NoSidewalk. By the expert's own PS practice, a gravel
  interruption is a surface problem on a sidewalk that is present. Under that rubric these 3 "partial" views
  are model misses.
- **46:left** (cards 4 and 52 "none", 28 "partial", 48 "partial"):
  - In PS the left side carries SurfaceProblem "narrow sidewalk, grass, bumpy" right beside the pano (0.7 to
    7 m). That is an overgrown, narrow sidewalk.
  - The NoSidewalk labels on street 46 ("ends abruptly") are all on the **right** side.
  - So in PS the left side is present but overgrown. On the sheet's crop it read as absent. This is a
    disagreement between the same rater's two reads, and it comes from overgrowth.
- **82:left** (card 3 "none", card 12 "can't tell"): PS has only SurfaceProblems there (cracks, rail track). No
  NoSidewalk.

**Revised reading of the low tail.** Taking PS's labels as the rubric, almost every low view is on a side
where a sidewalk exists. The low tail is therefore mostly model error, not missing truth. Causes:

1. tilted panoramas (4 views);
2. storefront pavement (streets 30 and 82);
3. surfaces that do not look like concrete sidewalk: gravel gaps (3 views) and grass overgrowth (46:left).

Only the 82:left fire-station aprons stay genuinely unclear. So the "about 37% real gaps" above overstates it.
Gaps the expert labels do not record are at most 2 views (card 3 and card 12).

### Correction: matched to each card's field of view (same day)

The addendum above matched labels on the same street edge within 25 m of the pano. That is looser than what a
card shows. Re-matched here to labels within the card's field of view: within ±50° of the face bearing and
within 20 m, using the label's estimated position, so labels placed from neighbouring panos count. Every Laurens
PS label is on Mapillary imagery captured 2025-11, the same capture as the sheet.

| card | face | sheet | PS labels in view |
|---|---|---|---|
| 15 | 67:left | partial | none |
| 17 | 67:left | partial | SurfaceProblem sand/gravel (8 m), cracks, height difference |
| 34 | 128:left | partial | SurfaceProblem debris + sand/gravel (4 m), grass |
| 4 | 46:left | none | SurfaceProblem grass + bumpy + narrow sidewalk (3 m), grass |
| 52, 28, 48 | 46:left | none, partial, partial | **none** |
| 3 | 82:left | none | SurfaceProblem cracks (10 m), height difference, rail track |
| 12 | 82:left | can't tell | SurfaceProblem cracks (9 m) |

What still holds:

- Gravel gaps are labelled in PS as SurfaceProblem "sand/gravel" (cards 17 and 34).
- Card 4's "none" sits on a side PS records as an overgrown, narrow sidewalk.
- At card 3 and card 12, PS puts surface problems on the surface in view. That surface could be the fire
  station's concrete apron rather than a sidewalk, so these two stay unclear.

What does not hold: **cards 52, 28 and 48 (46:left) have no PS label in view at all.** PS is silent there, so
those three are not evidence of a sidewalk. The face counts as "present" only because nobody placed a NoSidewalk
there. Unlabelled gaps on the sheet are therefore **up to 5 views** (52, 28, 48, plus 3 and 12), not "at most 2".

The direction of the conclusion is unchanged but weaker: the low tail is mostly model error (tilt, storefronts,
gravel), plus a residue of about 5 views where the face truth may miss a real gap, concentrated on 46:left.
