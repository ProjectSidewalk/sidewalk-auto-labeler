# Review sheet results (Jon, 2026-12-11)

Verdicts: `verdicts_jonf_2026-12-11.json` (58 of 58 answered; Shadows 53 was set while rating, which is PS's own
image-adjustment control). Cards are joined to `selection.csv` by card number. All views are on the Laurens
**dev** split; no test-split row was used.

## The question

Dev streets 18, 30, 46, 67 and 82 have both sides "present" (no expert NoSidewalk label), yet several Mapillary
views on them score at or below the Seattle tau. Is the segmenter missing a sidewalk that is there, or is the
sidewalk really absent there but unlabelled?

## Answer

Of the 20 low views (18 on focus streets, 2 controls):

| Jon's verdict | low views | where |
|---|---|---|
| sidewalk (the model missed it) | 11 | 18 (4 views, all on the two tilted panos), 30 (2), 82 (4), control 33:right (1) |
| partial | 4 | 46:left (1), 67:left (2, gravel alley), control 128:left (1, gravel driveway) |
| none | 3 | 46:left (2), 82:left (1) |
| can't tell | 1 | 82:left (fire station, wide concrete aprons) |

Of the 38 views the model did **not** score low, Jon called 37 sidewalk and 1 partial (card 48, 46:left: "might
just be a residence walkway but maybe an abruptly ending sidewalk").

So the low tail is **mixed**: about 55% model misses, about 35% real gaps the expert labels do not record.

- **Model misses, three kinds.**
  1. Tilted panoramas: street 18's four low views all come from 625051887284481 and 812899098230806. Mapillary
     gives these two a placeholder, exactly level orientation, but the images are tilted steeply, so the
     segmenter saw a sideways image. 14 of the 762 Laurens study panos carry such a placeholder.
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
