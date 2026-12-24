# Position check without a second position (study, 2026-12-24)

**Result:** the rule finds large sideways shifts from one position and raised no false alarm on held-back
Google imagery, in one city. Its third pass mark could not be judged (2 eligible groups), so it is not
proven on Mapillary or Panoramax, where it is needed. **Not ready to report beside the current check:**
nobody has looked at what its suspect groups are (15 on held-back Mapillary, 9 on Panoramax, 22 in
Clovis), so a line in a run report could not be read. Next step, if any: look at those groups on aerial
imagery. It gates nothing either way. Everything from "Set on" to the end of the pass marks was committed
before the held-back runs were read; the review notes below were added after (2026-12-24).

## Plan

`position_check.py` gates only Mapillary, and only when its other position field is on the street.
GSV, Panoramax and "both off" Mapillary sequences pass unjudged. `scripts/position_shift_study.py`
tests a rule that needs one position: does one shift of the whole group put it on the streets?

**Set on:** Bend, Gainesville (GSV), Clovis (Mapillary). **Read once, after this commit:** Paterson
(GSV); Annapolis, Morgantown, Laurens, Juneau, Petersburg, Honolulu, Richmond (Mapillary); Bayonne,
Lyon (Panoramax).

Pass marks, for groups with streets in two directions:

1. Paterson as captured: at most 5% suspect. GSV positions are taken as good, so these are false alarms.
2. Paterson with an 8 m planted shift: at least 70% found.
3. Mapillary: where a suspect group's two position fields differ by 5 m or more, the fitted shift
   moves it closer to the other field in at least 75% of groups. The rule never sees that field.

Panoramax has no reference, so its rate is reported, not judged. No production default changes
whatever the result.

## Results

| Run | Source | Groups with streets in two directions | Suspect as captured |
|---|---|---|---|
| Paterson | GSV | 97 | 0 |
| Annapolis | Mapillary | 85 | 3 |
| Morgantown | Mapillary | 89 | 1 |
| Laurens | Mapillary | 16 | 3 |
| Juneau | Mapillary | 19 | 0 |
| Petersburg | Mapillary | 64 | 5 |
| Honolulu | Mapillary | 33 | 2 |
| Richmond | Mapillary | 21 | 1 |
| Bayonne | Panoramax | 66 | 9 |
| Lyon | Panoramax | not read: the street service timed out twice | |

| Planted shift, Paterson | Found |
|---|---|
| 3 m | 7 of 96 |
| 5 m | 36 of 94 |
| 8 m | 79 of 96 |
| 10 m | 77 of 97 |

1. False alarms: 0 of 97 (95% upper bound about 4%). **Pass.** At most 150 groups per run are sampled.
   The bound treats the groups as independent. They are one city, one street map and shared drives, so
   it says little about another city: Clovis, a development run, had 22 of 83.
2. 8 m planted: 79 of 96, 82%. **Pass.** Found shifts are right to about 2 m (median). Of all 150
   sampled groups, judged or not, that is 79 (53%): a third of groups have streets in one direction.
   The plant moves a whole group at once, which is kinder than one drifted drive inside a month's square.
3. Agreement with the other field: 2 of 2, because Mapillary's two fields almost never differ by 5 m
   in a suspect group. **Not judged:** two groups say nothing, and the plan should have set a minimum.

## Limits

- The half that judges is not independent of the half that fits: the two are interleaved panos of the
  same streets. It guards against scatter, not against a fit to one odd street.
- A car that keeps to its lane and turns a corner is off both streets by the lane offset, and one
  diagonal shift fixes both legs. From 3.5 m of offset that shift passes 5 m. It fits at most 4 of the 15
  held-back Mapillary suspects, 6 of Clovis' 22 and none of Bayonne's 9 (both axes at least 2.5 m, under
  7.1 m in all), so it is not the main cause, but those cannot be told from drift here.
- A Google group is a month in a 500 m square, which can mix drives. A drift in one drive of several is
  diluted, and one that crosses a square's edge is split.
- Streets off the town's two main directions count for neither direction, so a group on them reads as
  one-way and is not judged.

- Many groups have streets in one direction only and are not judged: 35% in Paterson, 56% in Bayonne.
- Shifts under 5 m are invisible by design. The street map itself can be off by that much: Clovis, one
  of the development runs, had 22 of 83 groups suspect, and this study cannot say whether the cameras
  or the map are off there.
- **A position that is late or early along the street stays on the street.** This rule and the current
  check both miss that. Honolulu is the example: its raw fix trails the images by about 3 seconds, yet
  only 2 of 33 groups are suspect. That needs the turn test from the crosswalk grouping work.
- Honolulu, Petersburg and Richmond files hold only panos kept for the crosswalk runs.
- Bend and Gainesville were used to set the 5 m limit, so their false-alarm rates (1 of 105, 1 of 104)
  are not independent.
