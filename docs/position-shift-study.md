# Position check without a second position (study, 2026-12-24)

**Result:** the rule finds large sideways shifts from one position and raised no false alarm on held-back
Google imagery. Its third pass mark could not be judged (2 eligible groups), so it is not proven on
Mapillary. Proposal: report it beside the current check, gate nothing. Whether it ever blocks a send is
Jon's call. Everything from "Set on" to the end of the pass marks was committed before the held-back runs
were read.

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
2. 8 m planted: 79 of 96, 82%. **Pass.** Found shifts are right to about 2 m (median).
3. Agreement with the other field: 2 of 2, because Mapillary's two fields almost never differ by 5 m
   in a suspect group. **Not judged:** two groups say nothing, and the plan should have set a minimum.

## Limits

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
