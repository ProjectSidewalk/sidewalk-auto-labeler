# Position check without a second position: study plan (2026-12-24)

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
