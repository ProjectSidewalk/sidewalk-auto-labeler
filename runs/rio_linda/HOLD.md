# HOLD: do not send this run to Project Sidewalk

**Decided 2026-12-07 by Jon (recorded here 2026-12-09).** None of this run's labels go to any Project Sidewalk
server, test or prod, until Jon lifts the hold. When he does, delete this file in the same commit that records why.

Why: the ground-truth review gave unbiased precision 0.739 and recall 0.667. Most of the false detections in the
review are rolled curbs (corrected 2026-12-14, below). The split and the numbers are in ProjectSidewalk/RampNet#309
(not merged as of 2026-12-14), `docs/rio_linda_split_309.md` on branch `benchmark/rio_linda`. City registration is
also still open.

**Correction, 2026-12-14.** This file first blamed the truck-roof camera rig (Labpano). That is the finding for Rio
Linda's separate Crosswalk run (`docs/crosswalk-send-gate.md`), not for this CurbRamp run. The one spot on the truck
where CurbRamp was found firing repeatedly holds 9 of the run's 4,533 detections at confidence 0.30 or above, and none
at 0.55 or above (method in ProjectSidewalk/sidewalk-auto-labeler#237). The review covered 148 detections at 0.55 or
above on 125 panos: 109 true, 35 scored false (one a duplicate), 4 unsure. Of the 35, 20 are rolled or sloped curbs
that the rater had marked unsure; the 2026-12-07 ruling that rolled curbs are not curb ramps made them false. The 0.739
is the 120-pano unbiased sample: 88 true, 31 scored false, 17 of them rolled. Whether the CurbRamp validator (the second
model that checks detections) or a higher threshold would help is in ProjectSidewalk/RampNet#321 (merged 2026-12-24;
inconclusive).

**Update, 2026-12-24: nothing tried so far lifts the hold.** The DINOv3 detector repeats all 20 rolled-curb detections.
A check trained on people's votes was ruled out before training, because votes in other cities hold almost no rolled
curbs: about 11 estimated, against the 50 set beforehand (local branch `overnight/ramp-filter`, `REPORT.md`).

`send_to_ps.py` does not read this file. The hold is enforced by the rule that every Project Sidewalk write needs
Jon's clearance of the exact plan.
