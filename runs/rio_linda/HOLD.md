# HOLD: do not send this run to Project Sidewalk

**Decided 2026-12-07 by Jon (recorded here 2026-12-09).** None of this run's labels go to any Project Sidewalk
server, test or prod, until Jon lifts the hold. When he does, delete this file in the same commit that records why.

Why: the ground-truth review gave unbiased precision 0.739 and recall 0.667. Most of the false detections in the
review are rolled curbs, which are not curb ramps (corrected 2026-12-14, below). The split and the numbers are in
ProjectSidewalk/RampNet#309, `docs/rio_linda_split_309.md` on branch `benchmark/rio_linda`. City registration is also
still open.

**Correction, 2026-12-14.** This file first said that most of the false positives come from the truck-roof camera rig
(Labpano). That is true of the Crosswalk detector here (`docs/crosswalk-send-gate.md`), not of CurbRamp, which is what
this run holds:

- Of the 148 CurbRamp detections reviewed at 0.55 or above, 35 are scored false, and 20 of those 35 are rolled curbs
  (one rater, medium confidence; `benchmark/rio_linda/verdicts.json` at RampNet commit 4faa1065).
- Few CurbRamp detections stay at one place in the image from pano to pano, as a part of the vehicle would: 32 of the
  4,533 at 0.30 or above (0.7%), and none of the 35 false ones is among them. (Rule: within 0.005 of the same position
  on at least 8 panos of a sequence that span 100 m and 30 degrees of turn.)
- ProjectSidewalk/RampNet#321 was inconclusive on whether the CurbRamp validator helps tell rolled curbs from ramps.
  Raising the RampNet threshold from 0.55 to about 0.58 drops 6 of the 20 rolled curbs and 2 of the 109 true
  detections, but that value was fitted to these same ratings and is not a recommendation.

`send_to_ps.py` does not read this file. The hold is enforced by the rule that every Project Sidewalk write needs
Jon's clearance of the exact plan.
