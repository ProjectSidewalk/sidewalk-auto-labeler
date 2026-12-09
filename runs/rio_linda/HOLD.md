# HOLD: do not send this run to Project Sidewalk

**Decided 2026-12-07 by Jon (recorded here 2026-12-09).** None of this run's labels go to any Project Sidewalk
server, test or prod, until Jon lifts the hold. When he does, delete this file in the same commit that records why.

Why: the ground-truth review gave unbiased precision 0.739 and recall 0.667. Most of the false positives come from
the truck-roof camera rig (Labpano). The split and the numbers are in ProjectSidewalk/RampNet#309,
`docs/rio_linda_split_309.md` on branch `benchmark/rio_linda`. City registration is also still open.

`send_to_ps.py` does not read this file. The hold is enforced by the rule that every Project Sidewalk write needs
Jon's clearance of the exact plan.
