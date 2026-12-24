# Ramp filter: stopped at the feasibility check (2026-12-24)

**Not feasible for rolled curbs.** The rule frozen before the counts (`studies/ramp_filter/FEASIBILITY_RULE.md`, 20a977d)
needed all three clauses. The third fails, so no filter was trained, no rule was pre-registered, no held-out city was read.

| clause | bar | found | |
|---|---|---|---|
| F1 enough rejected labels with pixels | 400 panos, 10 cities, none over half | 543 panos (638 labels), 26 cities, largest 35% | pass |
| F2 the detector makes these mistakes | 200 | 250 peaks on people's points (released, >= 0.30) + 240 rejected AI labels | pass |
| F3 rolled curbs can be found, outside Rio Linda | about 50, 2 cities | about 11 (7 + 4; adding interval ends 3 to 47) | **fail** |

F2 was not blind: the 240 (as 233) had been seen in an earlier doc before the rule was written.

- Public API, 570,408 CurbRamp labels, 48 cities, keyed on city + label_id. Rejected 3,899 (3,659 placed by people, 240 by AI: Laurens 106,
  Vancouver WA 62, Richmond 48, Juneau 24). All but 3 of the people's are on GSV; 178 of the AI's are on Mapillary. Confirmed 63,366.
- No comment on a CurbRamp label names a rolled or mountable curb. Driveways are the named cause (644 rejected labels).
- Blind cause reading by Claude Opus 5.6 (an opinion, not ground truth), 237 crops. On Rio Linda it found 17 of 20 rolled corners and
  cleared 48 of 55 others (balanced accuracy 0.86, bar 0.75). Elsewhere it called 2 of 102 and 1 of 60 rolled. Its false-alarm rate on
  Rio Linda (7 of 55) means those 3 are also compatible with none. The 102 came from the first half of the detection run.
- Weights check: peaks equal the stored caches exactly on Rio Linda and Laurens Mapillary, both models.

- Slip: 8 of the 237 codes were miscopied when saved, and this was noticed after the key was opened. They were restored from the
  transcript of the original reading. The miscopied file gave 0.85, 2 of 102, 2 of 60 and about 15 points: the same verdict. The reads were
  hashed and scored in one step, not committed before the key was opened.

## The bar a filter would have to beat (no training here)

Share of false ramps removed, starting at 0.30, 12 reviewed towns. Existing validator = the site's CurbRamp validator fused with the
detector score, weights from RampNet issue 258. Cuts are chosen on the scored data for both arms, so both are optimistic.
Intervals: 95%, 2,000 resamples. Development data only.

| detector (false / true) | recall given up | threshold (by pano) | existing validator (by pano) | gain by pano | gain by town |
|---|---|---|---|---|---|
| released (361 / 2,477) | 1 point | 11% [7, 15] | 21% [15, 26] | +10 [3, 16] | +10 [1, 17] |
| released | 2 points | 19% [13, 25] | 30% [24, 37] | +12 [3, 19] | +12 [3, 20] |
| DINOv3 s1 (516 / 2,653) | 1 point | 9% [6, 15] | 20% [15, 24] | +11 [4, 15] | +11 [2, 16] |
| DINOv3 s1 | 2 points | 18% [14, 23] | 25% [21, 30] | +7 [1, 13] | +7 [0, 13] |

The existing validator misses the example bar (30% for 1 point). With one pooled cut it also costs Clovis 3.1, Juneau 2.4 and Bayonne 2.3 points.

Rio Linda: hold unchanged. Both detectors make the same rolled-curb mistake (DINOv3 repeats 20 of 20).

Not tested: whether a filter for other causes (driveways, plain corners) could be trained from these votes. The stop rule ended the track first.
Data: `../ramp-filter-data/` (Mac) and `/gscratch/scrubbed/jfroehli/overnight_1223/ramp-filter/` (klone, 67 MB, purged after 21 days).
Reproduce: `score_reads.py`, `match.py`, `finish.py`, `existing_tools.py`.
