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

The question of ordinary false ramps is part 2, below.
Data: `../ramp-filter-data/` (Mac) and `/gscratch/scrubbed/jfroehli/overnight_1223/ramp-filter/` (klone, 67 MB, purged after 21 days).
Reproduce: `score_reads.py`, `match.py`, `finish.py`, `existing_tools.py`.

# Part 2: ordinary false ramps (plan `studies/ramp_filter/PLAN2.md`, d38b914, committed before any count or fit)

**Stopped at the development gate.** The new check does not clearly beat the existing validator. The held-out cities (Laurens, Richmond,
Juneau, Vancouver WA) were not read by it, so no Fable or Neon critique was needed. Nothing is packaged.

Trained on 16,916 voted points (5,787 false, 11,129 true) outside every development and held-out city: frozen DINOv3 ViT-L features, one logistic
regression. It learned the votes well (AUC on left-out cities 0.90 and 0.93) but on reviewed detections it is no better than the validator
(AUC alone 0.78 against 0.80).

8 development towns, detections >= 0.30, one global cutoff giving up at most 1 point of recall. Gain is against the baseline, by town.

| released detector: 282 false, 1,719 true | removed | gain, points | 97.5% by town | 95% by pano | worst town |
|---|---|---|---|---|---|
| threshold | 11% | -13.5 | [-25.8, -6.8] | [-21.1, -5.9] | Bayonne -2.0 |
| **baseline: validator + detector** | 24% | | | | Clovis -3.1 |
| A1: check + detector | 20% | -4.3 | [-10.3, +3.6] | [-10.5, +4.5] | Bayonne -3.0 |
| A2: check + validator + detector | 27% | +2.8 | [-5.5, +9.7] | [-5.8, +10.5] | Bayonne -3.3 |

The bar was +5 points, interval above zero, no town over 2 points. A2 fails all three. On DINOv3 seed 1 detections (409 false) A2 gains
+2.7 [-2.0, +12.0] and Bayonne loses 3.7. manual_gold (338 false): baseline 22%, A1 25%, A2 22%.
The cutoffs are picked on the rows scored, for every arm.

## Is the existing validator safe as an optional gate today? No.

13 towns, cutoff per imagery source, each town judged with a cutoff picked on the other towns of its source (`validator_gate.py`).

| cutoff rule | false removed: threshold / validator (12 towns, no Panoramax) | gain, 95% by town | towns losing over 2 points with the validator |
|---|---|---|---|
| (a) 1% of pooled ramps | 12% / 19% | +7 [+1, +14] | 5 of 13: Clovis 3.1, Juneau 3.0, Sao Paulo 2.5, Laurens GSV 2.3, Bayonne 2.3 |
| (b) no other town loses over 1% | 6% / 6% | -1 [-3, +2] | none (worst 1.4) |

A cutoff that helps is not safe, and the safe one is no better than raising the threshold. Per-source cutoffs do not cure the losses.
Sao Paulo fitted the validator's weights. Panoramax has one town (Bayonne, scored with the Mapillary cutoff), so it cannot be certified.

HOLD.md: the cause was already corrected on main (PR 237, merged 2026-12-24). Local branch `overnight/rio-linda-hold-note` (d8eddb2) drafts
the remaining update: RampNet PR 321 is merged, and nothing tried so far lifts the hold.

Not verified: other crop scales, fine-tuning, or training on reviewed detections instead of votes. The plan allowed one recipe.
