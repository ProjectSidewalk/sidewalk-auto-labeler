# Plan 2, 2026-12-24 (MST): a second-stage check for ordinary false curb ramps

Written and committed before any new count, crop, feature or fit. Rolled curbs are closed (REPORT.md) and are not a target.

**Question.** Can a small check trained on people's votes remove more ordinary false ramps (driveways, plain corners) than
what we already have, at equal recall? The baseline is the site's validator fused with the detector score:
1.1829 logit(det) + 0.2004 logit(validator), RampNet issue 258. The plain threshold is shown for reference only.

**Already seen, so not blind.** The baseline's and threshold's results on all 12 reviewed towns (REPORT.md). The October
study's validator results, and my own threshold results, on the voted AI labels in the held-out cities.

## Cities
- **Held out, read once:** Laurens, Richmond, Juneau, Vancouver WA. Rows: AI-placed CurbRamp labels settled by votes (240 rejected,
  3,864 confirmed). Their votes, benchmark splits and crops enter no training, choice or dev table for the new check.
- **Development (reviewed ground truth, read many times):** Annapolis, Bayonne, Bend, Budapest, Clovis, Gainesville, Morgantown,
  Paterson. Sao Paulo only helps fit the combiner (the baseline was fitted there). manual_gold is reported apart, never used to choose.
- **Training:** settled votes from every other city. Out: the towns above, Rio Linda, Lyon. Private cities may train; none is named.
- The baseline validator trained on 19 cities, none of them a development or held-out city (RampNet verifier_258.md, leakage check).
  Its scores are therefore used only on development and held-out rows, never on training votes.

## The check
- Input: the production crop (90 degree view, 6100/depth half-size, 640 px) centred on the point.
- Frozen DINOv3 ViT-L/16 at 512 px: CLS, mean patch, and mean of the central 4 x 4 patches, concatenated.
- Rows: round-3 validator crops (human votes), plus peaks of the released and DINOv3 detectors at >= 0.05 that match a settled vote.
  Classes are balanced inside each of these two sources, so the source cannot predict the class. True peaks are capped at 5 per false one.
- One logistic regression; its penalty is chosen by leave-cities-out AUC on training votes only. No other settings are searched.
- **Arm A1** = detector logit + check logit. **Arm A2** = A1 + validator logit. The 3 or 4 combiner weights are fitted on the other
  development towns and Sao Paulo (leave one town out), candidates at >= 0.30.
- The baseline is given the same chance: published weights, and refitted leave-one-town-out. The stronger one on development is the bar.

## Development gate (released detector, detections >= 0.30, 8 towns)
Share of false ramps removed when one global cutoff gives up at most 1 point of recall (1% of all reviewed ramps). Pass needs all of:
1. gain over the baseline of at least +5 points;
2. town-bootstrap interval of the gain above zero (2,000 draws, cutoffs re-picked; 97.5% because two arms are tried);
3. no town loses more than 2 points of recall at that cutoff.
Also shown, not gating: panorama intervals, 2 points of recall, DINOv3 seed 1 detections, manual_gold, per town.
**If neither arm passes: stop, say so, leave the held-out cities unread.** No second recipe is tried for the gate.

## If it passes
Freeze weights and cutoff; Fable and Neon critique; then one read. Bar: at 1% of confirmed labels lost, more rejected labels removed
than the baseline, town interval above zero, no city losing more than 2 points with one cutoff. Known weakness: only 4 cities.

## Separate question: is the existing validator safe as an optional gate today?
All 12 towns plus Sao Paulo (flagged: its weights were fitted there). Development data, nothing new is trained.
- The cutoff on the fused score is set per imagery source (GSV, Mapillary, Panoramax), and each town is judged with a cutoff picked on the
  **other** towns of its source. Two ways to pick: (a) at most 1% of the pooled ramps lost; (b) no other town loses more than 1%.
- **Safe** = every town loses at most 2 points, and it removes more false ramps than the threshold picked the same way, town interval
  above zero. A source with a single town (Panoramax: Bayonne) cannot be certified; it is shown with the Mapillary cutoff.
