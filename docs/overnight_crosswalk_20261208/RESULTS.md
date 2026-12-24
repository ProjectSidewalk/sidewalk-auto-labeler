# Overnight crosswalk results, 2026-12-07 → 12-08

## Preface, 2026-12-09: reading this hand-off note in the repo

Added by Claude Opus 5.5 (`claude-opus-5-5`) after review 1 of PR 214, which is how this file reaches main (the
overnight branch never had its own PR). Everything below the preface is the hand-off note as written on 12-08,
except six small edits, each marked "corrected 2026-12-09" or "trimmed to the decision, 2026-12-09", and one dated
addendum ("Petersburg addendum, 2026-12-09", under Task 3's CurbRamp follow-up). Its "Nothing was sent; no PR" and "a copy of
this file" lines describe the night itself.

**Scratch names in the body, and what they are in the repo.** Files committed here sit in
`docs/overnight_crosswalk_20261208/` and scripts in `scripts/overnight_20261208/`.

| Name in the body | In the repo |
|---|---|
| `OVERNIGHT_2026-12-08.md` (the brief) | not committed |
| `wt-xwalk-overnight/scripts/overnight_20261208/*.py` | `scripts/overnight_20261208/` |
| `xwalk_overnight/out/e1_score.json` | `e1_score.json`: the summary the scorer prints (rules, per class, per rig, agreement counts). The per-label list of the 38 gate disagreements is not committed. |
| `xwalk_overnight/out/e2/e2_juneau.json`, `e2_report.json` | same names |
| E2 corroboration sample output (`e2_corroboration_sample.py`) | `e2_corroboration.json` |
| `xwalk_overnight/out/e2/e2_<city>.json` (per-label shares), `e2_report_noe1.json` | not committed |
| `xwalk_overnight/out/e3/e3_recall.json`, `e3_predictions_r3.csv` | same names |
| `xwalk_overnight/out/e3/e3_candidates.csv`, `e3_validator_labels.csv` | not committed |
| `xwalk_overnight/out/e4_gemini.json`, `e4_placebo.json` | same names |
| `xwalk_overnight/out/e5/e5_<city>.json`, `e5_<city>_with_ramp.json`, `e5_corroboration_<city>.json` | same names |
| `xwalk_overnight/out/e5/e5_mly_cache.json` (Graph API cache) | not committed |
| `xwalk_overnight/day2/day2_city_table.json` | `day2_city_table.json` |
| `xwalk_plan/mly_probe/e1_freeze_2026-12-08.json` | `e1_freeze_rating_pages_2026-12-08.json` (sha256 `0cd9d7f9…`; the same bytes are on main as `docs/figures/crosswalk-send-gate/data/e1_freeze_rating_pages_2026-12-08.json`) |
| `xwalk_plan/PR_DRAFT_crosswalk_send_gate.md` | not committed; it became PR 206, the merged send gate (`docs/crosswalk-send-gate.md`) |

Not in the repo either: Jon's Juneau votes file, the run files (`results.jsonl`), the recall285 marks, the per-pano
masks and the crops. The klone and scratchpad paths in the body are as recorded at hand-off; this preface does not
confirm that they still exist. Two tables have no committed source: E3's "validator verdicts by candidate kind and
position" (it needs `e3_candidates.csv`) and the s4 placebo row of E4 (16 / 18 and 24 / 22; `e4_placebo.json` holds
the four Gemini legs only).

**Superseded since the night.**
- Decision 4 and E1's "next step" (the Vistas-trained segmenter in the send path): decided by Jon on 2026-12-08;
  the gate merged as PR 206.
- "E1 on a second voted city before any adoption": overtaken. The gate was scored prospectively on the Rio Linda
  and Richmond pages (`docs/crosswalk-send-gate.md`, "Prospective") and then on two GSV cities, Teaneck and St.
  Louis (`docs/crosswalk_gsv_test_20261208/RESULTS.md`).
- Day 2, task 1 ("to score after Jon rates"): scored in `docs/crosswalk-send-gate.md` with
  `scripts/crosswalk_gate_score.py`. The merged code's verdicts differ from this freeze on 5 of 190 cards. The whole
  difference is the quality-95 JPEG step that the overnight script adds (`docs/crosswalk-send-gate.md`, "Pixels";
  Amendment 2 of `docs/crosswalk_gsv_test_20261208/PREREGISTRATION.md`).
- Honolulu, Delavan and Petersburg (E5, day 2) are computer-vision test cities only, not Project Sidewalk
  deployment cities (Jon, 2026-12-09).
- `example_geojson/como_core_2026-12.geojson` is another GIS_ISG (FLIR Ladybug) square from the E5 scouting, near
  Lake Como, WI. No run reported here used it; Delavan was chosen.

**Replication.** The scripts record how each committed JSON was made. Their inputs (above) are not in the repo, so
they do not rerun offline; each script's docstring gives its usage, and `docs/commands.md` ("Overnight Crosswalk
study") lists them by experiment. What can be checked from the repo alone: the kappas from `e1_score.json`'s
agreement counts, the E2 selection rule against `e2_juneau.json`'s grid, `e3_predictions_r3.csv`'s cut counts, and
the freeze file's sha256.

## Hand-off note, 2026-12-08

Implementer: Claude Opus 5.5 (`claude-opus-5-5`). Brief: `OVERNIGHT_2026-12-08.md` beside this file. Nothing was
sent to any PS server; no PR, issue comment or review was made. All five experiments ran; CurbRamp on the vault
cities (job 43933933) was still queued or running at hand-off (see E5).

## For Jon in the morning

All numbers are Juneau unless named; "weighted precision" is your 79-label random sample weighted to the 3,579
labels as sent (0.722 as sent).

- **E1, our own segmenter as a gate, works on Juneau.** Mask2Former Vistas, keep a label iff a crosswalk pixel
  is within 0.02: precision **0.958** [0.893, 1.0] keeping **0.967** of real crosswalks (2,411 of 3,579 labels),
  against the Mapillary gate's 0.987 / 0.870. It drops all 52 voted roofs, 40 brick, 11 shadows, 6 stairs and 5
  stripes; the gates agree at kappa 0.78. One city, and the 0.02 radius came from Juneau.
- **E2, static suppression, catches vehicles, and on Juneau nothing else.** Frozen on Juneau (r 0.010, S 0.10, Q 0.30): 34
  of 53 voted roofs, 0 marks lost, 0 Agree lost when segmenter-corroborated labels are spared. Unchanged on Rio
  Linda it removes the Labpano roof (70% of labels static; 1.9 labels per 100 panos survive the breaker). It
  half-catches Evansdale's hood glare (193 of 364) and the breaker does not trip there; it trips many Richmond
  iSTAR sequences where only 5–7% of labels are static. No single Q meets both plan targets. On Petersburg's
  TimmonsPavement rig 13 of 100 static labels are polygon-corroborated, so the spare-corroborated variant matters.
- **E3, recall.** s4 as sent finds 63 of 110 marks (the planner's 66 halved y). All proposal sources together
  reach 91 (0.83) at four times the empty-pano false alarms; the round-3 validator keeps 78 (0.71), about what s4
  at 0.10 alone gives (77). The validator judges s4's weak peaks well and segmenter points poorly.
- **E4, cached Gemini legs.** Neon N1 covers 103 of 110 marks, but box containment is lenient (placebo 31–36% vs
  s4's 15%); net of placebo its gain is still real. A recall teacher for near crosswalks, not production.
- **E5, vault (counts only, no crops).** Honolulu's hmhtb rig: 161 s4 labels per 100 panos (Juneau Trimble 68),
  15% static at one low frame spot (2 of 100 polygon-corroborated), 42% of the rest corroborated. Delavan's
  Ladybug: 29 per 100, 4% static, 56% of the rest corroborated. Petersburg (non-vault, TimmonsPavement): 43 per
  100 against 198 on the same rig in Richmond. The frozen breaker trips 12–35% of sequences in every new city
  (3 of 33 on Juneau): as frozen it is a flag, not a send rule.
- **Nothing was sent; no PR, comment or review.** Branch `crosswalk-overnight-2026-12-08` (pushed);
  `docs/overnight_crosswalk_20261208/RESULTS.md` is a copy of this file.

### Judgment calls I made (each recorded in its section)

- E5 vault cities: Honolulu (hmhtb) and Delavan WI (GIS_ISG, FLIR Ladybug). Petersburg VA (TimmonsPavement) was
  picked first, then demoted before its job started, when E2 showed TimmonsPavement and vukmercd23 panos are
  already in the 12-07 Richmond run; it still runs third, as a non-vault city.
- Vault areas: densest 2 km square of the uploader's tracker samples.
- E2 parameter grid, selection rule and Q rule, all frozen before scoring; the chosen setting followed the rule.
- E1: x wrapped at the seam (the Mapillary probe's distance did not wrap); segmenter loaded from the cached
  snapshot directory (revision 4772b6bf) because the offline HF cache had no `refs/main`.
- E4: added a placebo (marks rotated in yaw) after seeing Gemini's raw recall, because box containment is a
  looser match than s4's point radius. Reported as a control, not as a replacement score.
- E3: my first E1 points file left out the 20 confirmed-empty recall panos; I ran them as a top-up job
  (43934880, same code and checkpoint) before computing any E3 number with E1. Validator crops used the 11-17
  run's `stage/` store link so the crop path is identical.
- E5: the Mapillary-gate share is a seeded sample (100 static + 100 non-static per city) through the Graph API,
  with its own cache; reported as corroboration shares, not precision.

### Decisions that stay yours

1. **Static suppression in the send path** (E2 rule, r 0.010, S 0.10, 20 m thinning), and whether it applies
   only to uncorroborated labels (recommended: the variant lost 0 Agree labels on Juneau).
2. **The breaker's Q.** Frozen on Juneau it is 0.30, which does not trip Evansdale's hood rig (0.23) and trips
   many Richmond iSTAR sequences, and 12–35% of sequences in Honolulu, Delavan and Petersburg. Any adopted Q is
   your call; a Juneau-only freeze cannot satisfy both plan targets.
3. **Excluding whole rigs** (Rio Linda's Labpano truck: after suppression 1.9 labels per 100 panos remain;
   Evansdale Hopen111) versus suppress-and-send.
4. **Our Vistas gate (E1) in the send path.** (Trimmed to the decision, 2026-12-09.)
5. **Mapillary detections** as a gate or training signal: unchanged from the plan. (Trimmed to the decision, 2026-12-09.)
6. **What is committed:** aggregate JSONs (rates and shares) plus two per-item files, the 190-card freeze
   (`e1_freeze_rating_pages_2026-12-08.json`: card ids, E1 distances and keep flags) and `e3_predictions_r3.csv`
   (186 candidate label uids with the validator's scores). No polygons and no Graph API caches; the rest stays in
   the scratchpad and on klone. (Trimmed to the decision, 2026-12-09; it was worded as a question and said "no
   per-label lists".)
7. **Neon as a recall teacher** for near crosswalks (E4): plan step 6 input; any new paid call is yours.
8. **Rating anything new**: E3's 79 validator-verified additions (or a seeded sample of the 186 proposals),
   and whether Honolulu or Delavan becomes a blind prospective test. Your time, your call.
9. Every send stays per-operation and yours. Nothing was sent.

## E1. Our own Vistas-segmenter gate on Juneau

### Rule, frozen 2026-12-08 ~05:35Z before any E1 output existed

- Segmenter: `facebook/mask2former-swin-large-mapillary-vistas-semantic` (the RampNet Phase 0 probe's
  checkpoint, from the klone HF cache), six 90°×90° views at yaws 0..300, pitch −30°, 1024×1024, source capped at
  4096 px wide (the probe's 1024 parity rig). Crosswalk = Vistas classes 8 + 23. Every view pixel of those
  classes is projected into a 2048×1024 pano-frame mask (OR over views).
- **Keep an s4 label (≥ 0.23, rig mask, 5.625° range gate, i.e. the 3,579 labels as sent) iff a crosswalk mask
  pixel lies within 0.02** in the Mapillary gate's metric: Euclidean in (x/W, y/H). One change from the
  Mapillary probe, decided now: x is wrapped at the seam (the probe's shapely distance did not wrap). Both
  are reported where it matters.
- Scored exactly as the Mapillary gate: Jon's votes on the 3,579, precision weighted to 3,579 through the
  79-label stratified random sample (strata from `random_sample_2026-11-17.json`: 2,717 OSM-keep, 862
  OSM-drop), stratified bootstrap 95% CI (2,000 reps, seed 20261208), and "real crosswalks kept" = weighted
  share of Agree labels kept. Side by side with the Mapillary gate (`juneau_probe.json`, ≤ 0.02), plus
  agreement between the two gates on all 344 Agree/Disagree-voted labels.
- Pixels: the klone scratch copy of the PS store (`juneau_store_xwalk/juneau-ak`, 8000×4000), the same pixels
  s4 and the validator read. Job 43933852 (`e1_vistas_juneau.sbatch`), also covering the 80 recall panos for E3.

### Result

Job 43933852 failed at load (offline cache without `refs/main`); resubmitted unchanged except `--checkpoint
<snapshot dir>` as **43933948**, COMPLETED 06:06Z: 1,400 panos (1,320 label panos + the 80 recall panos), 0
missing, about 1.35 s per pano on one klone GPU. Every one of the 3,579 labels has an E1 distance.

Weighted to 3,579 (stratified sample n = 79, bootstrap 95% CI); "real kept" = weighted share of Agree kept;
votes = all 344 voted labels (208 Agree, 136 Disagree).

| Rule | Weighted precision | Real crosswalks kept | Labels kept / 3,579 | Agree kept | Disagree kept |
|---|---|---|---|---|---|
| As sent | 0.722 [0.644, 0.785] | 1.00 | 3,579 | 208 | 136 |
| Mapillary gate ≤ 0.02 | 0.987 [0.960, 1.0] | 0.870 [0.775, 0.956] | not computed | 163 | 1 |
| **E1 ≤ 0.02 (frozen)** | **0.958 [0.893, 1.0]** | **0.967 [0.912, 1.0]** | **2,411** | **192** | **2** |
| E1 ≤ 0.01 | 0.978 [0.929, 1.0] | 0.946 [0.878, 1.0] | 2,309 | 188 | 1 |
| E1 ≤ 0.05 | 0.928 [0.851, 0.989] | 0.967 [0.912, 1.0] | 2,542 | 195 | 6 |
| E1 AND Mapillary | 1.0 [1.0, 1.0] | 0.870 [0.775, 0.956] | not computed | 160 | 0 |
| E1 OR Mapillary | 0.947 [0.880, 1.0] | 0.967 [0.912, 1.0] | not computed | 195 | 3 |
| Validator r3 not Disagree (reference) | 0.944 [0.886, 0.989] | 0.924 [0.846, 0.989] | 2,508 | 200 | 6 |
| E1 AND validator not Disagree | 0.977 [0.926, 1.0] | 0.903 [0.813, 0.978] | 2,297 | 187 | 1 |

(The 0.01 and 0.05 rows and the combinations are exploratory; only E1 ≤ 0.02 was frozen.)

**Agreement between the two gates** on the 344 voted labels: both keep 160, E1 only 34, Mapillary only 4,
neither 146; observed agreement 0.89, Cohen's kappa 0.78. Of the 34 E1-only, 32 are Agree and 2 Disagree.

**By Jon's FP class** (n / E1 keeps / Mapillary keeps): capture-car roof 52/0/0, brick or paver sidewalk 40/0/0,
fence/tree shadows 11/0/1, stairs 6/0/0, parking-lot stripes 5/0/0, turn lane 4/0/0, other road markings
4/0/0, driveway crossing 3/0/0, curb ramp 3/1/0, placement off the crosswalk 1/1/0, and 7 labels in 6 small
classes 7/0/0: (no comment) 2, other car roof, reflection in a window, median, fence, plain sidewalk (corrected
2026-12-09; it said "the 8 singleton classes"). E2 counts 53 car roofs: these 52 plus the "other car roof". E1's two kept Disagrees are `juneau-ak:8454` (curb ramp, at 0.0005) and `juneau-ak:6000` (placement off
the crosswalk, at 0.011: the segmenter is right that a crosswalk is there, the label sits off it).

**By rig** (n / E1 keeps / Mapillary keeps): Trimble MX7 Agree 182/166/138, Disagree 97/2/1; GoPro Max Agree
26/26/25, Disagree 39/0/0. E1's recall gain over the Mapillary gate is all on the Trimble rig (+28 Agree).

Reading: on Juneau our own segmenter gives nearly the Mapillary gate's precision (0.958 vs 0.987, CIs overlap)
while keeping about 10 points more real crosswalks (0.967 vs 0.870). It removes every roof, brick, shadow,
stair and stripe label Jon voted. This is one city and one segmenter rig; Juneau is where the 0.02 radius came
from (via the Mapillary probe), so the threshold is not independently validated. The wrap-vs-unwrap change was
not measured separately (labels near the seam are few).

Where the numbers live: `xwalk_overnight/out/e1_score.json` (all rows above, per-class, per-rig, and the
agreement counts; corrected 2026-12-09: the committed copy has no per-label list of the 38 gate disagreements); per-pano masks and components on klone in
`xwalk_overnight_20261208/e1_juneau/` (tgz sha256 748e362b…, local copy `xwalk_overnight/data/e1_full/`);
scorer `scripts/overnight_20261208/e1_score.py`, segmenter `vistas_pano_gate.py`.

Next step: E1 on a second voted city before any adoption (Rio Linda/Richmond are Jon's pending prospective
test, so they must be scored only after he rates); adoption is Jon's. (Trimmed to the decision, 2026-12-09.)

## E2. Vehicle-frame static suppression + quarantine breaker

### Rule, frozen 2026-12-08 ~05:35Z before any E2 number was computed

- **Vehicle frame.** Mapillary equirects are in the camera's own frame (the labeler never rotates them; the
  centre column is the compass bearing), and the camera is bolted to the vehicle, so image (x, y) is the
  vehicle-relative frame. No re-projection is needed.
- **Thinning.** Per sequence, panos sorted by `captured_at`; a pano is kept when it is ≥ 20 m (haversine) from
  the last kept one. The thinned set T(s) is the "frames" of sequence s.
- **Evidence.** All stored s4 detections (≥ the run's 0.05 floor) on the frames in T(s).
- **Hotspot share of a sendable label ℓ** at (x, y) in sequence s: h(ℓ) = number of frames in T(s), other than
  ℓ's own pano, with a stored detection within radius r of (x, y) (x wrapped; Euclidean in (x/W, y/H)), and
  share(ℓ) = h / (|T(s)| − [ℓ's pano ∈ T(s)]). **ℓ is static iff h ≥ 3 and share ≥ S.**
- **Quarantine breaker.** For each sequence with |T(s)| ≥ 10, the breaker statistic is the largest hotspot
  share among its sendable labels (the same statistic). A sequence trips when that exceeds Q; a tripped
  sequence's labels are all held for a human glance (counted separately from static suppression).
- **Parameter grid, Juneau only:** r ∈ {0.010, 0.015, 0.020}, S ∈ {0.10, 0.15, 0.20, 0.30}. **Selection rule:**
  maximise car-roof labels caught (Jon's `fp_class` = car roof, 53 labels), subject to (a) Agree labels
  suppressed ≤ 2% of 208 (≤ 4) and (b) RampNet marks lost ≤ 1 of s4's hits; ties → larger S, then smaller r.
  Q = the smallest value in {0.15, 0.20, …, 0.60} that no Juneau Trimble MX7 sequence exceeds.
- Applied unchanged to Rio Linda, Richmond, Evansdale. Reported: share suppressed per rig, sequences
  quarantined, recall cost on Juneau's Agree votes and the 110 marks. **Variant:** suppress only labels not
  corroborated by a segmenter (Mapillary polygon ≤ 0.02 or E1 ≤ 0.02); on Juneau measured exactly on the
  voted labels, on the other cities estimated from a seeded random sample of suppressed labels (Graph API).

### Result

**Selection on Juneau (the frozen rule picked r = 0.010, S = 0.10; Q = 0.30).** The reproduction check holds:
s4 at 0.23 hits **63 of 110** sure marks within 25 m with RampNet's exact matcher, and the 3,579 sendable labels
rebuilt from the two `results.jsonl` files match the 3,579 voted-file labels one to one.

| r | S | static labels | Agree suppressed (of 208) | car roofs caught (of 53) | Disagree caught (of 136) | marks lost (of 63) |
|---|---|---|---|---|---|---|
| 0.010 | **0.10** | **144** | **2** | **34** | **37** | **0** |
| 0.010 | 0.15 | 106 | 1 | 33 | 35 | 0 |
| 0.010 | 0.20 | 64 | 0 | 24 | 26 | 0 |
| 0.010 | 0.30 | 37 | 0 | 13 | 13 | 0 |
| 0.015 | 0.10 | 210 | 6 ✗ | 38 | 41 | 0 |
| 0.015 | 0.15 | 133 | 2 | 33 | 35 | 0 |
| 0.015 | 0.20 | 89 | 0 | 33 | 35 | 0 |
| 0.015 | 0.30 | 75 | 0 | 33 | 35 | 0 |
| 0.020 | 0.10 | 533 | 29 ✗ | 40 | 51 | 1 |
| 0.020 | 0.15 | 312 | 14 ✗ | 39 | 41 | 0 |
| 0.020 | 0.20 | 242 | 12 ✗ | 35 | 37 | 0 |
| 0.020 | 0.30 | 135 | 2 | 33 | 35 | 0 |

Breaker: the largest Juneau Trimble MX7 sequence share is 0.300, so Q = 0.30 (a sequence trips only above it).
Juneau sequence maxima: Trimble 0.30, 0.21, 0.17, …; GoPro Max `tdbowthorpe_AKDOT` 0.76, 0.66; `kinneyeng` 0.43,
0.16, 0.12. **No static label is a brick, shadow, stairs or stripe label** (0 of 40, 11, 6, 5): the rule
catches only the vehicle, as intended; one turn-lane label is also caught.

**Juneau, the frozen rule against Jon's votes**

| Rule | Weighted precision [95%] | Real kept [95%] | Agree kept / 208 | Disagree kept / 136 |
|---|---|---|---|---|
| As sent | 0.722 [0.644, 0.785] | 1.00 | 208 | 136 |
| Static suppressed | 0.725 [0.647, 0.795] | 0.957 [0.89, 1.00] | 206 | 99 |
| Static or tripped sequence held | 0.720 [0.640, 0.792] | 0.936 [0.857, 1.00] | 182 | 99 |
| **Static, unless a Mapillary polygon ≤ 0.02 corroborates** (variant) | **0.734 [0.656, 0.800]** | **1.00** | **208** | **99** |
| Static or tripped, unless Mapillary-corroborated | 0.734 [0.656, 0.800] | 1.00 | 208 | 99 |
| Static, unless E1 (our segmenter) ≤ 0.02 corroborates (added after E1 finished) | 0.734 [0.656, 0.800] | 1.00 | 208 | 99 |
| Static or tripped, unless E1-corroborated | 0.734 [0.656, 0.800] | 1.00 | 208 | 99 |

Labels kept city-wide: E1 variant 3,465 (static only) / 3,453 (static or tripped). There is no such count for the
Mapillary variant: its distances exist only for the 344 voted labels. (Corrected 2026-12-24: an earlier version gave
3,437 / 3,371, which counted every unvoted held label as uncorroborated, and from that said the E1 variant releases
more. Precision and the voted counts are unaffected.) Disagree kept stays 99 in every variant: the rule only targets the vehicle, and the 37
static Disagree labels it removes are not corroborated by either segmenter. (`out/e2/e2_report.json`; the pre-E1 run is `e2_report_noe1.json`.)

Reading: on Juneau the vehicle class is small city-wide (roofs are concentrated in the non-random voted set),
so the city-wide precision barely moves (0.722 → 0.734); what the rule buys is removing 34 of 53 car roofs at a
cost of 0 marks and, with the corroboration variant, 0 Agree labels. Both Agree labels the plain rule suppresses
are Mapillary-corroborated, so the variant rescues them. The breaker trips three GoPro Max sequences (169 labels
held, 24 of them Agree votes): it is a "look at this sequence" flag, and on Juneau it would cost real crosswalks
if held labels were never released.

**Applied unchanged to the other cities** (`static_breaker.py --r 0.010 --S 0.10 --Q 0.30`):

| City · rig (model · uploader) | Panos | Sendable (/100) | Static (share) | Sequences tripped / eligible | Held (static or tripped) | Remaining /100 |
|---|---|---|---|---|---|---|
| Juneau · Trimble MX7 · rking | 4,845 | 3,287 (67.8) | 62 (0.02) | 0 / 26 | 62 | 66.6 |
| Juneau · GoPro Max · kinneyeng | 253 | 151 (59.7) | 18 (0.12) | 1 / 5 | 31 | 47.4 |
| Juneau · GoPro Max · tdbowthorpe_AKDOT | 235 | 141 (60.0) | 64 (0.45) | 2 / 2 | 141 | 0.0 |
| Rio Linda · Labpano Pilot One · marker_geo1 | 16,462 | 12,595 (76.5) | 8,853 (0.70) | 66 / 74 | 12,283 | 1.9 |
| Richmond · iSTAR Pulsar · HKocen | 2,746 | 15,487 (564) | 866 (0.06) | 50 / 81 | 7,481 | 291.6 |
| Richmond · iSTAR Pulsar · RichmondVA | 1,116 | 4,811 (431) | 313 (0.07) | 15 / 35 | 2,339 | 221.5 |
| Richmond · iSTAR Pulsar · echostorm | 806 | 3,904 (484) | 204 (0.05) | 14 / 18 | 1,116 | 345.9 |
| Richmond · GoPro Max · jacobwhall | 1,851 | 4,378 (237) | 7 (0.00) | 0 / 4 | 7 | 236.1 |
| Richmond · GoPro Max · yo_scottie_oh | 779 | 2,233 (287) | 169 (0.08) | 0 / 7 | 169 | 265.0 |
| Richmond · "none" · vukmercd23 | 891 | 1,805 (203) | 193 (0.11) | 3 / 13 | 631 | 131.8 |
| Richmond · "none" · TimmonsPavement | 872 | 1,730 (198) | 251 (0.15) | 2 / 3 | 1,729 | 0.1 |
| Richmond · GoPro Max · mhpob | 589 | 524 (89) | 0 | 0 / 2 | 0 | 89.0 |
| Evansdale · GoPro MAX2 · FeetAndInches | 17,821 | 870 (4.9) | 0 | 0 / 23 | 0 | 4.9 |
| Evansdale · GoPro Max · Hopen111 | 1,838 | 364 (19.8) | 193 (0.53) | **0 / 3** | 193 | 9.3 |

Reading, measured vs assumed:
- **Rio Linda's Labpano truck roof is caught** (70% static by itself; 66 of 74 sequences trip, maxima 0.88 to
  0.94). Left over: 312 labels, 1.9 per 100 panos. The older pixel-repeat rule (15 m, K 3) flagged 10,629; this
  rule's 8,853 + breaker leaves fewer. Whether the 312 are real is unknown (no ratings read; the Rio Linda page is
  Jon's pending test and I did not open it).
- **Evansdale's Hopen111 hood glare is only half caught** (193 of 364 static) and **does not trip the breaker**
  (sequence maxima 0.23, 0.14 < 0.30). The plan's target ("Evansdale trips, no Juneau Trimble sequence does") is
  **not met by any single Q**: Juneau's Trimble maximum (0.30) is above Hopen111's (0.23). Freezing on Juneau
  alone, as the brief required, puts Q above the hood rig. The hood glare moves a little in the frame (sun
  angle), so a fixed-radius hotspot sees it in fewer frames than a roof.
- **Evansdale MAX2 (straight-ahead two-line crossings): 0 static, 0 tripped.** The plan's worry that MAX2
  crosswalks "look static" does not show at r = 0.010 after 20 m thinning.
- **Richmond is not mainly a vehicle problem.** Its iSTAR sequences trip the breaker in large numbers (maxima
  0.57 to 1.0) while only 5 to 7% of their labels are static. My guess (not checked: no crops looked at) is
  that at 3 to 6 labels per pano, cobblestone and texture fire at a given image position often enough to look
  like a hotspot; a vehicle part on the iSTAR rig is the other explanation. TimmonsPavement trips 2 of 3
  sequences. The breaker would hold 13,000+ Richmond labels for review; whether that is right needs ratings.
- **Corroboration variant on the other cities** (seeded random 100 static and 100 non-static labels per city,
  Mapillary crosswalk polygon ≤ 0.02, `e2_corroboration_sample.py`, own cache; Wilson 95%):

  | City | Static labels corroborated | Non-static labels corroborated | Reading |
  |---|---|---|---|
  | Rio Linda | 1 / 100 [0.00, 0.05] | 16 / 100 [0.10, 0.24] | static ≈ truck roof; the variant rescues ~1% (~90 labels) |
  | Evansdale | 0 / 100 [0.00, 0.04] (all Hopen111) | 49 / 100 (MAX2 49/81, Hopen111 0/19) | static = hood glare; Hopen111's non-static labels are also uncorroborated |
  | Richmond | 28 / 100 [0.20, 0.38] | 38 / 100 [0.29, 0.48] | static labels look like the rest of Richmond: the variant would rescue about 560 of 2,003 static labels |

  So static-in-vehicle-frame is clean where the vehicle is the problem (Rio Linda, Evansdale Hopen111) and is
  not a vehicle signal in Richmond. With the variant, nothing a polygon corroborates is suppressed anywhere.
  "Corroborated" is not "correct": on Juneau the polygon gate is 0.99 precise, elsewhere unmeasured.

Files: `wt-xwalk-overnight/scripts/overnight_20261208/{static_breaker,e2_juneau,e2_report,juneau_scoring}.py`;
outputs `xwalk_overnight/out/e2/` (`e2_juneau.json` grid + choice, `e2_<city>.json` per-label shares,
`e2_report.json`).

## E3. Propose-then-verify recall, Juneau

### Rule, frozen 2026-12-08 ~05:55Z before any E3 number was computed

- Population: RampNet `recall285` Juneau panos (80), sure marks within 25 m (y ≥ 0.532): 110 marks. Matcher =
  RampNet `recall_check.py` exactly (wrap distance with y unscaled, greedy nearest-first one to one, radius
  0.05). Baseline s4 ≥ 0.23 = 63 / 110 (reproduced above in E2).
- Proposal sets, each scored for recall on the 110:
  P1 s4 stored peaks ≥ 0.10 (the benchmark preds file, floor 0.05);
  P2 s4 ≥ 0.23 ∪ Mapillary crosswalk polygon components (one point per polygon feature: its centroid, or the
  nearest polygon point to the centroid if the centroid falls outside) more than 0.05 from every s4 ≥ 0.23 peak;
  P3 s4 ≥ 0.23 ∪ E1 components (area ≥ 50 mask pixels at 2048×1024) more than 0.05 from every s4 ≥ 0.23 peak;
  P4 P1 ∪ the extra points of P2 and P3.
- Proposal counts per pano on the 27 confirmed-empty panos (every proposal there is a false alarm) and on the
  marked panos (proposals matching no mark, sure or unsure, as a post hoc proxy only).
- Verify: if the round-3 validator runs, every proposal not already an s4 ≥ 0.23 peak is cut, cropped and
  scored as in the 11-17 validator run (labels.csv → `ai_labels_eval_strpano.py crops` → `score`, revision
  b8498b82eb, verdict Agree iff p_correct ≥ 0.5). Verified set = s4 ≥ 0.23 ∪ added proposals with an Agree
  verdict. Report its recall and the confirmed-empty false alarms. **Post hoc, one city, one seed.**
- The "63 vs 66" discrepancy: the planner's `recall_probe.py` halved y differences (`(y1-y2)*0.5`), the exact
  matcher does not; I report the exact matcher only and recompute the planner's union numbers with it.

### Result

Inputs: 80 recall285 panos, 110 sure marks within 25 m, 27 confirmed-empty panos. E1 components from job
43933948 for 60 of the 80 panos; the other 20 (all confirmed-empty, no marks, no s4 peaks, left out of the
first points file by my mistake) were run unchanged as top-up job **43934880** (`e1_vistas_recall20.sbatch`,
COMPLETED). Validator job **43935020** (`e3_validator.sbatch`, A40, COMPLETED 06:24Z): 186 candidates cropped
and scored by the 11-17 path (`ai_labels_eval_strpano.py`, same `stage/` pano store, revision b8498b82eb), 186
of 186 scored.

| Set | Marks hit / 110 | Recall | Points | On 27 empty panos (per pano) |
|---|---|---|---|---|
| P0 s4 ≥ 0.23 (as sent) | 63 | 0.573 | 155 | 4 (0.15) |
| P1 s4 ≥ 0.10 | 77 | 0.700 | 247 | 11 (0.41) |
| P2 P0 ∪ Mapillary polygon points | 71 | 0.645 | 179 | 4 (0.15) |
| P3 P0 ∪ E1 component points | 84 | 0.764 | 262 | 10 (0.37) |
| P4 P1 ∪ P2 and P3 extras (all proposals) | 91 | 0.827 | 341 | 17 (0.63) |
| **V = P0 ∪ P4 extras the validator calls Agree** | **78** | **0.709** | 234 | 7 (0.26) |
| V, s4 0.10–0.23 extras only | 74 | 0.673 | 201 | 4 (0.15) |
| V, segmenter extras only | 68 | 0.618 | 188 | 7 (0.26) |

Validator verdicts on the 186 candidates (p_correct is bimodal: 92 below 0.1, 68 at 0.9 or above; moving the
0.5 cut to 0.7 changes nothing, to 0.9 drops 11 points and no hit):

| Candidate kind | Near a mark (≤ 0.05) | Elsewhere on marked panos | On confirmed-empty panos |
|---|---|---|---|
| s4 peak 0.10–0.23 (92) | 21 of 27 Agree | 25 of 58 | 0 of 7 |
| Segmenter point (94; E1 or Mapillary) | 14 of 31 | 16 of 57 | 3 of 6 |

Reading:
- **Proposing from all three sources reaches 0.83 recall** (91 of 110, +28 marks over s4 as sent), at four times
  the false alarms on empty panos.
- **Verifying with the round-3 validator keeps only 15 of those 28 gains** (78 of 110, 0.71). That is about what
  lowering s4 to 0.10 alone gives (77, with 11 empty-pano false alarms against V's 7). The validator is good at
  judging s4's own weak peaks (21 of 27 near a mark kept, 0 of 7 on empty panos) and poor at judging
  segmenter points (14 of 31 near a mark kept, 3 of 6 on empty panos kept). Plausible reason, not tested: the
  segmenter point is a polygon centre, often not where a crosswalk crop is framed the way the validator was
  trained.
- **Our segmenter beats the provider's polygons as a proposer** (P3 84 vs P2 71), at the cost of 6 empty-pano
  false alarms where the Mapillary polygons add none.
- Precision of the added labels is **not measured**: none of the new candidates has a vote. Proxy only: of
  V's 79 added points, 35 lie near a mark, 41 elsewhere on marked panos, 3 on confirmed-empty panos.
- **63 vs 66, and 74 vs 71.** The exact matcher gives s4 63 of 110 (`recall_check.py`, reproduced); the planner's
  66 came from halving y differences. The final plan's "union 74 of 110" counted marks that a Mapillary polygon
  covers; P2 emits one point per polygon (what a label pipeline would send) and so gains 8 marks, not 11.

Post hoc, one city, one seed, marks from one rater. Where the numbers live: `xwalk_overnight/out/e3/`
(`e3_recall.json` with all rows, `e3_candidates.csv` with each candidate's kind, `e3_validator_labels.csv`,
`e3_predictions_r3.csv`); klone `xwalk_overnight_20261208/` (same files, job logs, `e1_juneau_recall20/`);
crops in `/gscratch/scrubbed/jfroehli/xwalk_overnight_20261208/e3_validator/`. Script `e3_recall.py`.

Next step: before any recall lever ships, put the 79 V additions (or a seeded sample of P4's 186) in front of a
rater; that is Jon's time and his call. A cheaper engineering step first: crop segmenter proposals the way s4
peaks are cropped (snap to the nearest s4 heatmap peak, or to the polygon's near edge) and re-score.

## E4. Gemini legs vs the 110 marks (cached RampNet PR 308 output, no new calls)

### Rule, frozen 2026-12-08 ~05:55Z before scoring

- Raw per-view boxes from `analysis_out/crosswalk_gemini_legs_274/raw/<leg>/crosswalk_juneau_274.jsonl` on
  RampNet branch `274-crosswalk-gemini-legs` (F1, F2, N1, N2), rows with `pano_ok` and no error.
- A mark is hit by a leg iff, in at least one of the six views where the mark projects inside the view, it lies
  inside a box (box_2d = [ymin, xmin, ymax, xmax] / 1000) grown by 0.02 of the view on each side. Recall on the
  110 at self-reported score ≥ 0 (all boxes), ≥ 50, ≥ 70; union with s4 ≥ 0.23.
- False alarms: boxes per pano on the 27 confirmed-empty panos.

### Result

All four legs cover all 80 `recall285` panos (RampNet branch `274-crosswalk-gemini-legs` at 66190f53).

| Leg | Model, prompt | Marks hit / 110 | Union with s4 ≥ 0.23 | Placebo: marks rotated +90° / +180° in yaw | Boxes per confirmed-empty pano (27) |
|---|---|---|---|---|---|
| s4 ≥ 0.23 (reference, point matcher r 0.05) | | 63 (0.57) | | 16 / 18 | 0.15 (4 peaks) |
| s4 ≥ 0.10 (reference) | | 77 (0.70) | | 24 / 22 | |
| F1 | 3.8 Flash, crosswalk-v1 | 88 (0.80) | 94 (0.85) | 34 / 34 | 0.11 |
| F2 | 3.8 Flash, crosswalk-expert | 89 (0.81) | 94 (0.85) | 32 / 35 | 0.11 |
| **N1** | **4 Neon, crosswalk-v1** | **103 (0.94)** | 104 (0.95) | 38 / 38 | 0.30 (0.22 at score ≥ 50) |
| N2 | 4 Neon, crosswalk-expert | 101 (0.92) | 102 (0.93) | 38 / 40 | 0.26 |

Self-reported scores do not separate anything: recall is identical at score ≥ 0, 50 and 70 for every leg.

Reading:
- **The placebo matters.** Box containment is more lenient than s4's 0.05 point radius: rotating every mark by
  90° still "hits" 31 to 36% for Gemini versus 15% for s4 (at intersections a rotated mark often lands on
  another real crosswalk leg, so the placebo is an upper bound on pure leniency). Net of placebo, Neon
  N1 gains 65 marks over its placebo against s4's 47, so the recall advantage is real, but the raw 0.94 vs 0.57
  overstates it. A like-for-like comparison needs Gemini box → point (or s4 → band) matching, which this rule
  does not do.
- **Neon sees near crosswalks that s4 is blind to**: N1 alone covers 103 of 110 where every E3 proposal
  source together (s4 ≥ 0.10, Mapillary polygons, our segmenter, before verification) reached 91 (0.83), under
  the stricter point matcher. Flash adds about 31 marks over s4 (union 94).
- False alarms on confirmed-empty panos are low for every leg (0.11 to 0.30 boxes per pano, against s4's 0.15
  peaks ≥ 0.23).
- Use: per the plan, VLMs are pre-raters and recall teachers, never production. This says Neon is a strong
  teacher for **near-crosswalk positives** (the autopsy's blind class) on Juneau. 80 panos, one city, prompt
  bodies unreviewed before the run (RampNet doc), Juneau panos that carry marks were drawn near crossings.

Files: `wt-xwalk-overnight/scripts/overnight_20261208/{e4_gemini_marks,e4_placebo}.py`; outputs
`xwalk_overnight/out/e4_gemini.json`, `e4_placebo.json`.

## E5. New Mapillary cities (unseen-rig vault)

### Choice (judgment call, recorded before any result)

Scouted with the streetscape-tracker street walks (`streetwalks.json.gz`, generated 2026-12-07T15:07Z): Mapillary
walks with median covered age ≤ 2 y, 360 coverage ≥ 35%, 30 to 5,000 km of drive network. For each candidate,
the top 3 creators among 360 samples and 3 Graph API lookups each (make, model, width). 58 US cities scouted.

Rigs already seen in crosswalk work: Trimble MX7 (`rking`, Juneau and many towns), GoPro Max (many uploaders),
NCTech iSTAR Pulsar (Richmond), Labpano Pilot One (`marker_geo1`/`marker_geo`, Rio Linda, Kuna, Eureka, Meridian,
Tracy, Fair Oaks...), GoPro MAX2 (`FeetAndInches`, `Hopen111`, Evansdale/Waterloo/Cedar Falls/Ames). Unseen rigs
found: **`hmhtb`** (Honolulu and six Oahu towns, make/model reported as "none", 3,840 to 5,760 px, 2025),
**`TimmonsPavement`** (Petersburg and Hopewell VA, make/model "none", 12,288 px, 2025; a pavement-survey
vehicle), and **`GIS_ISG`** (FLIR Ladybug, 12,288 px, small Wisconsin lake towns, 2025-12).

First choice: Honolulu HI (hmhtb) and Petersburg VA (TimmonsPavement). **Correction before Petersburg's job
started:** E2 found 872 TimmonsPavement and 891 vukmercd23 panos inside the 12-07 Richmond crosswalk run, so
Petersburg's rigs are already "seen" (counts only, but possibly on the Richmond rating page). **Vault = Honolulu
(hmhtb) + Delavan WI (GIS_ISG, FLIR Ladybug, all 4,437 thinned panos captured 2025-12).** Petersburg still runs
third, labelled non-vault (a city-transfer check for a rig seen in Richmond). Not Gainesville, not a Labpano
city. Honolulu's core also holds 164 panos from 2017 (another rig); reported per rig.

Area = the densest 2 km × 2 km square of the city's top-creator 360 street-walk samples (`densest_core.py`,
0.25 km cells):

| City | Square (W, S, E, N) | Top-creator share of street samples | ≈ street-km | Panos after 5 m thinning (`--scan-only`) |
|---|---|---|---|---|
| Honolulu | -157.83738, 21.28742, -157.81809, 21.30551 | 0.94 | 65 | 11,497 (of 14,687) |
| Delavan WI | -88.64775, 42.62458, -88.62333, 42.64267 | 0.67 (all thinned panos 2025-12) | 33 | 4,437 (of 4,656) |
| Petersburg (non-vault) | -77.41430, 37.21172, -77.39174, 37.22981 | 0.92 | 53 | 12,077 (of 19,441) |

klone: crosswalk_s4 job **43933932** (`sal_xwalk_vault_e5_ckpt.sbatch`: `honolulu_core_crosswalk`,
`delavan_core_crosswalk`, `petersburg_core_crosswalk` in `repo-rio-linda` at main 406a2c9, checkpoint sha256
ebad379b…); CurbRamp job **43933933** (`sal_curbramp_vault_e5_ckpt.sbatch`, `--dependency=afterany`). The first
pair (43933705/06, two cities) was cancelled while still pending. Started 2026-12-08 05:30Z. sbatch, geojsons and logs in `/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_overnight_20261208/`.

### Result

Vault rules kept: no crops looked at, nothing tuned. The E2 rule ran with its Juneau-frozen parameters; the
Mapillary-gate share is a seeded sample of 100 static and 100 non-static labels (all static when fewer), read
from the Graph API at about 3 requests/s, token never printed.

| City · rig (model · uploader) | Panos (years) | Labels as sent (/100 panos) | Panos with ≥ 1 label | Conf quartiles | Static (share) | Sequences tripped / eligible | Remaining after static + breaker (/100) |
|---|---|---|---|---|---|---|---|
| Honolulu · "none" · hmhtb | 11,333 (2025) | 18,284 (161.3) | 0.58 | 0.31 / 0.42 / 0.58 | 2,773 (0.15) | 16 / 46 | 12,610 (111.3) |
| Honolulu · Ricoh Theta S · pinpiointmapping | 164 (2017) | 196 (119.5) | 0.37 | 0.31 / 0.45 / 0.63 | 0 | 0 / 3 | 196 (119.5) |
| Delavan WI · Ladybug · GIS_ISG | 4,437 (2025) | 1,303 (29.4) | 0.12 | 0.32 / 0.43 / 0.54 | 47 (0.04) | 4 / 33 | 977 (22.0) |
| Petersburg VA (non-vault) · "none" · TimmonsPavement | 12,035 (2025) | 5,147 (42.8) | 0.15 | 0.35 / 0.49 / 0.64 | 502 (0.10) | 45 / 177 | 2,174 (18.1) |
| Petersburg VA (non-vault) · "none" · vukmercd23 | 42 (2025) | 2 (4.8) | 0.02 | | 0 | 0 / 1 | 2 (4.8) |
| *Reference, from E2: Juneau · Trimble MX7* | *4,845* | *3,287 (67.8)* | | | *62 (0.02)* | *0 / 26* | *(66.6)* |
| *Reference, from E2: Richmond · "none" · TimmonsPavement* | *872* | *1,730 (198)* | | | *251 (0.15)* | *2 / 3* | *(0.1)* |

Mapillary crosswalk polygon within 0.02 (Wilson 95%):

| City | Static labels corroborated | Non-static labels corroborated |
|---|---|---|
| Honolulu | 2 / 100 [0.01, 0.07] | 42 / 100 [0.33, 0.52] |
| Delavan | 0 / 47 [0.00, 0.08] | 56 / 100 [0.46, 0.65] |
| Petersburg (non-vault) | 13 / 100 [0.08, 0.21] | 63 / 100 [0.53, 0.72] |
| *Rio Linda (E2, Labpano)* | *1 / 100* | *16 / 100* |

Where the static labels sit (aggregate positions only): Honolulu's at y 0.727–0.756 (quartiles), clustered at x
0.1–0.2, just above the 49° rig mask (y 0.772), median confidence 0.33 against 0.45 for the rest; Delavan's all at
y 0.756, median confidence 0.27. That is the E2 vehicle signature (a fixed spot in the frame, low confidence,
uncorroborated, as in Rio Linda: 1 of 100).

Reading, for these two unseen rigs:
- **Honolulu's hmhtb rig is the new hard case.** 161 labels per 100 panos is more than twice Juneau's Trimble
  rate (68) and 58% of panos carry one. Only 15% of labels are static, and the polygon check says the other 85%
  are a mix: 42% corroborated, against about 64% of Juneau's labels as sent (derived from E1's table: 0.870 ×
  0.722 / 0.987, weighted). Honolulu has dense marked crossings, so a high rate is not by itself wrong; the static
  part is a vehicle artefact the frozen rule catches. The breaker trips 16 of 46 sequences, holding 4,318
  labels: the same over-trip seen on Richmond's iSTAR, so Q 0.30 is too low for dense-crosswalk cities.
- **Delavan's Ladybug rig looks clean**: 29 labels per 100 panos, 4% static (all at one frame spot, none
  corroborated), 56% of the rest corroborated. The breaker trips 4 of 33 sequences (322 labels held).
- **Petersburg (TimmonsPavement, seen in Richmond, so not vault)**: 43 labels per 100 panos against 198 on the
  same rig's 872 Richmond panos, so the rig alone does not set the rate. 10% static, at y 0.62–0.63 (not the
  steep band the other rigs show), and 13 of 100 static labels are polygon-corroborated: on this rig the rule
  catches some real crosswalks along with the vehicle, and the corroboration variant matters. 63% of non-static
  labels corroborated, the highest of the three. The breaker trips 45 of 177 sequences (2,870 labels held).
- **Across the three, Q 0.30 trips 12 to 35% of eligible sequences** (Delavan 4/33, Petersburg 45/177,
  Honolulu 16/46), against 3 of 33 on Juneau, and the tripped sequences hold most of their labels as non-static.
  Whether those holds are right needs ratings; the breaker as frozen is a heavy-handed flag outside Juneau,
  as on Richmond. The static rule itself transfers (low confidence, a fixed frame spot, rarely corroborated),
  except on Evansdale's moving glare and partly on TimmonsPavement.
- Measured: counts, rates, static/breaker counts, polygon shares. Not measured: precision (no ratings, by
  design). The polygon share is roughly a lower bound on real crosswalks, not a precision (on Juneau the
  gate keeps 0.87 of the real ones and wrongly keeps about 1 in 80 of what it keeps).
- Position check: Honolulu's did not run (Overpass returned non-JSON on every endpoint); detection is
  unaffected, and nothing here is sendable without it.

Where the numbers live: `xwalk_overnight/out/e5/` (`e5_<city>.json` per-rig aggregates, `e2_<city>.json` label
lists for the sample, `e5_corroboration_<city>.json`; the Graph API cache `e5_mly_cache.json` stays local);
run dirs on klone `repo-rio-linda/runs/{honolulu,delavan,petersburg}_core_crosswalk/`, gz copies in
`xwalk_overnight_20261208/pull/`. Script `e5_aggregate.py`.

**CurbRamp (the "if time" part): not done at hand-off.** Job 43933933 (`sal_curbramp_vault_e5_ckpt.sbatch`,
ckpt-g2, one L40S, requeue) was still PENDING at 09:00Z and again at 11:18Z, waiting for an L40S; it starts on its own and runs
Honolulu, Delavan, Petersburg (about 3.5 h of GPU time, judging by the Crosswalk run). Run dirs will be
`repo-rio-linda/runs/{honolulu,delavan,petersburg}_core/`, log `xwalk_overnight_20261208/ramp_vault_43933933.log`.
To aggregate once it finishes (counts only): `python scripts/overnight_20261208/e5_aggregate.py --xwalk
<city>_core_crosswalk.results.jsonl.gz --ramp <city>_core/results.jsonl --out e5_<city>.json`.

Next step: Jon's call whether either city becomes a rated test (vault means rate blind, prospective).

## Day 2 (2026-12-08)

Brief from the coordinator, the same day. The overnight hard limits still hold: no sends, no PRs or comments, no
makelab or recycle, nothing deleted, no tokens printed, and Jon's ratings and rating pages untouched. The E1 gate
is now a candidate for the Crosswalk send path.

### Task 1. Prospective freeze of E1 on the two pending rating pages

The E1 rule ran on every card of `xwalk_rate/rio_linda_strat/sample.json` (100 cards) and
`xwalk_rate/richmond/sample.json` (90 cards), unchanged from the overnight Juneau freeze: Vistas classes 8 + 23,
six views pitched −30°, keep iff a crosswalk pixel lies within 0.02 with x wrapped, and segmenter snapshot
4772b6bf. **Nothing was scored**: no ratings exist, and none were read. Only each page's `sample.json` (card ids
and coordinates) was read; no crop was opened, and the pages, `probe.json` (still sha da69dd10…) and the samples
are unchanged.

- Pixels: the labeler's own Mapillary fetch (`sources.mapillary`: Graph metadata, the signed original, resized
  to 4096×2048 as `main.py` does), saved as JPEG q95 in `/gscratch/scrubbed/jfroehli/xwalk_day2/store_mly/`.
  The 185 panos were fetched on the klone login node first (`--fetch-only`, 2 threads, at most one Graph call
  per second per thread; 185 of 185 fetched). The segmenter then ran as job **43943774** (ckpt-all, COMPLETED
  in 6.5 min, 185 panos, 0 missing).
- Script: `vistas_pano_gate.py` with a new `--fetch-mapillary` option. The segmentation code is unchanged; as
  run, its sha256 is 0394f94c… (LF).
- **Frozen file:** `xwalk_plan/mly_probe/e1_freeze_2026-12-08.json`, committed as
  `docs/overnight_crosswalk_20261208/e1_freeze_rating_pages_2026-12-08.json`,
  **sha256 0cd9d7f98657ee54b58d9b6b128279b084970b0bfd29b459f81590cc7a78922d**. It holds each card's E1 distance
  and keep flag, plus each page's `sample.json` sha256 (Rio Linda strat d95cad20…, Richmond 6b4c15bc…).

| Page | Cards | E1 keep | E1 drop | No pixels |
|---|---|---|---|---|
| Rio Linda strat | 100 | 32 | 68 | 0 |
| Richmond | 90 | 47 | 43 | 0 |

To score it after Jon rates: join on `card_id`, compute precision and the share of real crosswalks kept per page
(the strat page needs its stratum weights), and do not change the file.

Not a score, and computed only after the file was committed: the cards' own E1 verdicts compared with the
Mapillary probe's flags (`probe.json` `xw_dist` ≤ 0.02, unwrapped), and with each card's stratum from
`sample.json`.

| Page | Both keep | E1 only | Mapillary only | Neither | Kappa | E1 keeps static cards (non-reserve) |
|---|---|---|---|---|---|---|
| Rio Linda strat | 19 | 13 | 2 | 66 | 0.62 | 0 of 10 |
| Richmond | 34 | 13 | 0 | 43 | 0.71 | 15 of 29 |

### Task 2. City-wide counts of the candidate gate (no crops, no ratings)

Every sendable s4 label (≥ 0.23, rig mask, 5.625° range gate) in five cities: 72,474 labels on 24,578 panos.
These were run as klone array **43943775_[0-7]** (ckpt-all, 8 GPUs; 8 shards, each 61–77 min; 24,578 of 24,578
panos done, 0 without pixels).
- Fetch: one thread per shard, at most one Graph call per second each.
- Output on klone: `xwalk_overnight_20261208/day2/e1_city/` (tgz sha256 a259efdf…). Masks are in
  `/gscratch/scrubbed/jfroehli/xwalk_day2/masks_city/`.
- I started the array with an 8 h limit and lowered it to 2 h with `scontrol` once I saw the rating job's 2 h
  limit start during the maintenance reservation; then it started. The vault CurbRamp job, with its 9 h limit,
  did not.

Stages, per city and rig; numbers in brackets are labels per 100 panos of that rig in the run.
- **S0**: as sent.
- **S1**: static (E2, r 0.010, S 0.10, frozen on Juneau) suppressed unless E1-corroborated.
- **S2**: the E1 gate, keep iff ≤ 0.02. S2 equals the E1 gate alone, because S1 only removes labels E1 drops;
  S1 matters only as the fallback for panos without pixels.
- **"In tripped seq."**: S2 labels in a sequence the breaker (Q 0.30) flags. It is a flag only; nothing is held.

| City · rig | Panos | S0 as sent | Static | S1 | S2 E1 gate | S2 in tripped seq. |
|---|---|---|---|---|---|---|
| **Rio Linda** · Labpano Pilot One · marker_geo1 | 16,462 | 12,595 (76.5) | 8,853 | 3,773 (22.9) | **1,018 (6.2)** | 938 |
| **Richmond, all** | 9,723 | 34,947 (359.4) | 2,003 | 33,647 (346.1) | **19,213 (197.6)** | 7,017 |
| · iSTAR Pulsar · HKocen | 2,746 | 15,487 (564.0) | 866 | 14,848 (540.7) | 7,732 (281.6) | 3,650 |
| · GoPro Max · jacobwhall | 1,851 | 4,378 (236.5) | 7 | 4,377 (236.5) | 2,543 (137.4) | 0 |
| · iSTAR Pulsar · RichmondVA | 1,116 | 4,811 (431.1) | 313 | 4,623 (414.2) | 2,636 (236.2) | 1,212 |
| · "none" · vukmercd23 | 891 | 1,805 (202.6) | 193 | 1,771 (198.8) | 1,405 (157.7) | 288 |
| · "none" · TimmonsPavement | 872 | 1,730 (198.4) | 251 | 1,550 (177.8) | 1,349 (154.7) | 1,349 |
| · iSTAR Pulsar · echostorm | 806 | 3,904 (484.4) | 204 | 3,739 (463.9) | 1,936 (240.2) | 518 |
| · GoPro Max · yo_scottie_oh | 779 | 2,233 (286.6) | 169 | 2,140 (274.7) | 1,342 (172.3) | 0 |
| · GoPro Max · mhpob | 589 | 524 (89.0) | 0 | 524 (89.0) | 227 (38.5) | 0 |
| · "none" · pmfox97, insta360 x4 · HKocen | 73 | 75 | 0 | 75 | 43 | 0 |
| **Honolulu, all** (vault) | 11,497 | 18,480 (160.7) | 2,773 | 15,751 (137.0) | **9,473 (82.4)** | 1,121 |
| · "none" · hmhtb | 11,333 | 18,284 (161.3) | 2,773 | 15,555 (137.3) | 9,374 (82.7) | 1,121 |
| · Ricoh Theta S · pinpiointmapping (2017) | 164 | 196 (119.5) | 0 | 196 (119.5) | 99 (60.4) | 0 |
| **Delavan** (vault) · Ladybug · GIS_ISG | 4,437 | 1,303 (29.4) | 47 | 1,256 (28.3) | **955 (21.5)** | 225 |
| **Petersburg** (non-vault), all | 12,077 | 5,149 (42.6) | 502 | 4,736 (39.2) | **3,759 (31.1)** | 2,034 |
| · "none" · TimmonsPavement | 12,035 | 5,147 (42.8) | 502 | 4,734 (39.3) | 3,759 (31.2) | 2,034 |
| · "none" · vukmercd23 | 42 | 2 (4.8) | 0 | 2 (4.8) | 0 | 0 |
| *Juneau (overnight E1, for reference)* | 5,333 | 3,579 (67.1) | 144 | | *2,411 (45.2)* | |

Sequences tripped / eligible: Rio Linda 66/74, Richmond 84/164, Honolulu 16/49, Delavan 4/33, Petersburg
45/178.

**E1 vs the Mapillary gate** on the seeded corroboration samples only (100 static + 100 non-static per city, the
same labels and caches as overnight, so no new Graph calls; both at ≤ 0.02, x wrapped):

| City | Static: both / E1 only / Mapillary only / neither (kappa) | Non-static: both / E1 only / Mapillary only / neither (kappa) |
|---|---|---|
| Rio Linda | 1 / 0 / 0 / 99 (1.0) | 13 / 8 / 3 / 76 (0.64) |
| Richmond | 27 / 10 / 1 / 62 (0.75) | 36 / 12 / 2 / 50 (0.72) |
| Honolulu | 2 / 0 / 0 / 98 (1.0) | 42 / 15 / 0 / 43 (0.71) |
| Delavan | 0 / 0 / 0 / 47 (n/a) | 54 / 21 / 2 / 23 (0.51) |
| Petersburg | 8 / 9 / 5 / 78 (0.45) | 63 / 18 / 0 / 19 (0.57) |

Reading (counts, not precision):
- **The gate removes most of what looked wrong overnight, and what it keeps differs a lot by rig.** Rio Linda's
  Labpano truck goes from 76.5 to 6.2 labels per 100 panos. Honolulu drops by half (160.7 → 82.4), Delavan and
  Petersburg by a quarter. Richmond keeps 55% of labels and stays at 198 per 100 panos, the highest, with the
  iSTAR rigs at 236–282.
- **E1 keeps more than the Mapillary gate everywhere** (E1-only far outnumbers Mapillary-only), consistent with
  Juneau (E1 kept 0.967 of real crosswalks, Mapillary 0.870). On the Labpano and hmhtb rigs it keeps almost no static
  labels (1 and 2 of 100, all also Mapillary-corroborated), but on Richmond and on Petersburg's TimmonsPavement
  it keeps 37 and 17 of 100. Richmond's static set is not only vehicle (overnight: 28 of 100
  Mapillary-corroborated). So the static rule was over-removing there, and E1 rescues 703 of Richmond's 2,003
  static labels.
- **S1 adds nothing once E1 runs** (all five cities had pixels for every pano). Its only use in a send path is
  as a fallback.
- **The breaker as frozen flags most of what survives in Rio Linda (938 of 1,018), and all 1,349 survivors of
  Richmond's TimmonsPavement**: report-only, as proposed.
- Which of these labels are real needs ratings: the two pending pages (frozen above) are the first test.

Files: `xwalk_overnight/day2/day2_city_table.json` (all rows and the agreement counts), committed as
`docs/overnight_crosswalk_20261208/day2_city_table.json`. Script `day2_city_table.py`; it checks label order
against the points file it sent.

### Task 3. CurbRamp vault job 43933933

Not run: still PENDING at 14:35Z, "ReqNodeNotAvail, Reserved for maintenance" (`December8_Maintenance`,
2026-12-08 09:00Z to 12-09 09:00Z). Its 9 h 5 min time limit is the likely reason the scheduler does not start
it, since the 2 h jobs above did start. Left as instructed, with no aggregate. Two options are Jon's or the
coordinator's: wait for the reservation to end, or lower its time limit to 2 h with `scontrol` and resubmit it
when it times out. `main.py` resumes from `already_processed.txt`.

### Task 4. Draft PR description (not opened)

`xwalk_plan/PR_DRAFT_crosswalk_send_gate.md` in the scratchpad. It proposes a precomputed `crosswalk_gate.json`
beside a run's results, written by a GPU build step, and applied by `send_to_ps.transform_record` to Crosswalk
only. It is refused when missing or stale, in the `position_check.json` pattern, and is recorded in the
submission record. The draft lists the files and tests (lean, no torch), and the open decisions: adopt or wait
for the prospective score; the radius; what to do with no pixels; the breaker as report-only; live cities;
other sources; and where it runs.

### Task 3, follow-up: CurbRamp on the vault cities (counts only)

Per the coordinator, job 43933933's limit was lowered to 2 h with `scontrol`, and it started at once on g3134
(ckpt-g2, L40S).
- It finished **Honolulu** (11,497 panos, 0 failed) and **Delavan** (4,437 panos, 0 failed). It then timed out
  at 16:37Z after about 13 minutes of **Petersburg** (1,908 of 12,077 panos done).
- A resubmit loop on klone-login01 (`day2/ramp_resubmit_driver.sh`, log `day2/ramp_driver.log`) resubmitted it
  as **43945989** (`--time=02:00:00`; `main.py` resumes from `already_processed.txt`). The maintenance
  reservation now holds it ("ReqNodeNotAvail, Reserved for maintenance"); the L40S nodes are draining.
- I lowered its limit to 1 h 30 and moved it to ckpt-all with any GPU (`scontrol`). It was still held at 16:55Z.
- It will start when the reservation ends (2026-12-09 09:00Z) or is released. The loop keeps resubmitting (at
  most 8 times) until the log says DONE, unless the login node is rebooted during maintenance. Petersburg is
  the non-vault city, so the two vault cities are complete.

CurbRamp labels as sent (≥ 0.30, outside the 49° rig mask), from `e5_aggregate.py --ramp`:

| City · rig | Panos | CurbRamp labels (/100 panos) | Rig-masked (not sent) | Crosswalk as sent (/100), for reference |
|---|---|---|---|---|
| Honolulu · "none" · hmhtb | 11,333 | 8,073 (71.2) | 420 | 18,284 (161.3) |
| Honolulu · Ricoh Theta S · pinpiointmapping (2017) | 164 | 24 (14.6) | 2 | 196 (119.5) |
| **Honolulu, all** | 11,497 | **8,097 (70.4)** | 422 | 18,480 (160.7) |
| **Delavan** · Ladybug · GIS_ISG | 4,437 | **3,812 (85.9)** | 0 | 1,303 (29.4) |
| Petersburg · "none" · TimmonsPavement | 12,035 | 9,061 (75.3) | 0 | 5,147 (42.8) |
| Petersburg · "none" · vukmercd23 | 42 | 35 (83.3) | 0 | 2 (4.8) |
| **Petersburg, all** (non-vault) | 12,077 | **9,096 (75.3)** | 0 | 5,149 (42.6) |

**Petersburg addendum, 2026-12-09.** The resubmit loop's later jobs ended in requeues and timeouts. The last one,
**43967720**, finished the city at 13:57Z on 2026-12-09 (log `day2/ramp_driver.log`): 12,077 panos, matching the
Crosswalk run.

The hmhtb rig has 420 CurbRamp detections inside the rig mask, so part of the vehicle is visible below 49° of
dip; Delavan's Ladybug and Petersburg's TimmonsPavement have none. On hmhtb, Crosswalk outnumbers CurbRamp two to one, and on Delavan it is the
other way round, which fits the Crosswalk static signal seen on hmhtb (E5). Counts only; no crops were looked at.

Files: `xwalk_overnight/out/e5/e5_{honolulu,delavan,petersburg}_with_ramp.json`, committed under
`docs/overnight_crosswalk_20261208/`; run dirs on klone are `repo-rio-linda/runs/{honolulu,delavan,petersburg}_core/`.
