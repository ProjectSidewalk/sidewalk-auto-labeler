# Measuring a Mapillary panorama's tilt from the image (#225)

**Issue:** [#225](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/225), part of
[#223](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/223) (rigs that fell or tilted
while the SfM pose says level). **Date:** 2026-12-11. **Branch:** `225-image-tilt`.
**Reproduce:** `scripts/image_tilt_study.py` (commands in section 6). **Tests:**
`tests/test_image_tilt_study.py` (the fitting math on synthetic segments; no OpenCV, torch or imagery).

**Blindness.** Jon rated the 100-card tilt sheet from PR 224 blind. Both estimators were run on those 100
panoramas only after this study's method was fixed, and the estimates were written to a sealed file outside the
repo before his export was joined. They were committed on 2026-12-13, after the scoring (section 6.1). Sections 1 to 7 use only the synthetic set and 37 Laurens panoramas, none of
which is on the sheet. Section 8, added after his export, scores the estimates against his verdicts.

## 0. Summary

- **GeoCalib, run on four 90-degree views and searched over 9 candidate frames, is the estimator to use.** On
  980 synthetic tilts of 0 to 90 degrees it agrees with "SfM plus the known rotation" to a median of 0.65
  degrees and a p90 of 1.3, with no bin worse than another, calls every tilt of 15 degrees or more tilted past
  10 degrees (475 of 477 past 15), and calls 3% of level panos tilted past 3 degrees. On the 35 raw Laurens panos it agrees with SfM to a median of 0.7
  degrees. It found both #223 fallen rigs (about 81 degrees, where the pose says 0).
- **Line lean is not good enough on these streets.** Where it finds verticals it is as close as GeoCalib, but
  it gives no estimate on about 15% of panos, mistakes the road's vanishing point for the zenith at 30 degrees
  and more, reads both fallen rigs as 9 degrees, and calls 17% of level panos tilted.
- **Cost:** GeoCalib about 14 s per pano on the local RTX 3070; line lean 0.4 s on one CPU core.
- **A paired-comparison sheet** (`pair-sheet`, section 6) shows each pano as captured and as levelled by an
  estimate, in shuffled order, so a rater can check estimates without knowing which is which.
- **Against Jon's blind verdicts on the 100-card sheet (section 8),** GeoCalib above about 8 degrees matches
  his `tilted` / `fine` split on 95 of 97 cards (all 5 tilted, 90 of 92 fine), and it agrees with him that the 26
  over-tilt poses he called fine are failed reconstructions (all 6.7 degrees or less). Line lean: balanced
  accuracy 0.83.

## 1. Question

Can the pixels say how far a Mapillary panorama is from level, well enough to (a) flag a fallen rig
whose SfM pose is a placeholder or over-tilted (#223), and (b) maybe stand in for the SfM pose? Two
candidates from #225: line lean (classical, CPU) and GeoCalib (learned, ECCV 2024).

## 2. Conventions

The pano frame is OpenSfM's camera frame, axes (right, down, forward); the equirect's centre column is
forward and row 0 is straight up, the convention `geo.opensfm_pose` and
`docs/mapillary-tilt-study.md` section 5.1 lock. An estimate is world-up as a unit vector in that frame;
level is (0, -1, 0).

- **tilt** is the angle between the estimate and the pano's up axis.
- **direction** is the pano-frame heading (degrees clockwise from the centre column) toward which
  world-up leans. In that direction the true horizon sits `tilt` below the image's mid-line.
- **Error** is the angle between the estimated and the reference up vectors, so it combines magnitude
  and direction. Direction error is scored only where the reference tilt is at least 5 degrees.
- SfM's up is `R @ (0, 0, 1)` for Mapillary's world-to-camera `computed_rotation` R.

## 3. Estimators

Both work on four 90-degree perspective views (headings 0/90/180/270, 512 px, bilinear), the PR 224
tilt-sheet layout, rendered straight from the equirect through one rotation. Both run in two passes:
pass 1 searches all tilts up to 90 degrees; pass 2 re-renders the views in the frame pass 1 leveled
and measures the residual within 25 degrees.

**(a) Line lean.** OpenCV LSD segments (20 px or longer) in each view. A segment and the camera centre
span a plane; a world-vertical segment's plane contains world-up. RANSAC hypotheses are intersections
of two planes; a segment supports hypothesis h when its plane passes within 1 degree of h **and** its
midpoint is at least 50 degrees from h. The score is the supporting length times a Gaussian prior
(sigma 30 degrees) around level, or around a brightness "sky" cue when that cue is more than 60 degrees
from level. The best hypothesis is refit by weighted least squares on its inliers. Confidence: the
number of supporting segments and a 1-sigma angular uncertainty from the residuals.

Why the pole gate and the prior. While tuning on Laurens, the plain fit (no gate, no prior) agreed with
SfM to a median of 36 to 51 degrees on near-level panos: road edges, lane lines and rooflines all run to
the road's vanishing point and outweigh the few true verticals of a rural road. Their segments sit within
about 30 degrees of that point, while a vertical seen from a camera 2-3 m up is rarely within 50 degrees
of the zenith. With the gate and the prior the near-level median dropped to about 0.9 degrees.

**(b) GeoCalib** (`cvg/GeoCalib`, pinhole weights v1.0). Each view goes through `GeoCalib.calibrate`
with the focal length fixed to the known 90-degree view (256 px). GeoCalib's `gravity.vec3d` is the
up direction in camera (right, down, forward) coordinates; that was checked on synthetic rolls and
pitches in a front and a side view. Each view's up is rotated into the pano frame and the four are
combined by inverse-variance weighting from GeoCalib's roll and pitch uncertainties, starting from the
medoid view and dropping views more than 3 sigma (floor 2 degrees) away. The combined sigma is inflated
by the reduced chi-square when views disagree.

Pass 1 for GeoCalib is a search over 9 frames (level; 45 degrees toward 0/90/180/270; 90 degrees toward
45/135/225/315), keeping the frame where GeoCalib's mean per-view uncertainty is lowest. It is needed:
GeoCalib, like most upright models, reads a scene turned 90 or even 180 degrees as nearly upright. On
Laurens panos, frames turned 90 degrees away from the truth gave residuals of 1 to 4 degrees, and the
upside-down frame 0.7 degrees. Its mean per-view uncertainty was lowest in (or next to) the true frame
in all four cases checked by hand (two fallen rigs, a level pano, a synthetic 90-degree tilt), and the first version without the search read both
Laurens fallen-rig panos as 9 to 13 degrees when they are about 81 (section 5.3).

Perspective Fields (the fallback in #225) was not needed: GeoCalib installed from pip and ran on the
local RTX 3070.

## 4. Data and ground truth

- **Laurens**, 37 equirects (2048 x 1024) from the NoSidewalk review sheet (#220), none on the tilt
  sheet. 35 carry a real SfM pose (tilt 1.3 to 5.5 degrees, median 2.8); two (625051887284481 and
  812899098230806, the #223 pair) carry the exactly level placeholder.
- **Synthetic.** Each of the 35 is leveled by its own SfM pose, keeping its heading, then rotated by a
  known tilt: magnitudes 2, 5, 10, 20, 45 and 90 degrees, each toward roll+ (90), pitch+ (0), a
  diagonal (225) and one random direction, plus the unrotated pano and three random-axis rotations
  (1 to 45 degrees, yaw included): 28 variants per pano, 980 in all. The 90-degree bin goes past the
  brief because the over-tilt stratum on the sheet reaches 87 degrees.
- **The reference carries SfM's error.** A leveled pano is only as level as its SfM pose, so the
  synthetic errors are agreement with "SfM pose plus a known rotation", not accuracy. The column
  `rel err` scores each variant against the estimator's own estimate on the unrotated pano, rotated by
  the known tilt; that cancels the SfM residual and any per-scene bias, and isolates how well the
  estimator follows a rotation.
- **Tuning leak.** The line-lean gate and prior, and GeoCalib's candidate rule, were chosen while
  looking at Laurens and the synthetic variants of the same scenes. The numbers below are therefore
  optimistic for line lean in particular. The 100-card sheet (nine cities) is the out-of-sample test.

## 5. Results

### 5.1 Synthetic

Errors are angles between up vectors, in degrees. "no estimate" counts toward the denominators of the call
rates, so a line-lean pano with no estimate counts as "not called tilted". Runtimes in the synthetic table were
measured with three GeoCalib processes sharing the GPU; alone, GeoCalib took a median 13.9 s per pano on the Laurens
run (two passes, 10 batches of four views) and line lean 0.43 s on one CPU core.

<!-- syn -->
#### Synthetic: angular error of the gravity direction (deg), by true tilt

| estimator | true tilt | n | no estimate | median err | p90 err | median rel err | p90 rel err | median dir err (tilt>=5) |
|---|---|---|---|---|---|---|---|---|
| geocalib | 0-1 | 37 | 0 | 0.68 | 1.22 | 0.00 | 0.00 | - |
| geocalib | 1-3 | 144 | 0 | 0.64 | 1.29 | 0.10 | 0.29 | - |
| geocalib | 3-7 | 153 | 0 | 0.64 | 1.30 | 0.14 | 0.34 | 4.4 |
| geocalib | 7-15 | 169 | 0 | 0.65 | 1.30 | 0.16 | 0.47 | 2.2 |
| geocalib | 15-30 | 173 | 0 | 0.66 | 1.21 | 0.18 | 0.51 | 1.1 |
| geocalib | 30-60 | 164 | 0 | 0.64 | 1.26 | 0.18 | 0.45 | 0.6 |
| geocalib | 60-91 | 140 | 0 | 0.66 | 1.25 | 0.22 | 0.58 | 0.4 |
| lines | 0-1 | 37 | 3 | 0.82 | 3.88 | 0.00 | 0.00 | - |
| lines | 1-3 | 144 | 22 | 0.81 | 4.57 | 0.27 | 2.06 | - |
| lines | 3-7 | 153 | 28 | 0.86 | 52.12 | 0.23 | 28.12 | 5.5 |
| lines | 7-15 | 169 | 30 | 0.81 | 49.36 | 0.23 | 28.20 | 2.6 |
| lines | 15-30 | 173 | 25 | 0.78 | 87.72 | 0.36 | 88.94 | 1.4 |
| lines | 30-60 | 164 | 1 | 89.41 | 90.74 | 89.43 | 90.72 | 149.6 |
| lines | 60-91 | 140 | 0 | 89.88 | 91.04 | 89.89 | 91.70 | 89.4 |

#### Synthetic: calls

| estimator | level (true <=2) called >3 | true >=15 called >=10 | true >=15 called >=15 | true <5 called >=10 | median s/pano | p90 s/pano |
|---|---|---|---|---|---|---|
| geocalib | 6/180 (3.3%) | 477/477 (100.0%) | 475/477 (99.6%) | 0/190 (0.0%) | 21.37 | 30.20 |
| lines | 31/180 (17.2%) | 360/477 (75.5%) | 356/477 (74.6%) | 17/190 (8.9%) | 0.46 | 0.53 |

#### Synthetic: 1-sigma calibration (fraction of errors within 1 / 2 stated sigma)

| estimator | within 1 sigma | within 2 sigma |
|---|---|---|
| geocalib | 0.87 | 1.00 |
| lines | 0.02 | 0.06 |
<!-- /syn -->

Reading the tables:

- **GeoCalib agrees with "SfM plus the known rotation" to a median of about 0.65 degrees and a p90 of about 1.3,
  flat across every bin from level to 90 degrees.** Against its own unrotated estimate (rel err) it follows the
  rotation to a median of about 0.2 degrees, so most of the 0.65 is SfM's own error, or a fixed per-scene bias,
  rather than error that grows with tilt. Its stated sigma is honest: 87% of errors fall within one sigma and
  all within two.
- **Line lean matches GeoCalib on the panos where it finds verticals (median 0.8 degrees up to 30 degrees of
  tilt), but it fails often and fails badly.** About 15% of variants under 30 degrees get no estimate, the p90
  error passes 49 degrees from 3 degrees of tilt upward, and from 30 degrees on the median error is about 90
  degrees: it locks onto the road's vanishing point instead of the zenith. Its stated sigma is useless (2% of
  errors within one sigma), because it comes from the residuals of whichever line family it picked.

### 5.2 Laurens, uncorrected, against their own SfM pose

SfM's own tilt on these 35 panos is 1.3 to 5.5 degrees, so this is a check of the near-level regime only. The
two placeholder panos have no SfM reference (their "agreement" column is just the estimated tilt).

<!-- lau -->
#### Laurens, uncorrected panos vs their own SfM pose

| estimator | pose | n | no estimate | median agreement (deg) | p90 | median |est - SfM| tilt | median est tilt | median SfM tilt | est >3 |
|---|---|---|---|---|---|---|---|---|---|
| geocalib | ok | 35 | 0 | 0.71 | 1.14 | 0.31 | 2.68 | 2.78 | 14/35 |
| geocalib | placeholder | 2 | 0 | 81.00 | 81.18 | 81.00 | 81.00 | 0.00 | 2/2 |
| lines | ok | 35 | 7 | 0.76 | 27.47 | 0.27 | 2.82 | 2.78 | 11/28 |
| lines | placeholder | 2 | 0 | 9.31 | 9.37 | 9.31 | 9.31 | 0.00 | 2/2 |
<!-- /lau -->

GeoCalib agrees with SfM to a median of 0.7 degrees (p90 1.1) on the raw panos, and its tilt magnitudes match
SfM's to a median of 0.3 degrees; the direction agrees to a median of 7.6 degrees where SfM's tilt is 3 degrees
or more (line lean: 11.9). Neither number is an accuracy: SfM carries its own error.

### 5.3 Failure modes (synthetic and Laurens only)

- **The two fallen rigs (625051887284481, 812899098230806, the #223 pair).** Both carry the placeholder level
  pose. GeoCalib reads both as tilted 81 degrees toward heading 354 (the rig fell backward: the front view is
  sky and branches, the back view looks straight down at the car roof). Re-rendered level by that estimate,
  812899098230806 shows an ordinary upright street, which is how the estimate was checked (the 2AFC sheet below
  makes this check repeatable). **Line lean reads both as about 9 degrees**: the roof-rack rails and the
  sideways house walls supply plenty of straight lines, none of them vertical in the world. Without the
  9-frame search, GeoCalib made the same mistake (9 and 13 degrees).
- **Line lean, no estimate (7 of 35 Laurens panos, 109 of 980 synthetic variants, concentrated in 16 panos).**
  Low-rise suburban streets with trees: too few vertical segments survive the pole gate. Example
  774335152308564.
- **Line lean, the road vanishing point.** Three near-level Laurens panos (2687540561603235, 709017185154495,
  861526672904119) were read as 88 to 94 degrees: the brightness cue passed its 60-degree gate (a low sun or
  bright pavement), and the road's vanishing point, offered by the sky prior, outscored the true verticals. On
  synthetic tilts of 30 degrees and more the same mechanism gives a median error of about 90 degrees: at 45
  degrees it picks the mirror image of the truth, and at 90 degrees 61% of variants read as under 10 degrees.
- **GeoCalib alone** had no failure on these sets. Its weakest synthetic numbers are a 3% false-alarm rate on
  level variants (more than 3 degrees called on a 0 to 2 degree pano) and a median direction error of 4 degrees
  at 3 to 7 degrees of tilt, where direction is poorly defined anyway.

## 6. Commands

```bash
# A separate venv: numpy, pillow, opencv-python-headless, torch (CUDA), and
#   pip install "git+https://github.com/cvg/GeoCalib.git"
# None of these is in requirements.txt. GeoCalib fetches its weights from its GitHub release on first
# use (~116 MB, into ~/.cache/torch/hub/geocalib/pinhole.tar).
P=<dir of review-sheet pano/<id>.js files>
python scripts/image_tilt_study.py laurens   --panos $P --results runs/laurens/results.jsonl --out <scratch>/laurens.csv
python scripts/image_tilt_study.py synthetic --panos $P --results runs/laurens/results.jsonl --out <scratch>/syn.csv \
    --estimators lines            # or geocalib; default both
python scripts/image_tilt_study.py report <scratch>/syn*.csv <scratch>/laurens.csv
# Per-pano estimates for a blind sheet (writes pano_id, estimator, tilt_deg, direction, confidence;
# prints only the row count; refuses a path inside the repo). confidence = 1-sigma uncertainty, degrees.
python scripts/image_tilt_study.py estimate --panos <sheet>/pano --out <outside the repo>/estimates.csv
# 2AFC sheet: per card, the pano as captured and as levelled by one estimator, A on top and B below in a
# seeded per-card order; "Which looks more upright?" A / B / same / can't tell. Built on PR 224's
# review_sheet + tilt_review_sheet in scripts/ (imported, not copied; --sheet-modules for another copy). The answer
# key, pair_mapping.csv, sits beside the page and is never referenced by it. Prints only counts.
python scripts/image_tilt_study.py pair-sheet --panos <sheet>/pano --estimates <estimates.csv> \
    --estimator geocalib --out <outside the repo>/pair_sheet
```

The pair sheet was built and checked on the 37 Laurens panos only (no page text names a version; the card
for 812899098230806 shows a sideways strip against an upright one). It was built for the 100 tilt-sheet
cards only after Jon's ratings were exported (section 8), from the sealed estimates.

### 6.1 Re-scoring the 100 cards

For checking another implementation (for example the panorama-tools port) against section 8:

| Input | Where |
|---|---|
| Both estimators' per-card estimates, unchanged since they were sealed | `docs/data/tilt_check_223/estimates_2026-12-12.csv` |
| Jon's verdicts; the card list with strata and SfM tilt | `verdicts_jonf_2026-12-12.json`, `selection.csv`, same directory |
| The 100 panoramas (2048 x 1024 JPEG, base64 inside `pano/<id>.js`; `load_equirect` reads them) | Not in git. On Jon's desktop: `D:\Git\sal-scratch-keep\tilt_check_223\pano` (48 MB) |
| SHA-256 of each panorama, for the JPEG bytes and for the `.js` file | `panos_sha256.csv`, same directory as the estimates |

```bash
T=docs/data/tilt_check_223
python scripts/image_tilt_study.py score-sheet --estimates $T/estimates_2026-12-12.csv \
    --verdicts $T/verdicts_jonf_2026-12-12.json --selection $T/selection.csv
```

**Compare the section 8 counts, not each tilt to a tight tolerance.** GeoCalib does not repeat exactly on the GPU.
On 2026-12-13 five cards were re-run three times with this script, the same venv and the same RTX 3070: the three
runs differ from each other by up to 0.11 degrees, and from the committed estimates by up to 0.23 degrees.

## 7. Limits

- **One city, one rig.** Every synthetic and Laurens number comes from 35 Laurens scenes, all from the same
  roof-rack GoPro, in autumn sun. The 100-card sheet spans nine cities (section 8).
- **Tuned where it was scored** (section 4): optimistic, most for line lean.
- **SfM is the reference.** It has its own error, and the synthetic truth inherits it. The rel-err columns
  remove it for the rotation-following question only.
- **Upside down.** Line lean represents up only within 90 degrees of the image's up (a line has no
  direction), so an upside-down pano reads as level. GeoCalib can represent it, but its frame search tries
  tilts only up to 90 degrees, and the synthetic set stops at 90.
- **Runtime.** GeoCalib's search costs about 14 s per pano on an RTX 3070: about 16 hours for Laurens's 4,495
  panos and far more for a whole city. Flagging only suspect panos (placeholder or over-tilt poses, a few
  hundred per city in #223's table) is cheap; levelling every pano is not, without a faster search (one
  level-frame pass first, the 9-frame search only when that pass is unsure).
- **Nothing is wired.** No estimate is written to any record, and fusion, detection and `send_to_ps.py` are
  unchanged.

## 8. Against Jon's verdicts on the 100-card sheet

Jon's export (2026-12-12, all 100 cards; committed as `docs/data/tilt_check_223/verdicts_jonf_2026-12-12.json`) uses a binary rubric: `fine`, `tilted` or `cant_tell`. The rubric
changed mid-rating; 8 cards carry `verdict_was` from the earlier three-level one (level / slight tilt / strong
tilt, which the export maps to fine / fine / tilted). The estimates are the sealed ones, made before the join and
unchanged since. Reproduce with `score-sheet` (section 6). Counts are unweighted: the sheet's draw is not a simple
random sample (`selection.csv` carries the weights), so none of this is a population rate.

Flags. Richmond control 1090594409446165 was shown as a reference before rating (Jon called it fine; both
estimators say 1.0 degree). The two Laurens over_tilt cards 1369321811610808 and 2095979134472354 share the
reference panorama's sequence. Both are among the five cards Jon called tilted.

<!-- score -->
Cards: 100; verdicts fine 92, tilted 5, cant_tell 3; 8 carry verdict_was from the earlier rubric.

| stratum | fine | tilted | cant_tell |
|---|---|---|---|
| control | 15 | 0 | 0 |
| control_tilted | 3 | 1 | 1 |
| over_tilt | 26 | 4 | 0 |
| placeholder | 48 | 0 | 2 |

##### geocalib

| verdict | n | no estimate | p10 | median | p90 | max |
|---|---|---|---|---|---|---|
| fine | 92 | 0 | 1.3 | 3.4 | 5.7 | 10.0 |
| tilted | 5 | 0 | 9.2 | 18.8 | 80.2 | 81.3 |
| cant_tell | 3 | 0 | 11.7 | 12.3 | 23.9 | 26.8 |

Best threshold (balanced accuracy, cant_tell left out): tilted when tilt > 7.73 deg, balanced accuracy 0.99.

| threshold | rater tilted, called tilted | rater tilted, called fine | rater fine, called tilted | rater fine, called fine |
|---|---|---|---|---|
| > 3.00 | 5 | 0 | 53 | 39 |
| > 7.73 | 5 | 0 | 2 | 90 |
| > 10.00 | 3 | 2 | 0 | 92 |
| > 15.00 | 3 | 2 | 0 | 92 |
| > 30.00 | 2 | 3 | 0 | 92 |

##### lines

| verdict | n | no estimate | p10 | median | p90 | max |
|---|---|---|---|---|---|---|
| fine | 92 | 8 | 1.4 | 3.6 | 81.1 | 92.0 |
| tilted | 5 | 1 | 9.0 | 9.6 | 16.4 | 19.1 |
| cant_tell | 3 | 0 | 9.4 | 11.5 | 18.8 | 20.6 |

Best threshold (balanced accuracy, cant_tell left out): tilted when tilt > 8.68 deg, balanced accuracy 0.83.

| threshold | rater tilted, called tilted | rater tilted, called fine | rater fine, called tilted | rater fine, called fine |
|---|---|---|---|---|
| > 3.00 | 4 | 1 | 49 | 43 |
| > 8.68 | 4 | 1 | 13 | 79 |
| > 10.00 | 1 | 4 | 12 | 80 |
| > 15.00 | 1 | 4 | 10 | 82 |
| > 30.00 | 0 | 5 | 10 | 82 |

##### Cards the rater called tilted

| pano | stratum | SfM tilt | geocalib | lines | flag |
|---|---|---|---|---|---|
| 1008527608177707 | control_tilted | 19.2 | 18.8 | 19.1 |  |
| 1194660640973436 | over_tilt | 77.1 | 8.9 | 8.9 |  |
| 1369321811610808 | over_tilt | 80.4 | 81.3 | 9.3 | shares the reference pano's sequence |
| 2095979134472354 | over_tilt | 77.8 | 78.5 | 9.9 | shares the reference pano's sequence |
| 225042895763737 | over_tilt | 157.1 | 9.8 | - |  |

##### over_tilt cards the rater called fine (26)

| estimator | median est tilt | p90 | max | called > 10 deg | called > 30 deg |
|---|---|---|---|---|---|
| geocalib | 3.8 | 5.1 | 6.7 | 0 | 0 |
| lines | 4.4 | 91.5 | 92.0 | 7 | 6 |

##### Flagged cards

| pano | stratum | verdict | geocalib | lines | flag |
|---|---|---|---|---|---|
| 1090594409446165 | control | fine | 1.0 | 1.0 | exposed before rating |
| 1369321811610808 | over_tilt | tilted | 81.3 | 9.3 | shares the reference pano's sequence |
| 2095979134472354 | over_tilt | tilted | 78.5 | 9.9 | shares the reference pano's sequence |

##### Disagreements at each estimator's best threshold

| estimator | pano | stratum | SfM tilt | verdict | est tilt |
|---|---|---|---|---|---|
| geocalib | 1213572269953123 | placeholder | 0.0 | fine | 10.0 |
| geocalib | 3660796887475655 | placeholder | 0.0 | fine | 9.2 |
| lines | 1127076807789094 | over_tilt | 121.1 | fine | 12.6 |
| lines | 1213572269953123 | placeholder | 0.0 | fine | 9.1 |
| lines | 1787724085507278 | control | 4.4 | fine | 85.0 |
| lines | 180235957228051 | over_tilt | 46.9 | fine | 72.1 |
| lines | 1844421542956532 | placeholder | 0.0 | fine | 91.8 |
| lines | 225042895763737 | over_tilt | 157.1 | tilted | - |
| lines | 315783980071064 | over_tilt | 54.7 | fine | 91.6 |
| lines | 3660796887475655 | placeholder | 0.0 | fine | 12.7 |
| lines | 386668255941263 | over_tilt | 153.2 | fine | 88.7 |
| lines | 482007043119085 | over_tilt | 69.4 | fine | 91.2 |
| lines | 813136405987581 | placeholder | 0.0 | fine | 89.4 |
| lines | 826686118232818 | over_tilt | 54.2 | fine | 91.6 |
| lines | 847308702804013 | over_tilt | 55.8 | fine | 92.0 |
| lines | 918269308738941 | control | 5.7 | fine | 91.8 |
<!-- /score -->

Reading it:

- **GeoCalib separates Jon's two verdicts almost cleanly.** The 92 `fine` cards have a median tilt of 3.4 degrees
  (p90 5.7, max 10.0), and the 5 `tilted` cards 8.9 to 81.3 degrees. At a threshold of 7.7 degrees it calls all
  5 tilted and 2 of 92 fine cards tilted (balanced accuracy 0.99). That threshold is fit on these 97 cards with
  only 5 positives, so treat it as "about 8 to 10 degrees" rather than 7.7: at 10 degrees two of Jon's tilted
  cards (8.9 and 9.8) fall below it, and no fine card is above it.
- **The two misses at 10 degrees are not GeoCalib errors in magnitude.** 1194660640973436 (SfM 77 degrees) and
  225042895763737 (SfM 157 degrees, upside down by its pose) look tilted by about 9 to 10 degrees in the views,
  and re-rendered level by GeoCalib's estimate both look level. Jon called them tilted; the border between
  `fine` and `tilted` in his binary rubric seems to sit near 8 degrees, below the old rubric's 15.
- **The two fine cards GeoCalib calls tilted** are placeholder poses, 1213572269953123 (10.0 degrees) and
  3660796887475655 (9.2). Whether they are mild real tilts Jon judged acceptable or estimator error is not
  settled here; the pair sheet below is the check.
- **The 26 over_tilt cards Jon called fine: GeoCalib agrees with Jon, not with SfM.** Their SfM tilt is 47 to
  170 degrees; GeoCalib puts all 26 at 6.7 degrees or less (median 3.8). So on those cards the over-tilt pose is
  a failed reconstruction, not a fallen rig, as Jon's verdict says.
- **Of the 4 over_tilt cards Jon called tilted,** GeoCalib reads the two Laurens ones at 78.5 and 81.3 degrees
  (fallen rigs, consistent with their SfM pose) and the other two at about 9 to 10 (above).
- **Line lean does much worse,** as on the synthetic set: balanced accuracy 0.83 at its best threshold (8.7
  degrees), 13 of 92 fine cards called tilted there, no estimate on 9 cards, and 6 of the 26 fine over_tilt cards
  read at 72 to 92 degrees (the road vanishing point again). It reads both Laurens fallen rigs as about 9
  degrees.
- **`cant_tell` (3 cards):** GeoCalib says 11.5 to 26.8 degrees, all above the threshold.

The 2AFC pair sheet for these 100 cards (section 6, `pair-sheet` on the sealed estimates, GeoCalib) is the next
check: it asks Jon to compare each pano with its GeoCalib-levelled version without knowing which is which.

