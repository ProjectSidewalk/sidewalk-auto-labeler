# Whole-face NoSidewalk: fixing q75's misses (issue 246)

**Status: FROZEN pre-registration, 2026-12-18 (drafted 2026-12-17). Frozen before `dev` ran; any
later change to sections 3–6 is a deviation and is listed in section 7.** Written by Claude Opus 5.5 (`claude-opus-5-5`) for Jon, revised after Gemini 4 Neon (xhigh) reviewed
the first draft (`docs/data/whole_face/neon_review_2026-12-17_prereg.json`: 5 fatal, 7 major; all
addressed below). Script: `scripts/whole_face.py`
(+ `whole_face_klone.sh`).

## 1. Why

Jon chose the whole-face target on 2026-12-17: NoSidewalk should flag a face only when it has no
sidewalk along its whole length. Partial faces and gap localization are out of scope
(`docs/pooling-test.md`, superseded). The reasoning is in Gemini 4 Neon's check of the three decisions,
`docs/data/band_oracle/neon_review_2026-12-17_decisions.json`.

#201's zero-shot arm is the baseline: Mask2Former-Vistas, walk_share in a 3–15 m × ±15 m ground band,
and q75 over at most 5 panos. On whole faces it is not finished. At Seattle's thresholds it misses
30 of 83 Mapillary and 31 of 81 GSV full-absent Laurens faces (#208). This study asks whether a
different band geometry, view feature or pooling rule recovers those misses without breaking
Seattle. It needs no new segmentation: every label map of #201 and #208 is archived, and
`whole_face.py grid` reads them into a ground-sample grid (d 1–20 m, a ±20 m, step 0.25 m).

## 2. Miss diagnosis (dev only, done before any candidate was scored)

`docs/data/whole_face/diagnosis/tags.md` tags every full-absent dev face the baseline misses. That is
Laurens 11 GSV and 14 Mapillary, and Seattle 15 GSV. The Mapillary count was taken at Seattle's
Mapillary tau. At the GSV tau, which #208 applies to both sources, only 7 of the 14 are misses.
Primary causes, out of 40:

| primary cause | faces |
|---|---|
| driveway aprons, pads, roads or lots | 20 |
| cross streets, door walks, thin lines | 8 |
| setback strips parallel to the street | 9 |
| real sidewalk on part of the face; other | 3 |

The tags were made by eye (a Claude subagent, 10 checked by Claude). They are not measured, and Jon
has not checked them. Jon checked 16 dev faces' truth, and dev selects on his corrections (section 6). The parallel-strip feature targets
the first two rows. The narrower along-street band targets the corner spill-over that 12 of Jon's 13
"cross street" notes describe.

## 3. Candidates and the selection rule (dev only)

**Eight configs, one stage**, all at lateral 3–15 m. They cross three choices:
- **Feature:** `share` (#201's walk_share: walkway / observed band) or `strip`.
- **Along-street band:** ±15 m or ±8 m.
- **Pooling:** q75 or median.

The baseline is `share` / ±15 / q75. The 90° view clips the band to a trapezoid (3,545 of 5,929
ground samples in frame at ±15 m), and only in-frame samples count.

**What was cut, and why** (Neon's review): a 2–15 m lateral band, because only 3 of 342 band-oracle
views had sidewalk outside 3–15 m; a ±10 m band; and a capped mean. Small dev sets cannot support
more choices.

**The `strip` feature** (`strip_scores`; the constants are fixed here, and the doctests are its unit
tests):
1. **Closed runs.** Along each along-street column, find each run of walkway samples across d. Keep
   only runs that are closed at both ends by a clean sample (in frame, unoccluded, not walkway) and
   are 0.75–3.0 m wide. A run cut by the frame, an occluder or the grid edge has an unknown width, so
   it does not count. This removes roads, lots, pads, driveway aprons and thin lines.
2. **Windows.** For each 1.5 m lateral window inside the band, take the fraction of observed columns
   that hold such walkway. A column is observed if half the window's samples in it are in frame and
   unoccluded.
3. **View value.** The view's value is the best window whose observed columns span at least 4 m and
   at least half of the window's in-frame columns. The second clause matters near the camera: at
   d = 3–4.25 m the 90° view is only about 9 m wide, so a fixed 8 m would let one parked car void
   the sidewalk window and hand the view to a far lawn window. Known limit: a car parked right beside
   a sidewalk leaves that run unclosed in its columns, so cars lower the score where they sit.
4. **Occlusion gate.** The view is unobserved unless it also passes #201's gate: at least 50% of the
   band's in-frame samples unoccluded. That is the same gate `share` uses.

A sidewalk runs along the street at one setback, so it scores near 1. Driveways, door walks and
cross-street sidewalks cross few columns.

**Truth.**
- **Laurens:** `truth_full`.
- **Seattle, full absent:** SDOT `truth2 = none` and built_frac < 0.1.
- **Seattle, full present:** built_frac ≥ 0.9.
- **Seattle, left out of every metric:** 0.1 ≤ built_frac < 0.9. Leaving these out removes the
  paradox in which flagging a partial face counts as a false alarm.

**Threshold (one per config).** It is read from present faces only. The baseline at #201's frozen
tau (0.0305) has a weighted full-face specificity on Seattle-dev GSV of 0.9958: one present face, at
0.014 (weight 15.3), falls below it. That fixes the target (`spec_target`). Each config's tau lets the
fewest lowest-scoring present faces fall that still hold the target, and sits midway between the last
of them and the next present score (`tau_at_spec`). Absent faces never move it, so a feature that
lowers their scores gains recall instead of dragging tau down with them. The same rule sets the
baseline's tau, 0.0443 rather than 0.0305, so both arms are thresholded alike; Laurens numbers at
0.0305 are reported for continuity with #208. As in #208, the Seattle GSV tau applies to Laurens' GSV and Mapillary
alike. Seattle's own Mapillary tau is about 15× off Laurens' scale and is not used.

**Guards on Seattle dev** (`guards`), each against the baseline:
- GSV full-face AUC ≥ −0.02;
- discordant-street full-face AUC ≥ −0.05, which is the side-resolution check. The old ≤ 0.55 swap
  bound was vacuous: a side-blind score gets 0.50;
- recall at tau ≥ −0.05;
- coverage ≥ −0.02, on Seattle GSV and both Laurens sources;
- Laurens-dev specificity ≥ −0.05 on both sources at the transferred tau, so the winner's tau does
  not fail bar 2 by construction.

**Rule** (`select`). Among configs that pass every guard, take the highest mean Laurens-dev full-face
AUC (GSV + Mapillary, unweighted). Any config within 0.02 of the best goes to the one with the fewest
changes from the baseline. The baseline is a candidate. `dev` writes `dev_grid.json` and
`selection.json`, which records both arms' taus and the truth-overrides file with its sha256;
`power` writes `power.json`. All three are committed before any held-out score.

**Seattle truth drops, counted.** Dev: 44 full absent, 43 full present; dropped are 1 `none` face with
built_frac in [0.1, 0.2) and 3 partial faces. Test: 255 absent, 232 present, 22 partial dropped, none
in [0.1, 0.2).

**A cheaper feature, considered and left out.** Dropping Pedestrian Area and Curb Cut from the
walkway classes (`sidewalk_share`) would need no new constants. But on the dev misses, the false
walkway is 80% Sidewalk on Laurens and 93% on Seattle (Pedestrian Area 18% and 5%, Curb Cut 3% and
2%), so it cannot remove most of them.

## 4. Held-out test (scored once: baseline vs the selected config)

**Stop rule.** If dev keeps the baseline, `heldout` records that and scores nothing.

**Locks.** It refuses to run unless these are committed and unmodified, and it records their
sha256: `selection.json`, `dev_grid.json`, `power.json`, this doc (no longer marked draft),
`scripts/whole_face.py`, `scripts/nosidewalk_zeroshot.py`, the hold-out's `face_sample.csv` and
`population.json`, and the truth-overrides file if dev used one. It applies the same overrides dev
did (read from `selection.json`, sha-checked), refuses an SDOT table other than the one the hold-out
was drawn from, and refuses if either recomputed tau differs from `selection.json`. The hold-out
grid and views are needed only once dev picks a challenger.

**Bars.** Laurens bars apply per source. The bootstraps are paired and street-clustered (2,000 reps,
seed 20261217).
1. **Laurens test, AUC gain.** The 95% CI of arm − baseline full-face AUC lies above 0.
2. **Laurens test, operating point.** Recall rises by at least 0.10, specificity falls by no more
   than 0.05, and coverage falls by no more than 0.02.
3. **Laurens test without the band-oracle streets.** The point AUC gain is above 0 (direction only).
4. **Fresh Seattle hold-out, GSV, non-regression.** Each arm − baseline difference must be:
   - weighted full-face AUC ≥ −0.02;
   - precision ≥ −0.05;
   - recall ≥ −0.05;
   - discordant-street AUC ≥ −0.03;
   - coverage ≥ −0.02.

**Reading, per source:**
- **adopt** if 1–4 all hold;
- **partial** if 1, 3, 4 and bar 2's coverage clause hold but its recall or specificity clause does
  not: the ranking improved, the operating point did not;
- **not adopted** otherwise.

**The fresh Seattle hold-out.**
- **Sampler.** `whole_face.py holdout` reruns #201's sampler with seed 20261217 and #201's strata: 90
  discordant streets, plus 210 absent (A) and 210 present (P) faces on other streets.
- **Exclusions.** It first removes every street #201 sampled, 504 streets.
- **Truth.** The same SDOT table (sp_face sha256 `3768d98a…`).
- **Streets.** A fresh PS API pull, whose sha256 is in `population.json`.
- **Size.** 600 faces on 505 streets. After removing #201's streets, stratum D's population is 2,568
  vs #201's 2,748 (−6.6%). The HT weights describe the remaining population, and that is the estimand.
- **Imagery.** GSV only, through #201's view pipeline, segmenter and settings. Mapillary is covered by
  Laurens.

**Reported, not bars:**
- Seattle test, continuity only.
- Calibration: each source's own Laurens-dev tau at the same specificity target, and Laurens test at
  that tau. This is a ceiling on how much of what remains is threshold.

**Power.** `power` runs before the held-out run, per source, with dev's truth overrides. It takes the
dev split's paired bootstrap SD of the AUC gain (reps where either AUC is undefined are dropped and
counted), scaled by √(scored dev streets / scored test streets). From that it records the expected CI
half-width and the gain detectable at 80% power. The dev gain of the selected config is biased up by
selection among 8, so the MDE is also read against a plain +0.03 to +0.05. Baseline full-face AUC is already about 0.90, so a real gain
of a few hundredths may still fail bar 1. A "not adopted" with a detectable gain above the dev gain
reads as underpowered, not as no effect.

## 5. Contamination, stated

- **Laurens test is semi-contaminated.** Its discordant streets are 13, and all 13 are among the 18
  band-oracle streets whose views Jon rated. His "cross street" notes partly motivated the ±8 m band.
  Bar 3 is the clean-subset check. The final word is the sealed confirmation set (about 49 streets),
  spent once at the final freeze, after calibration.
- **Seattle test** was scored by #201, the segmenter bench and earlier variants, so it is continuity
  only. The fresh hold-out is clean.
- **Dev only.** The diagnosis in section 2 looked at dev-split faces only.

## 6. Possible truth errors

Six dev faces in the diagnosis might have wrong truth (`tags.md`). Jon rated all 45 of their views on
2026-12-17. The ratings went into a review page built by `whole_face.py truth-sheet`. Each card showed
one plain photo, with no segmentation and no hint of what the segmenter saw. His export is
`diagnosis/truth_check_jonf_2026-12-17.json`, and the face verdicts derived from it are in
`diagnosis/truth_overrides.json`.

| face | Jon's views (along the block) | derived |
|---|---|---|
| laurens:99:right | GSV yes ×5; Mapillary some, some (no note), yes, yes, yes | partial |
| laurens:116:right | yes or some in all 10; his notes: trees, driveways and parked cars interrupt it | present |
| laurens:134:left | some in all 10; Mapillary s = 99 m yes (a walk running away from the street) | full absent: on prod Jon re-checked all 9 expert labels on this face and confirmed each one; truth unchanged |
| seattle:5922:left | no, no, no, yes, yes | partial |
| seattle:186:left | can't tell, no, yes, yes, yes | partial |
| seattle:25678:left | no, then can't tell ×4 | undetermined (unchanged) |

So of the 23 Laurens-dev full-absent faces (21 scored on GSV, all 23 on Mapillary), one has a
sidewalk along the whole face and one is partial.

**The symmetric check.** Correcting only the baseline's misses would favour the baseline, because it
scored those faces high (Neon's second review). So Jon rated, on a second sheet built the same way
(`truth-sheet --set present`, random face order, no labels or scores shown), the 10 lowest-scoring dev
faces labeled full present: 5 per city, by the baseline's lowest score over sources. That sheet also
stated the occlusion convention: answer yes when cars or trees hide part of a sidewalk that runs on
behind them. His export is `diagnosis/truth_check_present_jonf_2026-12-17.json`.

| face | Jon's views | derived |
|---|---|---|
| seattle:6199:left, 11723:right, 18595:left, 16973:left | yes in every view | present |
| seattle:25049:right | yes, yes, then some ×3, all noted "cars partially occlude" | present |
| laurens:131:right | yes ×10 | present |
| laurens:98:right | yes but one can't tell (a vehicle) and one some (ends at the corner's ramps) | present |
| laurens:82:left | GSV yes; Mapillary some (no note) and four can't tell at a concrete lot | partial |
| laurens:46:left | GSV some ×3 (the walk there runs away from the street), then yes ×2; Mapillary mostly some | partial |
| laurens:67:left | some where the sidewalk becomes a concrete lot, and once with no note | partial |

**One rule for both sheets** (`truth_overrides.json`): a `some` counts as yes only when Jon's note
blames occlusion or a crossing (driveway, alley, the corner's ramps); can't tell is ignored; all yes =
present, all no = absent, anything else = partial; fewer than two determinate views = undetermined.
Written down after the second sheet, it moves laurens:99:right from the first derivation's present
to partial (two Mapillary `some` with no note). Net: of 16 checked dev faces, 1 absent → present, 1
absent → partial, 3 present → partial, 2 Seattle absent → partial, 9 unchanged or undetermined.

**Why 99:right was labeled absent.** Its one sided label, laurens:3645 (Jon's), is correct but points
at the other face. It was placed from a Mapillary pano 6.6 m right of the centerline, looking back
and left; PS placed it short, 1.2 m right of the centerline, and so stored it as `right`. #208's
`truth_dropdis` sensitivity drops it as a direction-disagreeing label. The left face has a set-back
walk for its first ~60 m and none after, so the label belongs there. Nothing to fix on prod.

**laurens:134:left.** Jon's views show some walkway along it, but on prod he re-checked all 9 expert
NoSidewalk labels on the face and confirmed each, so its truth stays full absent. Two Seattle faces are partial. `--truth-overrides`
applies these verdicts:
- `present` makes a face full present;
- `partial` drops it from full-face metrics.

Overrides refuse any face outside dev. Jon also noted the Mapillary views of laurens:116:right are
"massively rotated", which is the GoPro tilt problem.

**Dev selects on Jon's corrected truth** (his decision, 2026-12-18): `dev` and `power` run with
`--truth-overrides diagnosis/truth_overrides.json`, and as-labeled truth is run once as a
sensitivity (`dev` without overrides, into its own `--out` dir; never used to select). A selection that differs between the
two is reported as unstable. Laurens test and the Seattle hold-out are never corrected. If dev's
label-error rate (5 of 16 checked faces, chosen as the likeliest errors) holds anywhere near it in
Laurens test, it caps the gains bars 1 and 2 can show.

## 7. Results

**Dev (2026-12-18, after the freeze; no deviations).** Corrected truth (`dev_grid.json`,
`selection.json`). The specificity target is 0.9958. All 8 configs pass every guard.

| config | objective | Laurens GSV | Laurens Mly | Seattle | disc | tau |
|---|---|---|---|---|---|---|
| al15_share_q75 (baseline) | 0.903 | 0.864 | 0.942 | 0.965 | 0.891 | 0.0443 |
| al15_share_median | 0.967 | 0.934 | 1.000 | 0.990 | 0.974 | 0.0213 |
| al8_share_q75 | 0.906 | 0.860 | 0.952 | 0.967 | 0.904 | 0.0511 |
| al8_share_median | 0.960 | 0.922 | 0.997 | 0.992 | 0.981 | 0.0216 |
| **al15_strip_q75 (selected)** | 0.978 | 0.961 | 0.995 | 0.966 | 0.862 | 0.0388 |
| al15_strip_median | 0.981 | 0.972 | 0.990 | 0.993 | 0.958 | 0.0244 |
| al8_strip_q75 | 0.973 | 0.952 | 0.995 | 0.969 | 0.862 | 0.0385 |
| al8_strip_median | 0.979 | 0.965 | 0.992 | 0.994 | 0.958 | 0.0298 |

All configs are lateral 3–15 m. al15_strip_median has the best objective. al15_strip_q75 is within
0.02 of it and has one change from the baseline instead of two, so the tie rule selects it.

**Sensitivity, as-labeled truth** (`dev_as_labeled/`): it selects the same config (0.928 vs the
baseline's 0.859). The selection is **stable**.

**Power** (`power.json`, corrected truth, 2,000 valid reps per source):

| source | dev streets → test | dev AUC gain | expected CI half-width | MDE at 80% |
|---|---|---|---|---|
| GSV | 26 → 64 | 0.097 | 0.080 | 0.115 |
| Mapillary | 27 → 64 | 0.053 | 0.058 | 0.083 |

On both sources the MDE is above the dev gain, which selection among 8 already biases up. Bar 1 is
underpowered, so a "not adopted" will read as underpowered, not as no effect (section 4).

**Held-out (2026-12-18, run once; `heldout_metrics.json`, locks with sha256 inside).** Arm =
al15_strip_q75 at tau 0.0388, baseline at 0.0443. Each tau comes from the Seattle-dev specificity
target. Differences are arm − baseline, with paired street-clustered 95% CIs.

| set | AUC base → arm (CI of gain) | recall base → arm (CI) | specificity base → arm |
|---|---|---|---|
| Laurens test, GSV (107 faces) | 0.918 → 0.966 (−0.014, +0.112) | 0.683 → 0.700 (−0.088, +0.117) | 0.979 → 1.000 |
| Laurens test, Mapillary (107) | 0.875 → 0.972 (**+0.019, +0.189**) | 0.683 → 0.750 (−0.066, +0.191) | 0.936 → 1.000 |
| Laurens test without band-oracle streets, GSV (86) | 0.920 → 0.960 | 0.685 → 0.704 | 0.969 → 1.000 |
| same, Mapillary (86) | 0.896 → 0.976 | 0.685 → 0.741 | 0.969 → 1.000 |
| fresh Seattle hold-out, GSV (567, HT-weighted) | 0.939 → 0.962 (**+0.002, +0.046**) | 0.762 → 0.652 (**−0.152, −0.069**) | 0.982 → 0.987 |

Bars, per source:

| bar | GSV | Mapillary |
|---|---|---|
| 1. Laurens AUC gain CI above 0 | fail | pass |
| 2. recall +0.10, specificity, coverage | recall fails (+0.017) | recall fails (+0.067) |
| 3. no-oracle AUC gain > 0 | pass (+0.039) | pass (+0.080) |
| 4. Seattle hold-out non-regression | recall fails (−0.109); AUC, precision, disc (0.875 → 0.920), coverage pass | same |

**Reading: not adopted, on both sources.** GSV fails bars 1, 2 and 4. Mapillary fails bar 4's recall
clause, which also rules out "partial".

**What the bars say together.** The ranking improved on every set: the AUC gain is positive
everywhere, and its CI clears 0 on Laurens Mapillary and on the fresh Seattle hold-out. What failed
is the operating point. The arm's Seattle-transferred tau is stricter: Seattle specificity rises
0.005, and recall falls 0.11. Seattle test (continuity only) shows the same thing: AUC +0.016, recall
−0.123. The GSV AUC miss is as power predicted (MDE 0.115, observed +0.047).

**Calibration (reported, not a bar).** Each source's own Laurens-dev tau, applied to Laurens test:

| source | arm: recall / specificity / precision | baseline: recall / specificity / precision |
|---|---|---|
| GSV | 0.817 / 0.979 / 0.980 (tau 0.067) | 0.817 / 0.936 / 0.942 (tau 0.082) |
| Mapillary | 0.917 / 0.894 / 0.917 (tau 0.120) | 0.833 / 0.638 / 0.746 (tau 0.105) |

At a per-source Laurens tau, the arm matches or beats the baseline on every clause. That tau was
fit on Laurens dev, so this is a ceiling on how much of the shortfall is threshold, not a result.
The strip feature is not adopted under this pre-registration. A follow-up that pre-registers the
threshold rule (per source, not transferred from Seattle) and spends the sealed confirmation set is
the open question.

**Limitation, from Jon (2026-12-18).** The faces he rated in Seattle and Laurens felt rural and
suburban. Nothing here tests dense urban streets, where most faces have sidewalk and a false alarm
costs most. A follow-up needs cities of other kinds, with new ground truth from Jon.

## 9. Follow-up diagnostics (exploratory, after the held-out run)

Not pre-registered. These were run on 2026-12-18 after Neon's adversarial review of a multi-city
ground-truth plan (`data/whole_face/neon_review_2026-12-18_multicity_plan.json`; the plan is
`data/whole_face/multicity_plan_2026-12-18_reviewed.md`). They use only spent or unsealed data,
with Jon's corrected dev truth. The sealed Laurens set is not read. Script:
`scripts/whole_face_followup.py`; outputs: `data/whole_face/followup/`. The four configs are the
lateral 3–15 m, ±15 m ones. CIs are paired street-cluster bootstraps (1,000 reps).

**(a) The high-specificity tail.** Partial AUC over FPR ≤ 0.05, normalised, challenger minus
baseline (share_q75):

| set | share_median | strip_q75 | strip_median |
|---|---|---|---|
| Laurens GSV (dev+test) | +0.13 (+0.05, +0.20) | +0.12 (+0.02, +0.23) | +0.17 (+0.07, +0.27) |
| Laurens Mapillary | +0.11 (−0.04, +0.24) | +0.16 (+0.01, +0.29) | +0.20 (+0.05, +0.33) |
| Seattle #201 sample (dev+test, weighted) | +0.03 (−0.01, +0.07) | −0.01 (−0.06, +0.03) | −0.04 (−0.09, +0.02) |
| Seattle hold-out (weighted) | −0.12 (−0.37, +0.07) | −0.12 (−0.32, +0.05) | −0.36 (−0.65, −0.05) |

The challengers gain in the tail on Laurens. On Seattle they do not, although every full-range
AUC rises. **The cause is a mass of exact-zero scores.** On the hold-out, present faces scoring
exactly 0 number 4 for the baseline (0.23% of the present weight), 7 for share_median and
strip_q75 (1.25%), and 12 for strip_median (2.8%). A present face at 0 ties with every absent face
at 0 (113 to 216 of them), so no threshold reaches specificity above 1 minus that share without
going below 0, where recall is 0. Strip and median pooling push more faces to exactly 0, of both
truths.

**(b) Threshold instability.** Refitting tau on bootstrapped Seattle dev (43 full-present faces)
and reading it on the hold-out (5–95% of reps):

| config | tau, frozen target | hold-out specificity | hold-out recall |
|---|---|---|---|
| share_q75 | 0.044 (0.014–0.092) | 0.982 (0.919–0.992) | 0.762 (0.610–0.882) |
| strip_q75 | 0.039 (0.000–0.119) | 0.987 (0.971–1.000) | 0.652 (0.000–0.816) |

For the strip configs, at least 5% of refits collapse tau to 0 and recall to 0. Fitting on dev and
test together (271 present faces) collapses tau below 0 for **every** config, the baseline too:
the bigger sample holds a heavily weighted present face at or near 0, so the 0.9958 target cannot
be met. Dev's lowest present scores are set by single faces of weight 15.3 and 119.3. Lowering
the target to 0.99 or 0.98 does not move tau for three of the four configs. Neon's reading holds:
the operating point is an artefact of one or two faces, not a cross-city transfer problem.

**(c) Urban form in Seattle.** Street-network density (km of PS street per km² within 400 m)
splits the eligible population into terciles at 13.7 and 16.4 km/km². Absent faces make up 32%,
16% and 5% of the low, mid and high terciles. The faces Jon saw are skewed: unweighted, the #201
sample is 45% low tercile (the population is 33%), and 5 of the 8 Seattle faces he checked were
low or mid. Weighted, the sample matches the population. On the hold-out at the frozen taus,
dense streets give few false alarms (high tercile: 2 of 104 present faces for the baseline, 1 for
strip_q75, 4 for strip_median) and lower recall (0.70 baseline, 0.57 strip_q75; 34 absent faces).
So in dense Seattle the risk is missed no-sidewalk faces, not false alarms. Density is a proxy:
the high tercile is not all downtown.

**(d) Seattle's Mapillary scale.** In Seattle 49% of Mapillary panos stand more than 4 m off the
centerline (Laurens 17%). The GoPro Max captures sit a median 6.7 m off; NCTech and Microsoft rigs
sit at 0.8–1.5 m, as cars do. On present faces, a view from a pano more than 4 m off-centre
**toward** the face has a median walk_share of 0.0003 (centred views 0.16): the camera stands on
the sidewalk, which then lies inside the 3 m near edge of the band. Those zeros make Seattle's
Mapillary tau about 0. With only centred panos (≤ 4 m), the tau is 0.006 (share) and 0.009
(strip), against Laurens' 0.034 and 0.038: the gap narrows from degenerate to about 4–6×, so
capture geometry explains much of it, not all.

**(e) The exact-zero present faces, rated blind by Jon.** The 12 hold-out faces labeled present that
score exactly 0 under any of the four configs were mixed with 8 decoys (4 absent faces at 0, 4 present
faces above 0) on a sheet of one photo per card, each opening its full panorama, with opaque card ids
(`whole_face_followup.py zero-sheet`; export `data/whole_face/followup/zero_check_jonf_2026-12-18.json`,
key `zero_sheet_key.json`). All 8 decoys matched SDOT. After corrections agreed with Jon
(`zero_check_corrections.json`: two order effects, a narrow walkable walkway counts as sidewalk, a
sidewalk the view cannot see still counts and is tagged `out_of_view`), the 12 are: **8 present**
(seattle:8113:right, 7597:left, 10624:right, 16959:left, 11378:right, 1456:left, 26423:right, and 3781:right,
which is out of view, raised behind steps), **3 partial** (4551:right, 17742:left, 4172:right) and **1
absent** (16960:right, re-checked). So SDOT's truth mostly holds, and most zeros are the model missing a
real sidewalk. Measured on the segmentation, occlusion explains few of them: on 7597:left the occluder
share of the band is 0% in all five views and the walkway share 0–9%; 16959:left is brick; the two narrow
walkways read 0–10% walkway. The segmenter not recognising the walkway is the main cause.

**(f) Other segmenters on the same photos.** The four segmenter-bench arms (`docs/segmenter-bench.md`)
ran on the sheet's 93 photos (klone job 44337121, `scripts/zero_segment_klone.sh`; bands in
`data/whole_face/followup/zero93_bands/`, scores in `zero_segmenters.json`). Truth is Jon's per-photo
verdict after the corrections, with the narrow-walkway rule applied to its sides; can't tell is left out
(57 yes, 35 no). "Empty" means walkway under 2% of the band.

| segmenter | AUC, yes vs no | yes photos read empty | no photos with walkway |
|---|---|---|---|
| Mask2Former-Vistas (baseline) | 0.860 | 25 / 57 | 0 / 35 |
| EoMT DINOv3 ADE | 0.851 | 20 / 57 | 1 / 35 |
| EoMT DINOv3 ADE, paths variant | 0.822 | 18 / 57 | 4 / 35 |
| OneFormer Cityscapes | 0.836 | 13 / 57 | 8 / 35 |
| EoMT Cityscapes | 0.826 | 13 / 57 | 7 / 35 |
| SAM 3 | 0.807 | 10 / 55 | 13 / 32 |

None separates better than the baseline; each finds more of the missed sidewalks only by also
finding walkway where Jon saw none. But the misses are not hard for all of them: of the baseline's 25
empty yes photos, 22 are read as walkway by at least one other arm, and only 3 are empty in every
arm. These photos were chosen for zero scores and come from 20 sides, so the numbers are a
diagnosis, not an estimate. (OneFormer's load report lists the Swin backbone's final layernorm as
newly initialised; as `docs/segmenter-bench.md` section 2 notes, the pixel decoder reads the per-stage
feature maps, not that norm, so it is unused.)

**What this changes.**
- The exact-zero present faces are mostly segmenter misses (e): brick, narrow walkways, and
  plain sidewalks it does not label. No single other segmenter fixes that without false walkway (f),
  but their misses differ, so a combination or a fine-tune is the next thing to try, ahead of the
  threshold rule.
- A threshold rule must survive ties at 0. Options: a target the zero mass allows, a score that
  breaks ties (for example a fallback to share when strip is 0), or flagging only faces scored
  above some coverage.
- Mapillary panos captured off the roadway need the band measured from the centerline, or to be
  dropped, before any Mapillary tau means anything.
- New cities are worth collecting only after these, and for recall on dense streets more than
  for false alarms.

## 8. Replication

```bash
# klone: label maps from the archived input tars -> ground-sample grids; fresh Seattle hold-out
B=/gscratch/makelab/$USER/whole-face-246            # code/ = this branch
sbatch --export=ALL,B=$B,STEP=grid scripts/whole_face_klone.sh
sbatch --export=ALL,B=$B,STEP=hgsv scripts/whole_face_klone.sh
sbatch --export=ALL,B=$B,STEP=hsegment --gpus=1 --mem=64G scripts/whole_face_klone.sh
# Mac (grids copied back)
SP=../Planning/reference/sidewalk-presence-sdot-study/results/sp_face.csv.gz
python scripts/whole_face.py check --grid grid_seattle.npz --bands docs/overnight/data/nosidewalk_zeroshot/view_bands.jsonl.gz
python scripts/whole_face.py check --grid grid_laurens.npz --bands docs/data/nosidewalk_laurens/view_bands.jsonl.gz
python scripts/whole_face.py reproduce --grid-seattle grid_seattle.npz --grid-laurens grid_laurens.npz --sp-face $SP
python scripts/whole_face.py dev --grid-seattle grid_seattle.npz --grid-laurens grid_laurens.npz --sp-face $SP
python scripts/whole_face.py power --grid-seattle grid_seattle.npz --grid-laurens grid_laurens.npz --sp-face $SP
python scripts/whole_face.py heldout --grid-seattle grid_seattle.npz --grid-laurens grid_laurens.npz \
    --grid-holdout grid_holdout.npz --holdout-work <holdout work dir> --sp-face $SP
```
