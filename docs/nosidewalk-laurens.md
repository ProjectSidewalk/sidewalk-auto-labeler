# NoSidewalk step zero on Laurens, IA: the #201 arm against expert labels (Mapillary + GSV)

Issue #208. Code: `scripts/nosidewalk_laurens.py` (+ `scripts/nosidewalk_laurens_klone.sh`); small data:
`docs/data/nosidewalk_laurens/`; figures: `docs/figures/nosidewalk-laurens/`. Written by Claude Opus 5.5
(`claude-opus-5-5`) from the plan agreed on the issue (plan by Fable 5.2, adversarial review by Opus 5.5).

**Status: scored 2026-12-08 PT.** The pre-registration (section 2) was committed and pushed as `0923e42` before any view
was rendered or any score existed; it is unchanged since. Section 5 holds the notes made after scoring. No rule,
metric or number was changed. Dated clarifications (2026-12-08, after reviews 1 and 2 of #209) reword how two
registered readings are to be read: R1's bar (C1) and the side-swap comparison (C4).

> **Key takeaways** (all study streets unless marked; numbers from `docs/data/nosidewalk_laurens/metrics.json`,
> `populations.<all|test>.point` / `.ci95`, keys `<truth>|<source>|<metric>`)
>
> 1. **The arm ranks Laurens faces, on both sources, about as well as Seattle's Mapillary arm, and well below
>    Seattle's GSV arm.** AUC Mapillary 0.822 [0.760, 0.879], GSV 0.838 [0.783, 0.885] (`truth|mly|auc`,
>    `truth|gsv|auc`); Seattle GSV 0.95, Seattle Mapillary 0.79 (#201's q75 Mapillary variant). R1 reads
>    **undetermined** on both (CI straddles 0.80). On full faces (the tier) it reads **transfers**: 0.876
>    [0.810, 0.937] and 0.895 [0.839, 0.944] (`truth_full|*|auc`). Figure `transfer_forest`. R1 borrows the 0.80
>    of #201's gate but applies it to overall AUC; #201 gated discordant-street AUC, and on that quantity Laurens
>    is 0.58 [0.35, 0.79] (Mapillary) and 0.59 [0.44, 0.73] (GSV), so #201's own gate is not met (takeaway 5, C1).
> 2. **At the frozen Seattle threshold it is precise but finds under half the absent faces.** Both sources: 1 of 68
>    present faces called absent (specificity 0.985, precision 0.985 against a 0.68 always-absent baseline), recall
>    0.444 (Mapillary) and 0.449 (GSV) (`truth|*|recall`, `|specificity`, `|precision`). R2 reads **fails** on the
>    primary truth (recall < 0.50, and the dev-refit tau does not reach both bars on the test streets) and
>    **transfers** on the full-face tier (recall 0.639 and 0.617). Figures `score_by_truth`, `transfer_forest`.
> 3. **Partial faces sit between full absent and present faces, and are most, not all, of the misses.** Faces whose
>    labels say the sidewalk "ends abruptly", or whose opposite face says "other side has a sidewalk", score between
>    the two: Mapillary medians 0.017 (full absent), 0.071 (partial), 0.142 (present); 18% of partial faces fall at
>    or below tau vs 64% of full ones (`descriptive.score_distribution|mly`). Of the absent faces missed at the
>    Seattle tau, 50 of 80 (Mapillary) and 45 of 76 (GSV) are partial; 30 of 83 and 31 of 81 full absent faces are
>    still missed (`face_scores.csv`). Figure `partial_faces`.
> 4. **No detectable source gap at this n; the expected Mapillary score-scale shift did not happen.**
>    AUC(GSV) − AUC(Mapillary) = +0.015 [−0.049, +0.077] on 206 paired faces (+0.048 [−0.019, +0.118] on the test
>    split) (`truth|paired|auc_gsv_minus_mly`); R3 reads "no detectable gap at this n". Laurens' GoPro Max scores sit
>    on GSV's scale, so Seattle's own Mapillary threshold (15× lower) recalls only 0.229 (`truth|mly@mlytau|recall`).
>    Face scores correlate across sources at Spearman 0.61. Figure `source_paired`.
> 5. **Much of the ranking is street-level; face-level side discrimination is not established.** The side-swap
>    control (each face scored by the other face's score) reaches 0.79–0.80 (`control|swap_*|auc`), because 59 of
>    110 streets are absent on both sides, and the side-blind street mean is no worse than the face's own score
>    (0.852 [0.787, 0.904] Mapillary, 0.854 [0.798, 0.904] GSV, `control|street_mean_*|auc`; CIs overlap the face
>    score's). On the 18 discordant streets, the descriptive test of side discrimination, AUC is 0.58 [0.35, 0.79]
>    (Mapillary) and 0.59 [0.44, 0.73] (GSV); both CIs contain the 0.5 null (`descriptive.discordant|*`).
>
> **Test-split comparator for later ideas** (77 streets, 148 Mapillary / 144 GSV faces): AUC 0.801 [0.725, 0.875]
> Mapillary, 0.853 [0.792, 0.908] GSV; at the Seattle tau recall 0.426 / 0.495, specificity 1.000 / 0.979
> (`populations.test`).

## 1. Question

Does the zero-training NoSidewalk segmentation arm from #201 (lateral views, Mask2Former-Vistas walkway share in a
3–15 m ground band, q75 pooling, Seattle's threshold), run **unchanged**, separate absent from present block faces in
Laurens, IA, a Mapillary city audited end to end by two expert auditors? Mapillary (GoPro Max, 2025-11) is the
headline arm; GSV (2024-09) is the paired comparison on the same faces. This is the first held-out NoSidewalk number
on open imagery, and the baseline that later ideas are judged against.

## 2. Pre-registration (written 2026-12-08 PT / 2026-12-09 UTC, before any view was rendered or any score existed)

This section, the snapshot, `faces.csv`, the pano and view tables and the score code are committed and pushed
together before `score` runs on real data. The results section quotes that commit's SHA.

### 2.1 The arm, pinned

#201 at `b90b8c1`, merged into this branch (not rebased). `score` refuses to run unless
`scripts/nosidewalk_zeroshot.py` has sha256 `493bc85c…7607feb` over LF-normalised bytes and #201's committed
`metrics.json` still holds both Seattle thresholds below. A later merge of #201 that changes that file is a dated
amendment, never a silent re-run.

Held fixed from #201: 90° FOV, 1024 px views pitched −30° along each face's outward normal from the edge tangent;
Mask2Former Swin-L Mapillary Vistas (revision `4772b6bf…`, run by `footway_segmentation.py segment`, fp16); the ground
band (2.5 m camera height, 3–15 m lateral, ±15 m along, 0.25 m grid); the occluder list; walkway = Sidewalk +
Pedestrian Area + Curb Cut over observed samples; a pano-side observed at ≥ 50% unoccluded; q75 over ≥ 2 observed
pano-sides; pano selection (`nz.select_panos`: mid-block beyond 12 m, within 10 m of the centerline, newest first,
≥ 8 m apart, up to 5).

**Thresholds (frozen):** Seattle GSV `tau = 0.030465444287729196` (#201 `tau_dev`), applied to both sources; for
Mapillary also Seattle's own Mapillary threshold `0.0019746121297602257` (#201 `variants["mly/q75/all/walk_share"]`).

### 2.2 Snapshot (frozen)

Cutoff **T = 2026-12-09T04:20:00Z**, fixed before the pulls. One batched read-only call on the production database
host (`PGOPTIONS='-c default_transaction_read_only=on -c timezone=UTC'`; the session reported read-only and UTC), then
two public GETs, all after T (`snapshot.json` records each start and end time):

- `audit_task` (all 359 rows: id, street, user, completed, start, end; `task_end` is `timestamp with time zone`);
- every expert NoSidewalk row of `label`, with `deleted` and `tutorial`: 1,830 rows, 1,791 live at T, the **same 1,791
  label ids** as the public CSV (`label_counts.json`, `only_in_db` and `only_in_csv` both empty);
- `pano_data` (4,718 panos: 4,716 Mapillary, 2 tutorial), a diagnostic only;
- `/v3/api/rawLabels?filetype=csv` (5,268 labels, none after T) and `/v3/api/streets?filetype=geojson` (164 streets).

Stored in `snapshot_2026-12-09/` with sha256 of every file. The SQL is in `snapshot.json` (`queries`).

### 2.3 Truth (Jon's rules, frozen in `faces.csv`)

- **Expert-complete street:** a task with `completed = true` by Jon (`549187e0-82c9-4014-a48d-31f18083d575`) or Mikey
  (`18b26a38-24ab-402d-a64e-158fc0bb8a8a`) with `task_end ≤ T`. **Labels:** `NoSidewalk` by those two, `time_created ≤ T`.
- **Eligibility,** mirrored from #201: way type residential, tertiary, secondary or primary; status open; length ≥ 40 m.
  159 of 164 streets are eligible. 111 streets are expert-complete; `laurens:124` (20.4 m) is dropped, leaving the
  **study population: 110 streets, 220 faces, 15.0 km**.
- **Side** is `street_side` as stored. Guard: `faces` refuses below 99% agreement between `street_side` and the label's
  geometric side; measured **1,632 of 1,632**.
- **Primary truth:** `absent` = at least one sided expert label on the face; `unknown` = no sided label, but the street
  has a sideless expert label; `present` = neither. Unknown is excluded from the primary metrics (**provisional**,
  decision 2). Counts: **144 absent, 68 present, 8 unknown**.
- **Street patterns** (used for the split and the bootstrap): 59 both absent (AA), 25 both present (PP),
  18 discordant (AP), 8 absent + unknown (AU).
- **Full-face tier** (secondary): an absent face is `full` unless one of its own labels is tagged "ends abruptly" or a
  label on the opposite face is tagged "other side has a sidewalk"; otherwise `partial`. **83 full, 61 partial.** The
  tier scores full absent faces against all present faces.
- **Truth sensitivities** (columns of `faces.csv`; a face failing a stricter absent rule is `excluded`, not moved to
  present):

  | Column | Rule | absent / present / unknown / excluded |
  |---|---|---|
  | `truth_dir` | **named primary sensitivity.** A sideless label takes the side it looks toward when its pano is in the run records (raw GPS), within 4 m of the centerline, and `\|sin(bearing − tangent)\| ≥ 0.5`, with bearing = `camera_heading + (pano_x / pano_width − 0.5) · 360`; otherwise it stays sideless and rule `unknown` still applies | 145 / 70 / 5 / 0 |
  | `truth_unk_absent` | unknown counted absent | 152 / 68 / 0 / 0 |
  | `truth_unk_present` | unknown counted present | 144 / 76 / 0 / 0 |
  | `truth_mid` | absent needs a mid-block label (foot > 12 m from both ends) | 138 / 68 / 8 / 6 |
  | `truth_2lab` | absent needs at least 2 labels | 135 / 68 / 8 / 9 |
  | `truth_dropdis` | sided labels whose viewing direction (same rule) points at the other face are dropped (13 labels) | 143 / 68 / 9 / 0 |

  The direction rule's thresholds were chosen in planning after looking at the 8 unknown faces, which is why it is a
  sensitivity and not the primary. The plan expected it to resolve "about 6 of the 8"; the rule as written resolves 3
  (54 sideless labels take a side, but 5 unknown faces keep at least one label that stays sideless: its pano is not in
  the run records, sits more than 4 m off the centerline, or looks along the street). The rule is applied as written.
- Expert labels on streets outside the study are ignored and counted: 88 (`faces_summary.json`).
- **Dev/test split:** seed `20261208`, 30% of study streets as dev per street pattern (**provisional fraction**):
  33 dev streets (43 absent, 21 present, 2 unknown faces), 77 test streets (101 absent, 47 present, 6 unknown).
  Dev is also the tuning reserve for later ideas.
- City-scoped ids throughout: `laurens:<edge>:<side>`. #201's module constant `CITY` is never changed; the script
  rewrites the uid `nz.view_rows_for_pano` returns and refuses any other prefix.

### 2.4 Panos and views (frozen in `panos_*.csv`, `views_*.csv`)

Candidates are the panos of the recorded runs, so the set is fixed and hashed (`panos_summary.json`):

- **Mapillary:** `runs/laurens/results.raw.jsonl` (sha256 `a7da290d…0340a`; the tracked production submission record has
  the same hash), at **raw GPS positions**, the frame Project Sidewalk serves these panos in and the frame of the expert
  labels. Headings are the SfM compass (`computed_compass_angle`), so positions and headings are a mixed frame; against
  the GPS track the heading is a median 2.4° off (p90 11.9°, 139 of 4,438 over 30°, turns included).
- **GSV:** `runs/laurens_gsv/results.jsonl` (sha256 `83f49aae…38e7`), all 2024-09.

Two departures from #201's enumeration (the selection rule is unchanged): candidates come from the run records, not
live coverage tiles; Mapillary positions are raw GPS, not SfM.

Views are rendered for **every eligible street, audited or not** (159 streets): Mapillary 763 pano-street pairs
(762 panos, 1,526 views), GSV 741 (740 panos, 1,482 views). On study streets every street has ≥ 2 Mapillary panos;
GSV has ≥ 2 on 107 and none on 3; 107 streets have ≥ 2 on both.

Until `score --confirm`, face scores and the gallery are written for the study streets only, so no per-street score of
an unaudited street exists before it is audited.

Diagnostic (adds no candidates): Project Sidewalk holds 221 Mapillary panos that are not in the run records, 111 of
them mid-block on study streets, and 209 expert NoSidewalk labels sit on 85 of them.

### 2.5 Primary metrics (per source, unweighted: a census)

On observed faces with known truth (absent or present):

1. AUC, absent (lower score) vs present.
2. At the Seattle tau: recall of absent, specificity (recall of present), precision of absent, beside the always-absent
   baseline (precision = prevalence, about 0.68), and precision restated at Seattle's absent prevalence
   (0.1738 = (A + D/2) / (A + D + P) from #201's `population.json`) with a bootstrap CI. The restated value is weakly
   determined: it hinges on specificity, which rests on 68 present faces.
3. Coverage: observed faces over known-truth faces, per source and for both.
4. Paired, on faces both sources observe: AUC(GSV) − AUC(Mapillary), and the differences in recall and specificity at
   the Seattle tau.

Every primary number is reported on **all study streets** (fair, since the Seattle tau is frozen) and on the **test
split** only. The test-split figures are the comparator for later ideas' kill lines, because later ideas tune on dev.

**CIs:** 2,000 street-cluster bootstrap reps, seed `20261208` passed explicitly, streets resampled within two groups
(discordant AP, and all others; a street with an unknown face contributes its known face). Paired differences use the
same resampled streets for both sources. Central 95% percentile intervals.

### 2.6 Readings (no CONTINUE/STOP verdict; **provisional** framing, decision 4)

Fixed wording, read on the primary truth and on the full-face tier, on all streets and on the test split:

- **R1, ranking.** Per source: "transfers" if the AUC CI lower bound is ≥ 0.80; "does not" if the upper bound is
  < 0.80; else "undetermined". 0.80 is #201's `CONTINUE_DISC_AUC`; Seattle's own Mapillary AUC was 0.797.
- **R2, threshold.** Per source, on point estimates (CIs shown beside them): "transfers" if at the Seattle tau recall of
  absent ≥ 0.50 and specificity ≥ 0.90; "shifted" if not, but the refit tau (below) reaches both on the test streets;
  else "fails". Seattle's operating point was about 0.72 and 0.99. Also read for Mapillary at Seattle's Mapillary tau
  ("transfers" or "fails" only).
- **R3, source gap.** "GSV better" or "Mapillary better" if the paired AUC difference's CI excludes 0, else "no
  detectable gap at this n". The point gap is the number a later geometry fix must halve.

**Expectation recorded before scoring:** on Seattle, Mapillary at the GSV threshold gave precision 0.19, and Seattle's
Mapillary threshold is 15 times lower, so R2 for Mapillary at the GSV tau is likely to read "shifted" or "fails" from
score scale alone. A primary-truth reading that differs from the full-face reading is attributed to the truth
definition, not to transfer.

### 2.7 Secondary, controls, descriptive

- **Secondary:** the full-face tier (AUC and both recalls per source, R1 and R2 read on it); Mapillary at Seattle's
  Mapillary tau; **refit tau** per source on the dev streets (`nz.threshold_for_recall`, target recall 0.67, unweighted,
  primary truth), evaluated on the test streets beside the Seattle tau on the same faces (the same refit tau serves the
  tier's R2); controls: side-swap AUC (the other face's score), the side-blind street mean, Seattle's way-type prior
  (`-P(absent | way type)` from #201's `population.json`); the truth sensitivities of 2.3.
- **Descriptive only, stated now:** discordant-street AUC and its side-swap null (18 streets, 13 with a partial absent
  face, about 5 clean contrasts); the score distribution of full, partial, present and unknown faces; #201's pooling and
  share variants (AUC only); slices by way type, occlusion and observed pano count; a seeded gallery list of errors at
  the Seattle tau (ids and links, no images, no rating task).

### 2.8 Confirmation set

A later snapshot with the same queries and rules. Its streets are those expert-complete in the new snapshot and not in
this one; truth for this snapshot's streets stays frozen. Everything is fixed now, including the refit taus (stored as
`frozen_taus` in `metrics.json`) and the tier rules. Scored **once**, never incrementally, with `score --confirm`, and
reported alone and pooled with the test set. Up to about 49 eligible streets remain.

### 2.9 What was seen before this commit

In planning, on a trial pull the same day: the truth counts above (identical at the frozen pull), the street patterns,
the tag counts behind the tier, the 8 unknown faces and their sideless labels, pano counts per street, the SfM vs raw
GPS offsets and the heading diagnostic. No image was fetched, no view rendered and no score computed. Allowed before
scoring (truth-blind): coverage counts, the pooled band class histogram, the heading diagnostic.

### 2.10 Provisional items (decisions for Jon)

1. When to score the confirmation set. Planned: once, when Laurens is declared fully audited.
2. Sideless labels: unknown and excluded from the primary, with the direction rule as the named sensitivity; the
   alternative is to make the direction rule primary.
3. Partial faces: absent in the primary (the issue's rule), with the full-face tier as a pre-registered secondary; the
   alternative is to judge transfer on the tier first.
4. Baseline or verdict: a baseline with readings R1–R3 and no CONTINUE/STOP verdict.

Also provisional: the 30% dev fraction.

Amendments are dated and demote the affected number to exploratory.

## 3. What ran (2026-12-08 PT)

| Step | Where | Record |
|---|---|---|
| Snapshot pull: T fixed 04:20:00Z, DB call 04:20:31–35Z, CSV 04:20:41Z, streets 04:20:42Z (UTC) | makelab1 (read-only), public API | `snapshot_2026-12-09/snapshot.json` |
| `snapshot`, `faces`, `panos` | local | `faces_summary.json`, `panos_summary.json` |
| Pre-registration pushed | GitHub | commit `0923e42` |
| `views --source gsv`: 739 of 740 panos (`laurens` GSV pano `vWBIWkdjM4v39tyyYQJAxQ` returned no metadata), 1,480 views | klone job 43953737, 8 CPUs, 3 min 9 s | `fetched_gsv.csv`, `klone_logs/` |
| `views --source mly`: 762 of 762 panos, 1,526 views | klone job 43953738, 8 CPUs, 5 min 59 s | `fetched_mly.csv` |
| segment + `bands` (#201's klone script, unchanged), both sources in one job | klone job 43953739, 1 × Quadro RTX 6000, fp16, 10 min 53 s (0.18 GPU-hours), 6.2 images/s | `segment_manifest.json.gz`, `bands_meta.json`, `view_bands.jsonl.gz` |
| `nosidewalk_zeroshot.py manifest` (sha256 of 3,006 views + 3,006 label maps) | klone job 43953740, 1 min 45 s | `input_manifest.json.gz` |
| `score` (2,000 bootstrap reps), `figures` | local, about 1 min | `metrics.json`, `face_scores.csv`, `gallery.csv`, figures |

Truth-blind checks after rendering: every live Mapillary compass matched the run record (max difference 0.00005°) and
every live GSV heading matched (max 0.048°) (`views_summary.json`). #201 segmented its GSV views on an RTX 2080 Ti
and its Mapillary views on an A40 (`docs/overnight/nosidewalk_zeroshot.md` section 2; its manifests record only the
last job's device). This run used one Quadro RTX 6000 for both Laurens sources, under the same fp16 recipe, so the
paired comparison is on one GPU.
The segmentation environment is #201's: the same klone interpreter (`nosidewalk_zeroshot_klone.sh`'s default
`PY_GPU`), torch 2.6.0, transformers 5.15.0, model revision `4772b6bf`, read from both runs' `segment_manifest.json`.
Both runs' logs print the same transformers load report (section 5, clarification C3).
Running `score` twice gave identical `metrics.json`; running `figures` twice gave identical figure bytes.

## 4. Results

### 4.1 Primary, per source (unweighted census; 95% street-cluster bootstrap CIs)

All study streets (110 streets; 212 Mapillary and 206 GSV faces with known truth observed):

| | Mapillary | GSV | Seattle (#201, weighted) |
|---|---|---|---|
| AUC | 0.822 [0.760, 0.879] | 0.838 [0.783, 0.885] | GSV 0.947; Mapillary 0.788 (q75 variant; C2) |
| Recall of absent at Seattle tau | 0.444 [0.361, 0.531] | 0.449 [0.356, 0.545] | 0.72 |
| Specificity at Seattle tau | 0.985 [0.950, 1.000] | 0.985 [0.950, 1.000] | 0.99 |
| Precision at Seattle tau (baseline = prevalence) | 0.985 (0.679) | 0.984 (0.670) | 0.92 |
| Precision restated at Seattle's 0.174 prevalence (weakly determined) | 0.864 [0.646, 1.000] | 0.865 [0.650, 1.000] | |
| Coverage of known-truth faces | 1.000 | 0.972 (3 streets have no GSV pano) | |

Test split (77 streets; 148 Mapillary, 144 GSV faces): AUC 0.801 [0.725, 0.875] and 0.853 [0.792, 0.908]; recall
0.426 and 0.495; specificity 1.000 (47 of 47) and 0.979; restated precision 1.000 and 0.830 [0.595, 1.000].

Paired (faces both observe; GSV minus Mapillary): AUC +0.015 [−0.049, +0.077], recall +0.007 [−0.086, +0.102],
specificity 0.000 [−0.045, +0.041] on all streets; on the test split AUC +0.048 [−0.019, +0.118].

### 4.2 Readings

| | Primary truth, all | Primary, test | Full-face tier, all | Full-face, test |
|---|---|---|---|---|
| R1 Mapillary | undetermined | undetermined | **transfers** (0.876 [0.810, 0.937]) | undetermined (0.874 [0.788, 0.950]) |
| R1 GSV | undetermined | undetermined | **transfers** (0.895 [0.839, 0.944]) | **transfers** (0.918 [0.859, 0.969]) |
| R2 Mapillary (Seattle tau) | fails | fails | **transfers** (recall 0.639, spec 0.985) | **transfers** (0.617, 1.000) |
| R2 GSV (Seattle tau) | fails | fails | **transfers** (0.617, 0.985) | **transfers** (0.667, 0.979) |
| R2 Mapillary at Seattle's Mapillary tau | fails (recall 0.229) | fails | fails (0.337) | fails |
| R3 | no detectable gap | no detectable gap | no detectable gap | no detectable gap |

R1 applies #201's 0.80 to overall AUC, as registered. #201's gate applied it to discordant-street AUC (Seattle 0.844
[0.783, 0.900]); on that quantity Laurens is 0.583 [0.352, 0.793] Mapillary and 0.590 [0.441, 0.735] GSV
(`descriptive.discordant|<source>.auc_ci95`). Both points are under #201's CONTINUE bar (0.80) and its STOP line
(0.70), which #201 read on point estimates. An R1 "transfers" here therefore does not mean #201's gate is met (C1).
No STOP is read here: this study registered no verdict.

R2 "fails" rather than "shifted" on the primary truth because the dev-refit thresholds (Mapillary 0.0725, GSV 0.1179;
`frozen_taus`) trade specificity for recall on the test streets: Mapillary recall 0.683 at specificity 0.872, GSV
0.763 at 0.723 (`refit_on_test_streets`), both under the 0.90 specificity bar.

As pre-registered, the primary and full-face readings differ, and that difference is attributed to the truth
definition (partial faces), not to transfer.

**The recorded expectation was wrong.** It predicted that R2 for Mapillary at the Seattle tau would read "shifted" or
"fails" from score scale alone. On the full-face tier it reads "transfers", and on the primary truth Mapillary fails
for the same reason GSV does (recall), not from scale: Laurens' Mapillary scores sit on GSV's scale (figure
`source_paired`), unlike Seattle's.

### 4.3 Secondary and controls (all study streets)

| | Mapillary | GSV |
|---|---|---|
| Side-swap AUC (the other face's score) | 0.789 | 0.802 |
| Side-blind street mean AUC | 0.852 | 0.854 |
| Seattle way-type prior AUC | 0.594 (source-free) | |

Truth sensitivities (AUC [CI]; recall and specificity at the Seattle tau):

| Truth | Mapillary | GSV |
|---|---|---|
| primary (`truth`) | 0.822 [0.760, 0.879]; 0.444, 0.985 | 0.838 [0.783, 0.885]; 0.449, 0.985 |
| direction rule (`truth_dir`) | 0.824 [0.762, 0.882]; 0.441, 0.986 | 0.841 [0.788, 0.888]; 0.453, 0.986 |
| unknown as absent | 0.819 [0.755, 0.876]; 0.434, 0.985 | 0.825 [0.766, 0.878]; 0.445, 0.985 |
| unknown as present | 0.799 [0.733, 0.860]; 0.444, 0.961 | 0.817 [0.760, 0.871]; 0.449, 0.947 |
| absent needs a mid-block label | 0.821 [0.758, 0.879]; 0.449, 0.985 | 0.843 [0.789, 0.891]; 0.462, 0.985 |
| absent needs 2 labels | 0.830 [0.767, 0.887]; 0.474, 0.985 | 0.844 [0.790, 0.892]; 0.477, 0.985 |
| direction-disagreeing labels dropped | 0.822 [0.759, 0.879]; 0.448, 0.985 | 0.838 [0.783, 0.886]; 0.453, 0.985 |

No sensitivity moves an AUC by more than 0.023 or changes an R1 reading. Unknown faces score like partial ones
(GSV median 0.159, Mapillary 0.072), so counting them present costs a little specificity.

### 4.4 Descriptive (stated in advance; no reading)

- **Discordant streets** (18, all observed by both): AUC 0.583 [0.352, 0.793] Mapillary, 0.590 [0.441, 0.735] GSV
  (street bootstrap over these 18 streets, seed `20261208`, 2,000 reps); both CIs contain 0.5. The registered side-swap
  "null" (0.417 and 0.410) is 1 − AUC by construction on these streets, so it is not a separate test (C4). 13 of the
  18 absent faces are partial.
- **Score distributions** (`descriptive.score_distribution|<source>`): medians full absent / partial absent /
  present: Mapillary 0.017 / 0.071 / 0.142, GSV 0.015 / 0.104 / 0.169. 27% (Mapillary) and 33% (GSV) of full absent faces score exactly 0.
- **#201's variants** (AUC, primary truth): median pooling 0.852 / 0.877 and mean pooling 0.845 / 0.868 (Mapillary /
  GSV) beat the pre-registered q75 (0.822 / 0.838); the near half-band alone is weakest (0.776 / 0.614); Curb share
  0.596 / 0.640. Not tuned on: q75 stays the arm.
- **Slices:** residential AUC 0.819 / 0.804 (161 / 157 faces), tertiary 0.805 / 0.882 (51 / 49). Nearly every face
  has 5 observed pano-sides and occlusion under 0.2, so those slices are uninformative here.
- **Errors at the Seattle tau** (`gallery.csv`, ids and links only): one false absent per source
  (`laurens:82:left` on Mapillary, score 0; `laurens:66:left` on GSV, 0.016), and 80 (Mapillary) and 76 (GSV)
  missed absent faces, of which the gallery lists a seeded 20 per source.

### 4.5 Figures

![Two strip plots, Mapillary left and GSV right, of face scores on a symlog axis for absent and present faces, with the Seattle threshold as a dashed line. Present faces cluster above the threshold (one exception per source); absent faces spread across the whole range, about half above the threshold.](figures/nosidewalk-laurens/score_by_truth.png)

*`score_by_truth`: does the Seattle threshold fall between absent and present faces?* Almost every present face is
above it; about half of absent faces are too.

![Forest plot with three panels (AUC from 0.5, recall at Seattle tau, specificity at Seattle tau) and four rows (Mapillary and GSV, each on the primary truth and the full-face tier), points with 95% CIs for all streets (filled) and the test split (open), dashed lines at the reading bars 0.80, 0.50 and 0.90, and dotted lines at Seattle's values. AUC CIs straddle 0.80 on the primary truth and clear it on the full-face tier; recall sits below 0.50 on the primary truth and above it on the tier; specificity is near 1 everywhere.](figures/nosidewalk-laurens/transfer_forest.png)

*`transfer_forest`: how far is each source from Seattle?* Recall is the gap; specificity matches Seattle.

![Scatter of Mapillary face score against GSV face score on symlog axes for faces both sources observe, coloured by truth, with Spearman rho 0.61. Present faces cluster in the upper right; absent faces spread along both axes, including a column at GSV score 0 and a row at Mapillary score 0.](figures/nosidewalk-laurens/source_paired.png)

*`source_paired`: do Mapillary and GSV score the same face alike?* Broadly, and on the same scale.

![Cumulative distributions of face score for full absent, partial absent and present faces, one panel per source, with the Seattle threshold. The partial-face curve lies between the full-absent and present curves on both sources.](figures/nosidewalk-laurens/partial_faces.png)

*`partial_faces`: do partial faces sit between full absent and present faces?* Yes, on both sources.

## 5. Amendments

No amendment to a rule, metric or number; C1 and C4 reword two readings. Two notes, made after scoring and changing
no number:

- 2026-12-08: the `metrics.json` key `gallery_faces` was renamed `gallery_rows`, because it counts gallery rows
  (one per view), not faces. `score` re-run: identical output apart from the key.
- The plan expected the direction rule to resolve about 6 of the 8 unknown faces; section 2.3 records, before
  scoring, that the rule as written resolves 3.

**Clarifications, 2026-12-08, after reviews 1 and 2 of #209.** These change no rule and no number registered in
`0923e42`, and section 2 stays as frozen. Two of them change how a registered reading is to be read: C1 (what R1's
bar measures) and C4 (the side-swap comparison is not evidence). `score` was re-run: `metrics.json` gained only the two discordant CIs below, every
other value is byte-for-byte the same, and `face_scores.csv` and `gallery.csv` are unchanged.

- **C1, R1's bar.** Section 2.6 calls 0.80 "#201's `CONTINUE_DISC_AUC`". The number is #201's, but #201 applied it to
  discordant-street AUC (`decide`, clause `disc_auc_ge_0.80`, on the point estimate), and R1 applies it to the CI of
  overall AUC. The two are different quantities. #201's quantity is reported beside R1 in section 4.2. Here it is
  0.58 and 0.59, under both #201's CONTINUE bar and its STOP line (0.70).
- **C2, two Seattle Mapillary AUCs.** Section 2.6's 0.797 is #201's `mapillary.mly_on_same_faces.auc` (the 135 faces
  both Seattle sources observe). Section 4.1 and `transfer_forest` use 0.788, #201's
  `variants["mly/q75/all/walk_share"].auc`, the same arm on every Mapillary-observed test face. Takeaway 1's 0.79 is
  the latter.
- **C3, segmentation environment.** The pin in 2.1 covers the script and Seattle's thresholds. This clarification
  adds the environment. #201's Seattle segment jobs and this run used the same interpreter, with torch 2.6.0 and
  transformers 5.15.0 (both `segment_manifest.json`). Both runs' logs print the same load report:
  `swin.layernorm.{weight,bias}` MISSING (newly initialised) and `relative_position_index` UNEXPECTED. So "unchanged"
  holds for the model as loaded, not only for the script. Whether those two parameters affect the label maps was not
  tested here. A re-run under another transformers version is a different arm until shown otherwise. Only the GPU
  differed (Seattle: RTX 2080 Ti for GSV, A40 for Mapillary; here one Quadro RTX 6000). Evidence: for Laurens,
  `klone_logs/nszs-43953739.out` and `segment_manifest.json.gz`. For Seattle, #201's repo files record neither, so
  the load reports, the log hashes and the manifest's versions were read on klone (read-only, #201's scrubbed work
  dir) and committed in `seattle_201_segment_env.txt`.
- **C4, the side-swap null.** On a discordant street the swap score of a face is the other face's score, so swap
  AUC = 1 − AUC there. The comparison 2.7 registered is therefore not evidence; the null for discordant AUC is 0.5.
  A CI for discordant AUC (`descriptive.discordant|<source>.auc_ci95`) was added to `score`: the same street
  bootstrap as 2.5, over the 18 discordant streets, beside `n_streets`. Below 10 discordant streets (possible on the
  confirmation set) no CI is given, because a bootstrap over one to a few streets is degenerate.
- **C5, the cutoff.** T = 04:20:00Z is a round time chosen just before it was recorded (`cutoff_fixed_at`
  04:20:19Z). The database pull started at 04:20:31Z, 31 s after T and 12 s after the recording. "Fixed before the
  pulls" in 2.2 means before any pull began. `snapshot` checks only that
  each pull started after T; no label was created after T (`label_counts.json`).
- **C6, per-street scores of unaudited streets.** Section 2.4 is true of committed *scores*. `view_bands.jsonl.gz`
  holds per-view class histograms for all 159 eligible streets, 49 of them outside the study. That was the plan, and
  `score --confirm` must therefore be run before anyone computes face scores for streets that later join the study.
- **C7, census.** "Census" in 2.5 means every audited study street (110 of the 159 eligible). It is not a sample of
  Laurens. The audited streets were chosen by the auditors, not at random.
- **Code changes with no effect on any number:** `latest_snapshot` was renamed `study_snapshot`, which is what it
  always returned. `faces` and `panos` refuse to write a later snapshot over the frozen study files. `score --confirm`
  refuses when `metrics_confirm.json` already exists. The new tests 13–20 pin the boundaries, the readings and these
  guards. In `transfer_forest`, every row is now drawn in one ink, because the y axis already names the source and
  blue and orange mean present and absent in the other figures, and the AUC panel now starts at 0.5. The pulled
  files behind the snapshot are now committed (`snapshot_2026-12-09/pull/`), so `snapshot` re-runs from the repo
  (section 7).
- **Code changes after review 2, with no effect on any number.** `snapshot` refuses an `--out` that already holds a
  `snapshot.json`; before this, a later pull on the same UTC date could replace the study snapshot. Snapshots are
  directories only. Without `--snapshot`, `faces` and `panos` load the first snapshot under `--out`, so a confirmation
  run names its snapshot and its own `--out` rather than silently getting the study's. Tests 21–23 pin the guards'
  wiring in the commands, the snapshot re-run and the discordant CI. `faces`, `panos`, `score` and `figures` re-run
  byte-identically.

## 6. Caveats

- **`present` is inferred**: an audited side with no expert NoSidewalk label. An auditor who missed a side makes a
  false `present`.
- **Partial faces count as absent** in the primary truth (Jon's rule), and Seattle's SDOT truth counted them present;
  this alone separates the primary and full-face readings.
- **Truth was made on the same Mapillary imagery** that the Mapillary arm scores, which may favour that arm; GSV is
  14 months older than the truth's imagery.
- **Mixed frame for Mapillary**: raw GPS positions with SfM compass headings.
- **Candidates are run panos only.** Project Sidewalk holds 221 Mapillary panos not in the run records (111 mid-block on
  study streets), and 209 expert NoSidewalk labels sit on 85 of them.
- **Camera height unchanged at 2.5 m** for a roof-rack GoPro Max; no Laurens-tuned band or height.
- **Small present class**: 68 faces on 43 streets, so specificity and the restated precision are weakly determined.
- **Street-level signal**: the side-blind street mean ranks faces as well as the face score; discordant-street
  AUC (18 streets) has a CI containing 0.5. Face-level side discrimination is not established here.
- **Audited streets only**: the population is the 110 study streets that experts had audited by T, not a random
  sample of Laurens' 159 eligible streets (C7).
- **Environment-bound arm**: the model loads with two parameters newly initialised under transformers 5.15.0, as it
  did for Seattle (C3). Results are for that environment.

## 7. Replication

Every step below is deterministic given its inputs; seeds `20261208` (split, bootstrap, gallery) and #201's constants.

```bash
# 1. Snapshot (2026-12-09T04:20Z). The pulled files are committed: snapshot_2026-12-09/pull/ holds db_query.sh (the
#    read-only SQL, run once on the production database host), its output db.txt.gz and pull.json. Rebuild a pull dir
#    and re-run (no network); every output file is byte-identical to snapshot_2026-12-09/:
S=docs/data/nosidewalk_laurens/snapshot_2026-12-09; P=<scratch>/pull; mkdir -p $P
cp $S/pull/db_query.sh $S/pull/pull.json $S/streets.geojson $P/
gzip -dc $S/pull/db.txt.gz > $P/db.txt; gzip -dc $S/raw_labels.csv.gz > $P/raw_labels.csv
python scripts/nosidewalk_laurens.py snapshot --pull-dir $P --cutoff 2026-12-09T04:20:00Z --out <scratch>/snap
#    db_query.sh is the record of the pull that ran, and snapshot.json embeds its text, so it stays as run. For a
#    LATER pull, harden it first: set -euo pipefail; send psql stderr to a separate file instead of 2>&1; run every
#    query in one psql session inside BEGIN ISOLATION LEVEL REPEATABLE READ, READ ONLY, so all tables share one
#    snapshot. The 2026-12-09 pull is unaffected: snapshot refuses a missing or empty section, the pull took 4 s,
#    no label or task falls after T, and the DB and CSV expert label sets agree. Write the later snapshot to its own
#    --out (snapshot refuses to overwrite one) and pass it to faces and panos with --snapshot and --out.
# 2. Truth and panos (run records are git-ignored; pass a checkout that has them)
python scripts/nosidewalk_laurens.py faces --mly-run-dir runs/laurens
python scripts/nosidewalk_laurens.py panos --mly-run-dir runs/laurens --gsv-run-dir runs/laurens_gsv
# 3. klone, W=/gscratch/scrubbed/$USER/nosidewalk-laurens-2026-12, code/ = this branch at 0923e42
sbatch -o $W/logs/%x-%j.out --export=ALL,W=$W,STEP=gsv scripts/nosidewalk_laurens_klone.sh
sbatch -o $W/logs/%x-%j.out --export=ALL,W=$W,STEP=mly,ENV_FILE=<.env> scripts/nosidewalk_laurens_klone.sh
sbatch -o $W/logs/%x-%j.out --dependency=afterok:<gsv>:<mly> --export=ALL,W=$W,STEP=segment --gpus=1 --mem=64G \
    scripts/nosidewalk_zeroshot_klone.sh
sbatch -o $W/logs/%x-%j.out --dependency=afterok:<segment> --export=ALL,W=$W,STEP=manifest scripts/nosidewalk_laurens_klone.sh
# 4. Bring back fetched_*.csv, bands_meta.json, view_bands.jsonl (gzip -n), input_manifest.json (gzip -n),
#    labels/segment_manifest.json (gzip -n) into docs/data/nosidewalk_laurens/, then (committed files only):
python scripts/nosidewalk_laurens.py score
python scripts/nosidewalk_laurens.py figures
```

Inputs and their sha256:

| Input | sha256 |
|---|---|
| `scripts/nosidewalk_zeroshot.py` at #201 `b90b8c1` (LF bytes; pinned in `score`) | `493bc85cb2f8acd44a920dbcf3b4ab821ac48a6f8ed2cad45c2606e1d7607feb` |
| `runs/laurens/results.raw.jsonl` (Mapillary run record, raw GPS) | `a7da290de5b0576cf5f54ab5bc1615a52fba766c47da3acb97e57c272860340a` |
| `runs/laurens_gsv/results.jsonl` (GSV run record) | `83f49aaecac1b37cf05f6687ac350694681832229f33107b42142437f43338e7` |
| rawLabels CSV as pulled | `1160cbf088f7a563ca3353eba1df8a179033f341dd2cbdabcc5503f50e46bc25` |
| streets GeoJSON as pulled | `3ee60e7e90495df5a4b50b03877f6846874dae9e3651be33897271fa86401cb3` |
| every snapshot file | `snapshot_2026-12-09/snapshot.json` `files_sha256` |
| every rendered view and label map (6,013 files) | `input_manifest.json.gz` (sha256 `ce1836ea…8ee4`) |
| per-pano normalised 4096×2048 pixels | `fetched_<source>.csv` `image_sha256` |

Model: `facebook/mask2former-swin-large-mapillary-vistas-semantic` @ `4772b6bf101d91f2534c106dc524d906aeb3c68a`,
torch 2.6.0, transformers 5.15.0, fp16, Quadro RTX 6000 (klone `ckpt-all`). View fetch: klone Python env with
streetlevel 0.12.10, numpy 2.2.6, Pillow 12.0.0. Score and figures: Python 3.12.13, numpy 2.5.1, matplotlib 3.11.2,
Pillow 12.3.0. Runtimes in section 3.

**Archive (2026-12-09).** klone's scrubbed work dir purges after 21 days, so its outputs are on the lab share at
`/projects/makeabilitylab/RampNet/archives/nosidewalk_laurens_208/`: `nosidewalk_laurens_208.tar` (652.8 MB, sha256
`43578f578bbb7a48caa09721214f830a1fce4e780d6a4355cb10c1c47159e752`, in `nosidewalk_laurens_208.tar.sha256`), a README,
`files.list` and `SHA256SUMS` (4,499 files). The tar holds the work dir and logs: `views/gsv/` (1,480 JPEGs),
`labels/` (3,006 PNG label maps + `segment_manifest.json`) and the `fetched_*.jsonl` logs. **`views/mly/` is left
out on purpose:** the Mapillary views rebuild byte-exactly from the archived source panos (10 of 10 `image_sha256`
matched), while the GSV views do not, because they were fetched at Google's zoom 3 (4096×2048) and the archives hold
zoom 5. Verify with `sha256sum -c nosidewalk_laurens_208.tar.sha256`, then after `tar -xf`, `sha256sum -c SHA256SUMS`;
per-view sha256 are also in `input_manifest.json.gz`.

## 8. Where each number lives

All paths under `docs/data/nosidewalk_laurens/` unless noted.

| Number | File and key |
|---|---|
| Snapshot counts, DB vs CSV cross-check | `snapshot_2026-12-09/label_counts.json`, `snapshot.json` `row_counts`; raw DB output `snapshot_2026-12-09/pull/db.txt.gz` |
| Study streets, truth, tier, sensitivity and pattern counts, side alignment, split | `faces_summary.json`; per face `faces.csv` |
| Street eligibility and audit status | `streets_status.csv` |
| Pano counts, run-record hashes, heading diagnostic, PS pano diagnostic | `panos_summary.json` |
| Fetch results, live-heading checks | `views_summary.json`, `fetched_<source>.csv` |
| Every primary, secondary and control metric with CI | `metrics.json` `populations.<all\|test>.point` / `.ci95`, keys `<truth>\|<source>\|<metric>`, `<truth>\|paired\|…`, `coverage\|…`, `control\|…` |
| Mapillary at Seattle's Mapillary tau | same, `<truth>\|mly@mlytau\|<metric>` |
| Refit taus and their test-street metrics | `metrics.json` `frozen_taus`, `populations.all.refit_on_test_streets` |
| Readings R1–R3 | `metrics.json` `readings.<all\|test>.<truth\|truth_full>` |
| Discordant streets (AUC with CI), score distributions, variants, slices | `metrics.json` `descriptive` |
| Misses at the Seattle tau by tier (takeaway 3) | `face_scores.csv`: absent faces with `score_<source>` > tau, by `tier` |
| Per-face scores (every variant, controls) | `face_scores.csv` |
| Error list | `gallery.csv` |
| Model, revision, GPU | `bands_meta.json`, `segment_manifest.json.gz` |
| Segmentation environment, Laurens vs #201's Seattle (C3) | `segment_manifest.json.gz`, `klone_logs/nszs-43953739.out`, `seattle_201_segment_env.txt` |
| Figures and their hashes | `docs/figures/nosidewalk-laurens/`, `figures_manifest.json` |
