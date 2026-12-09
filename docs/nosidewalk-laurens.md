# NoSidewalk step zero on Laurens, IA: the #201 arm against expert labels (Mapillary + GSV)

Issue #208. Code: `scripts/nosidewalk_laurens.py` (+ `scripts/nosidewalk_laurens_klone.sh`); small data:
`docs/data/nosidewalk_laurens/`; figures: `docs/figures/nosidewalk-laurens/`. Written by Claude Opus 5.5
(`claude-opus-5-5`) from the plan agreed on the issue (plan by Fable 5.2, adversarial review by Opus 5.5).

**Status: pre-registered, not yet scored.** Results, Key takeaways, Replication and "Where each number lives" are
added after scoring, below the pre-registration, which is not edited after its commit except by dated amendments.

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
