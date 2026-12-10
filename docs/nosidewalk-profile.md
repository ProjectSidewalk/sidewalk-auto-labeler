# NoSidewalk along the street on Laurens, IA: low-tail face statistics and within-face stretches

Issue #212. Code: `scripts/nosidewalk_profile.py`; small data: `docs/data/nosidewalk_profile/`; figures:
`docs/figures/nosidewalk-profile/`. Builds on the Laurens step-zero study (#208, `docs/nosidewalk-laurens.md`,
`scripts/nosidewalk_laurens.py`), whose code and committed data are used unchanged. Written by Claude Opus 5.5
(`claude-opus-5-5`) from the plan agreed on the issue (plan by Fable 5.2, adversarial review by Opus 5.5).

**Status: stage 1 (pre-registration and dev analysis).** No test split of any study has been read by this code. Stage
2, the test read, waits for Jon's decision A (section 8).

## 1. Pre-registration (written 2026-12-09 UTC, before any test-split band score was read)

This section, `scripts/nosidewalk_profile.py` (the complete scoring code, `score` included),
`docs/data/nosidewalk_profile/stretches.csv`, `dev.json` and `prereg.json` are committed and pushed together, before
`score` runs on real data. `prereg.json` holds the sha256 of every input and of the script; `score` refuses if any
differs, if the script, `prereg.json` or `stretches.csv` has uncommitted changes, without `--read-test face|all`,
and on a second read of the same kind.

### 1.1 What the committed data allows

`docs/data/nosidewalk_laurens/view_bands.jsonl.gz` holds one `all` / `near` / `far` class histogram per view and
no along-street bins, and #208's arm rendered at most 5 panos per street. So a side has about five samples, not one
per metre. At sidewalk distance (3–8 m lateral) one view sees at most ±7.75 m along the street (median 3.0 m);
neighbouring views are a median 16.6 m (Mapillary) and 10.4 m (GSV) apart, so the views put a median 60% and 57% of
a side within reach. This can test whether views beside expert labels show less walkway than other views of the same
side, and whether an "any stretch absent" face statistic ranks faces better than q75. It cannot say where a sidewalk
ends; a per-metre profile needs new compute (decision B).

### 1.2 Unit, score and ids

A **stretch** is one observed view (pano × side) at its pano's station along the street; there is no resampling to a
metre grid. Its score is the view's walkway share in the `all` band, #201's arm unchanged and pinned (the `nl.check_pin`
guard). A view is observed when at least 50% of its band is unoccluded (#201's rule); unobserved views are dropped, and
a view with no band record refuses. Ids are city-scoped and asserted unique: stretches `laurens:<view_id>`, labels
`laurens:<label_id>`, faces `laurens:<edge>:<side>`.

### 1.3 Stretch truth (provisional, decision C)

`d` = distance along the street from the view's station to the nearest own-side expert label foot (the label's
position projected on the street centerline, clamped to its ends; the stored side is kept). An **anchor** is the foot
of an opposite-side label tagged "other side has a sidewalk". Rules apply in order:

| Face truth | Condition | Stretch truth (class) |
|---|---|---|
| unknown | any | excluded (`unknown_face`) |
| present | any | present (`face`) |
| absent | d ≤ 10 m and an anchor within 10 m | excluded (`label_conflict`) |
| absent | d ≤ 10 m | absent |
| absent | 10 < d ≤ 20 m | excluded (`edge`, or `edge_anchor` when an anchor is within 10 m) |
| absent | d > 20 m, a sideless label on the street within 20 m | excluded (`sideless`) |
| absent | d > 20 m, an own label tagged "street has no sidewalks" | excluded (`tag`, or `tag_conflict` when an anchor is within 10 m) |
| absent | d > 20 m, an anchor within 10 m | present (`anchor`) |
| absent | d > 20 m, otherwise | present (`bounded` if the nearest own label is tagged "ends abruptly", else `loose`) |

- **Why 10 and 20 m (provisional):** consecutive labels on the 83 full absent faces are a median 9.1 m apart (q90
  16.9 m, q95 20.4 m) (`stretches_summary.json`, `labels.consecutive_gap_m`).
- **Sideless labels:** the 8 unknown faces stay out. #213's side rule is not wired in; an optional `--sides` input
  could later give sideless labels a side as a dated sensitivity, never the primary.
- **Pre-registered sensitivity truths** (columns of `stretches.csv`): `truth_dist` (distance only: d ≤ 10 absent,
  d > 20 present, no anchors, tags or sideless rule); `truth_r7_15` and `truth_r15_30` (the same rules at radii
  7.5/15 and 15/30 m); `truth_tag_absent` (the `tag` class counts as absent); `truth_edge_anchor_present`
  (`edge_anchor` counts as present). The `near` half-band as the score is the sixth sensitivity.

Rendered views under this rule (truth and geometry only, `stretches_summary.json` `class_counts`):

| | Mapillary dev | Mapillary test | GSV dev | GSV test |
|---|---|---|---|---|
| absent | 126 | 344 | 124 | 344 |
| present: face / anchor / bounded / loose | 104 / 2 / 10 / 14 | 222 / 9 / 36 / 6 | 105 / 3 / 8 / 16 | 232 / 8 / 35 / 7 |
| excluded: label conflict / tag conflict / edge / edge with anchor | 9 / 5 / 18 / 5 | 13 / 10 / 31 / 3 | 6 / 4 / 21 / 3 | 8 / 7 / 29 / 7 |
| excluded: sideless / tag / unknown face | 4 / 11 / 10 | 23 / 15 / 30 | 8 / 10 / 10 | 21 / 8 / 30 |
| absent faces with both classes, all present classes (streets) | 13 (11) | 18 (16) | 8 (8) | 15 (15) |
| the same, `anchor` + `bounded` only (streets) | 6 (6) | 15 (13) | 3 (3) | 12 (12) |

### 1.4 Data split

#208's split, as committed: 33 dev and 77 test streets; discordant streets (one side absent, one present) 5 dev and
13 test. `dev` reads band scores of the Laurens dev streets and Seattle's dev split only, and refuses a test-split
row before any band is loaded (`require_split`, `load_band_subset` parses only the wanted view ids).

### 1.5 Face-level test (read `face`): the one registered test with power

- **Face set:** known truth (absent or present) and at least 2 observed views; the same set for every statistic.
- **Candidates, in tie-break order:** `q75` (#201's pool), `min`, `min2` (second lowest), `run2` (minimum over
  station-adjacent pairs of the pair's maximum).
- **Selection rule:** per source, the highest Laurens dev AUC among candidates that are not below q75 on Seattle's dev
  split (#201's weights). Selection uses all dev faces, because 5 dev discordant streets are too few.
- **Selected (by `dev`, `prereg.json` `selected`):** GSV **`min2`**. Mapillary keeps **`q75`** ("no change selected");
  its low-tail statistics are reported descriptively.
- **Registered comparison (GSV):** discordant-street AUC of `min2` minus `q75` on the 13 test discordant streets,
  paired street bootstrap over those streets (2,000 reps, seed 20261208), as #208's discordant CI.
- **Baseline:** `q75` 0.639 [0.414, 0.817] on those 13 streets; 0.59 on all 18 (#208). Only a gain of roughly +0.2
  or more is detectable.
- **Reading:** "beats the baseline" if the CI is above 0, "below the baseline" if under 0, else "undetermined at 13
  streets".
- **Reported beside it, on the same faces, so nothing regresses silently:** overall AUC (baseline 0.853),
  partial-vs-present AUC (0.748), full-face tier AUC (0.918); recall and specificity at the Seattle GSV tau
  (0.030465, used for both sources, as in #208) and at the dev-refit tau (`prereg.json` `refit_tau`, frozen); `min`
  and `run2`, descriptive.
- **Seattle:** `q75`, `min`, `min2` and `run2` on Seattle's test split, descriptive. That split is not fresh: #201
  already scored it with q75.
- **Attribution:** `run2` beside `min2`, and beside `run2` with station order shuffled within each face (200 seeded
  shuffles). `min` and `min2` ignore position, so a gain from them is a pooling effect.

### 1.6 Stretch level (read `all`): defined now, recommended held for a finer profile

- **T1, registered and labelled underpowered.** The pooled within-face rate at which an absent stretch scores below a
  present one (ties ½), over every within-face pair on absent faces with both classes.
  - Null: scores shuffled within each face (2,000 seeded permutations); one-sided p = P(null ≥ observed), add-one.
  - CI: street bootstrap (2,000 reps, seed 20261208).
  - Tiers: all present classes on absent faces (`anchor`, `bounded`, `loose`); `anchor` + `bounded` only.
  - Power: about ±0.19 (Mapillary, 18 faces) and ±0.15 (GSV, 15 faces), so only a rate near 0.70 or higher is
    detectable.
- **Descriptive, no reading:** stretch-level AUC of the view's own share beside its face's q75 and the street mean.
- **Sensitivities:** the five truth columns of 1.3 and the `near` half-band as the score.
- **If `all` is ever read at five views per side,** a later finer profile is confirmable only on the confirmation set.

### 1.7 Guards, amendments, confirmation set

- `score` refuses without `--read-test`, without a matching `prereg.json`, with uncommitted changes to the script,
  `prereg.json` or `stretches.csv`, and on a second read of the same kind (`score_face.json`, `score_all.json`).
  `--read-test face` writes no stretch-level test output; `--read-test all` writes the stretch level, plus the face
  level if it has not been read.
- Amendments are dated and numbered. The affected number is marked exploratory wherever it is quoted, and work
  continues.
- The confirmation set is the streets expert-complete in a later snapshot and not in this one, scored once with
  `score --read-test <kind> --confirm <dir>` under `prereg.json` (`<dir>` holds that snapshot's `faces.csv` and its
  `stretches.csv`). Of the 49 eligible streets not yet in the study, the committed bands already cover all 49 on
  Mapillary and 46 on GSV.
