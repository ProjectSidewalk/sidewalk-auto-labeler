# NoSidewalk along the street on Laurens, IA: low-tail face statistics and within-face stretches

Issue #212. Code: `scripts/nosidewalk_profile.py`; small data: `docs/data/nosidewalk_profile/`; figures:
`docs/figures/nosidewalk-profile/`. Builds on the Laurens step-zero study (issue #208, PR #209; `docs/nosidewalk-laurens.md`,
`scripts/nosidewalk_laurens.py`), whose code and committed data are used unchanged. Written by Claude Opus 5.5
(`claude-opus-5-5`) from the plan agreed on the issue (plan by Fable 5.2, adversarial review by Opus 5.5).

**Status, 2026-12-11: the face-level test has been read (`score --read-test face`, decision A: read `face`, hold
`all`); section 2a.** The stretch-level read (`all`) is held for a finer profile (decision B). What follows in this
paragraph is the stage-1 status as written before that read.

**Stage-1 status (pre-registration and dev analysis).** No test-split band score of any study has been read by this
code, and no new test number exists. The one test-split read is `baseline`, which recomputes section 1.5's q75
baselines from #208's already published face scores (no band; `baseline_208.json`). Stage
2, the test read, waits for Jon's decision A (section 7). The pre-registration (section 1), the complete scoring code,
`stretches.csv`, `dev.json` and `prereg.json` were first committed and pushed together as **`24b1279`**. Amendment 1
(section 8, 2026-12-10, before any test read, in response to review 1) changed the guards and re-stamped `prereg.json`
in **`ab71ab3`**. Amendment 2 (2026-12-10, before any test read, in response to review 2) tightened the guards, moved
that baseline out of `dev`, and re-stamped `prereg.json` in **`dfae2e2`**. Through both, the analysis, the selection and
every stage-1 dev number are unchanged.

> **Key takeaways from the face read (test split, 2026-12-11; section 2a)**
>
> 1. **Registered test: undetermined at 13 streets.** On GSV's 13 test discordant streets, `min2` minus `q75` is
>    +0.059 [-0.113, +0.213] (`min2` 0.698 vs `q75` 0.639). As registered, only a gain of about +0.2 was detectable.
>    `score_face.json` `face.gsv.registered`.
> 2. **Reported beside it, not registered: the low-tail pool fixes most of the partial-side miss on both sources.**
>    GSV overall AUC 0.853 to 0.933 (paired +0.080 [+0.034, +0.132]), partial-vs-present 0.748 to 0.869, recall at
>    the Seattle tau 0.49 to 0.75 at unchanged specificity 0.979. Mapillary `min2` (not selected; dev chose q75)
>    goes 0.801 to 0.896 overall (+0.094 [+0.039, +0.152]) and recall 0.43 to 0.85, but specificity falls from 1.000
>    to 0.894, as dev warned. `score_face.json` `face.<src>.point` / `ci95`.
> 3. **Attribution: the gain is mostly pooling, not order.** GSV `run2` (0.917) is just above the 95% range of its
>    station-shuffled version (0.871 to 0.916; mean 0.894), so neighbouring-view order may add a little (about 0.02).
>    Mapillary `run2` (0.865) is inside its range (0.819 to 0.878), and `min2`, which ignores order, scores higher
>    than `run2` on GSV. `face.<src>.run2_shuffled`. (Corrected 2026-12-24: this said GSV was inside the range.)
> 4. **Seattle test (descriptive, not fresh):** GSV `min2` 0.967 [0.949, 0.981] vs `q75` 0.947; Mapillary `min2`
>    0.774 vs `q75` 0.788. `seattle_test_descriptive`.

> **Key takeaways (stage 1: geometry and dev streets only; written before the test read)**
>
> 1. **Geometry: the committed views sample a side, they do not profile it.** One view sees at most ±7.75 m along
>    the street at sidewalk distance, and a side's views reach a median 60% (Mapillary) and 57% (GSV) of its length.
>    Figure `view_reach`; `view_reach.csv`, column `share_within_reach`; `stretches_summary.json` `reach`.
> 2. **Dev: on GSV, the second-lowest view (`min2`) ranks Laurens dev faces better than q75**, 0.893 vs 0.797, a
>    paired gain of +0.096 [0.030, 0.181], and stays at or above q75 on Seattle's dev split (0.981 vs 0.953), so the
>    selection rule picked it. `min` scores higher on Laurens dev (0.927) but falls below q75 on Seattle dev (0.914), so
>    it was not eligible. Figure `dev_face_pooling`; `dev_face_pooling.csv`, column `auc`; `dev.json` `selection.gsv`.
> 3. **Dev: on Mapillary, q75 stays the best face statistic** (0.869; `min2` 0.773, `min` 0.724): 20 of 103 views of
>    dev present faces score at or below the Seattle tau, so a low-tail statistic calls present faces absent. Mapillary
>    keeps q75 ("no change selected"). Figure `dev_face_pooling`; `dev_face_pooling.csv`, column `auc`; `dev.json`
>    `laurens_dev.mly.present_face_views_at_or_below_seattle_tau`.
> 4. **Dev: views beside expert labels do not visibly show less walkway than other views of the same side**, at this
>    n. The pooled within-face rate is 0.58 [0.34, 0.78] on 13 Mapillary faces (permutation p = 0.23) and 0.48
>    [0.31, 0.67] on 8 GSV faces (p = 0.60). On the test split 18 and 15 faces carry both classes, so T1 can detect
>    only a rate near 0.70 or higher. Figure `dev_within_face`; `dev_within_face.csv`, rows `POOLED`, column
>    `face_rate`; `stretches_summary.json` `faces_with_both_classes`.

## 1. Pre-registration (written 2026-12-09 PT / 2026-12-10 UTC, before any test-split band score was read)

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
    detectable. (Amendment 1: review 1's class-size simulation gives ±0.17 / ±0.16 for all classes and ±0.19 / ±0.20
    for the strict tier; 18 and 15 count rendered views, so they are upper bounds before the observed filter.)
- **Descriptive, no reading:** stretch-level AUC of the view's own share beside its face's q75 and the street mean.
- **Sensitivities:** the five truth columns of 1.3 and the `near` half-band as the score.
- **If `all` is ever read at five views per side,** a later finer profile is confirmable only on the confirmation set.

### 1.7 Guards, amendments, confirmation set

- `score` refuses without `--read-test`, without a matching `prereg.json`, with uncommitted changes to the script,
  `prereg.json` or `stretches.csv`, and on a second read of the same kind (`score_face.json`, `score_all.json`).
  (Amendment 1: "uncommitted" now includes untracked and git-ignored files, so a read from a directory under `runs/`
  refuses; a `--confirm` directory's `faces.csv` and `stretches.csv` must be committed too, and their hashes are
  stamped into the read. `dev` refuses to re-stamp `prereg.json` once a `score_*.json` exists unless
  `--amend "<reason>"` is given, which appends a dated entry to `prereg.json` `amendments`. Figure code lives in
  `scripts/nosidewalk_profile_figures.py`, outside the hash-pinned script, so a stage-2 figure leaves the
  pre-registration valid. A discordant CI is computed only with at least 10 streets, as in #208. Amendment 2:
  `dev` needs `--amend` for any re-stamp that changes `prereg.json`, before or after a read, and none for an
  identical one; paths are resolved before the guard; a file whose bytes differ from HEAD's blob refuses even if
  git is told to ignore the change.)
  Known gap (closing check of PR #216, finding C1; the hash-pinned script is unchanged): these rules cover an existing
  `prereg.json`. If the file is missing, `dev` writes a new one without `--amend`, even beside a `score_*.json`, and
  the amendment list starts empty. `score` still refuses until that file is committed, so the loss shows in git.
  Never delete `prereg.json`; restore it from git.
  `--read-test face` writes no stretch-level test output; `--read-test all` writes the stretch level, plus the face
  level if it has not been read.
- Amendments are dated and numbered. The affected number is marked exploratory wherever it is quoted, and work
  continues.
- The confirmation set is the streets expert-complete in a later snapshot and not in this one, scored once with
  `score --read-test <kind> --confirm <dir>` under `prereg.json` (`<dir>` holds that snapshot's `faces.csv` and its
  `stretches.csv`). Of the 49 eligible streets not yet in the study, the committed bands already cover all 49 on
  Mapillary and 46 on GSV.

## 2. What was seen (dev reads, and what was known before the plan was fixed)

Everything in this section is a dev or geometry number from `docs/data/nosidewalk_profile/dev.json` and
`stretches_summary.json`. The plan recorded expectations from its scratch scripts; `dev` recomputes each under the
final rule, and where they differ the code of record wins and both are listed.

| | Mapillary: plan / code | GSV: plan / code |
|---|---|---|
| Laurens dev face AUC, q75 / min / min2 / run2 (64 Mapillary faces on 33 streets, 62 GSV faces on 32) | 0.869 / 0.724 / 0.773 / 0.769, same | 0.797 / 0.927 / 0.893 / 0.873, same |
| Seattle dev weighted face AUC, same order (24 and 89 faces) | 0.806 / 0.681 / 0.775 / 0.835, same | 0.953 / 0.914 / 0.981 / 0.956, same |
| Selected | q75, same | min2, same |
| Selected minus q75 on Laurens dev, paired street bootstrap | none | +0.096 [0.030, 0.181], same |
| Present-face views at or below the Seattle GSV tau | 20 of 103, same | 3 of 104, same |
| Mean per-face within-face rate (faces) | plan 0.577 (14), first-draft truth rule; code 0.545 (13), final rule | 0.484 (8), same |
| Pooled within-face rate T1, all present classes [street-bootstrap CI], p | code 0.579 [0.343, 0.778], p = 0.23 | code 0.481 [0.308, 0.667], p = 0.60 |
| T1, `anchor` + `bounded` only | code 0.588 (6 faces), p = 0.36 | code 0.444 (3 faces), p = 0.68 |
| Within-face lateral SD of label feet, median | plan 1.31 m; code 1.30 m (ddof 1, 135 faces with ≥ 2 sided labels) | (one number for both) |

Stretch truth counts on both splits match the plan's table exactly (section 1.3).

**Also seen on dev (descriptive):**

- **Full-face tier and partial faces on Laurens dev.** GSV `min2` vs `q75`: full-face tier AUC 0.927 vs 0.834,
  partial-vs-present 0.857 vs 0.757. Mapillary `min2` vs `q75`: 0.822 vs 0.884, 0.717 vs 0.852
  (`dev.json` `laurens_dev.<src>.point`, keys `full_auc|<stat>`, `partial_auc|<stat>`).
- **The 5 dev discordant streets.** GSV q75 0.48, `min2` 0.84; Mapillary q75 0.64, `min2` 0.60
  (`disc_auc|<stat>`). Five streets: no reading.
- **At the Seattle tau on Laurens dev.** GSV `min2` recall 0.683, specificity 0.952; q75 0.341 and 1.000. Mapillary
  `min2` 0.791 and 0.714; q75 0.488 and 0.952 (`recall@seattle|<stat>`, `specificity@seattle|<stat>`).
- **Stretch-level AUC, view's own share beside its face's q75 and the street mean.** Mapillary 0.797 / 0.879 / 0.894
  (254 stretches), GSV 0.858 / 0.880 / 0.910 (255) (`laurens_dev.<src>.stretch.stretch_auc`). On dev the face and
  street pools rank stretches better than the view itself.
- **Sensitivities on dev** (`laurens_dev.<src>.stretch.sensitivity`): every pooled rate lies between 0.38 and 0.70 on
  6 to 18 faces; the distance-only truth on Mapillary reads 0.667 on 18 faces (p = 0.021). Dev only, no reading.

**Consistency checks.** q75 recomputed here equals #208's committed face score on all 126 dev faces within that
file's 6-decimal rounding (largest unrounded difference 5e-7; `check_q75_equals_208_face_score`). On Seattle's dev split it agrees with #201's committed score to within 5e-6
(the committed file's rounding), and no dev view lacks a band record (`seattle_dev.<src>`).

**Known before the face-level test was designed.** While planning, the test split was read for truth and geometry
only, plus #208's already published face scores. Those show q75 putting the absent side lower on 7 (Mapillary) and 8
(GSV) of the 13 test discordant streets, and the baseline of the registered comparison, 0.639 [0.414, 0.817], comes
from them. Band shares were read only on Laurens dev streets and on Seattle's dev split.

## 2a. Stage 2: the face read (2026-12-11)

Run once, by Claude Opus 5.5 (`claude-opus-5-5`), on Jon's decision A ("read `face`, hold `all`"), as
`python scripts/nosidewalk_profile.py score --read-test face` at `426169c`, 2026-12-11T18:08:32Z
(`score_face.json`: `git_head`, `read_at_utc`, `prereg_sha256` `d4b1dc34...`, `script_sha256` `d6086cdb...`). No
code, truth, threshold or selection changed between the pre-registration and this read.

**Registered comparison (section 1.5), GSV, 13 test discordant streets (26 faces):** `min2` 0.698 [0.467, 0.876]
vs `q75` 0.639 [0.414, 0.817]; difference +0.059 [-0.113, +0.213]. **Reading: "undetermined at 13 streets."**
The q75 baseline reproduces `baseline_208.json` (0.639). Mapillary: "no change selected" (q75 kept); its `min2`
minus `q75` there is +0.157 [-0.036, +0.355], descriptive.

**Reported beside it on the same 144 GSV / Mapillary test faces** (60 full absent, 37 partial absent, 47 present
on GSV; point [95% street-bootstrap CI]):

| | GSV `q75` | GSV `min2` (selected) | Mapillary `q75` (selected) | Mapillary `min2` |
|---|---|---|---|---|
| overall AUC | 0.853 [0.789, 0.909] | **0.933** [0.893, 0.965] | 0.801 [0.725, 0.875] | 0.896 [0.842, 0.940] |
| paired gain over q75 | | +0.080 [+0.034, +0.132] | | +0.094 [+0.039, +0.152] |
| partial-vs-present AUC | 0.748 | 0.869 | 0.694 | 0.809 |
| full-tier AUC | 0.918 | 0.973 | 0.874 | 0.955 |
| recall at Seattle tau | 0.495 | 0.753 | 0.426 | 0.851 |
| specificity at Seattle tau | 0.979 | 0.979 | 1.000 | 0.894 |

The registered comparison asked whether a low-tail pool resolves *sides* on one-sided streets, and at 13 streets it
cannot say. The beside-it rows answer a different question, whether it finds partial absent sides without calling
present ones absent, and there it helps on both sources: on GSV at no specificity cost, on Mapillary at about 10
points of specificity. None of these rows is a registered test; they are what section 1.5 required be reported so
that nothing regresses silently, and nothing did on GSV.

**Attribution.** GSV `run2` 0.917, against 0.894 [0.871, 0.916] for `run2` with station order shuffled within each
face (200 shuffles; brackets are the central 95%): just above the shuffled range, so adjacency may add a little
(about 0.02) beyond pooling. Mapillary: 0.865 against 0.848 [0.819, 0.878], inside it. `min` and
`min2` ignore position.

**Seattle test split (descriptive; #201 already scored it with q75):** weighted AUC GSV `q75` 0.947, `min2` 0.967
[0.949, 0.981]; Mapillary `q75` 0.788, `min2` 0.774.

**Not read:** the stretch level (`score --read-test all`, T1) stays held for decision B's finer profile.

## 3. Figures (stage 1)

Each figure is regenerated from committed files by `figures`, as PNG (200 dpi) and SVG, with the plotted data beside it
as `<name>.csv`; `figures_manifest.json` holds their sha256 and the alt text below.

![Two panels. Left: bar histogram of where the band samples fall along the street at 3 to 8 m from the camera; they span about plus or minus 7.75 m, most within 3 m. Right: cumulative share of study faces against the share of a face within that reach of one of its views; the median is about 0.6 for Mapillary and 0.57 for GSV.](figures/nosidewalk-profile/view_reach.png)

**`view_reach`: how much of a side do the views see at sidewalk distance?** Geometry only.

![Dot-and-interval chart, two panels: Laurens dev streets and Seattle dev split. For each face statistic (q75, min, min2, run2) and source, the face AUC with its 95% street-bootstrap interval. On Laurens dev, GSV min and min2 sit above q75 and Mapillary q75 is highest; on Seattle dev, GSV min falls below q75.](figures/nosidewalk-profile/dev_face_pooling.png)

**`dev_face_pooling`: on dev, does an any-stretch-absent statistic rank faces better than q75?** Laurens dev (unweighted)
and Seattle dev (#201's weights) side by side.

![Per-face dots and pooled estimate, one panel per source and two tiers of present stretches. Each dot is a dev face; the pooled within-face rate with its street-bootstrap interval sits over a gray band showing the 95% range of the within-face permutation null; 0.5 is marked. Both sources overlap the null.](figures/nosidewalk-profile/dev_within_face.png)

**`dev_within_face`: on dev, do views beside labels show less walkway than other views of the same side?**

![Six small panels, one per seeded dev partial face that has both an absent and a present stretch on at least one source. Each plots the walkway share of every view against its station along the street, coloured by stretch truth (absent, present, excluded) with circles for Mapillary and squares for GSV; triangles along the bottom mark own expert label feet and opposite-side anchors.](figures/nosidewalk-profile/profile_examples.png)

**`profile_examples`: what the five-view profile of a partial face looks like.** A seeded gallery (seed 20261208) of
6 of the 8 dev partial faces that carry both stretch classes on at least one source.

Stage 2 adds `face_reread`, and `within_face` if `all` is read.

## 4. Caveats

- **Label-foot error.** A stretch's truth rests on where an expert's label lands on the street. The random part is
  bounded at about 2–3 m along the street: feet scatter laterally with a median SD of 1.30 m within a face. A
  systematic range bias is unmeasured, and this repo documents one for far labels (#192: PS places far labels short).
  The 10 m and 20 m radii absorb a few metres; a bias of 5 m or more would move stretches across them.
- **Five views cannot locate an end.** A stretch is one view, a side has about five, and they reach about 60% of it
  (takeaway 1). This study asks whether those views carry within-face signal; it cannot say where a sidewalk starts or
  stops.
- **Dev is small.** 33 streets, 5 of them discordant, so selection used all dev faces; every dev interval is wide.
- **Seattle's test split is not fresh.** #201 already scored it with q75; its `min`/`min2` numbers are descriptive.
- **Truth is provisional** (decision C): the radii and the `loose` class. The registered face-level test does not use
  stretch truth, so decision C does not touch it.
- **Observed views only.** `min`, `min2` and `run2` use a face's observed views; `run2`'s adjacency is between
  consecutive observed views, so an unobserved view between two low ones does not break a run.
- **`min2` on a two-view face is its maximum.** A face with exactly 2 observed views gets `min2` = the larger share;
  most study faces have 5 views (`stretches.csv` `n_face_views`).

## 5. Replication

```bash
# From a checkout of this branch; every input is committed, nothing touches the network.
python scripts/nosidewalk_profile.py stretches   # ~1 s: stretches.csv, label_feet.csv, view_reach.csv,
                                                 #       reach_footprint.csv, stretches_summary.json
python scripts/nosidewalk_profile.py dev         # ~25 s: dev.json, dev_views.csv, dev_faces.csv, prereg.json
                                                 #   (refuses if prereg.json would change: see below)
python scripts/nosidewalk_profile.py baseline    # ~1 s: baseline_208.json, from #208's published face scores
python scripts/nosidewalk_profile.py figures     # ~4 s: docs/figures/nosidewalk-profile/ (code in
                                                 #   scripts/nosidewalk_profile_figures.py)
pytest tests/test_nosidewalk_profile.py          # 49 tests, synthetic rows and a throwaway git repo only
# stage 2 only, after Jon's decision A; each refuses a second run:
python scripts/nosidewalk_profile.py score --read-test face   # -> score_face.json
python scripts/nosidewalk_profile.py score --read-test all    # -> score_all.json (+ score_face.json if unread)
# any re-stamp that changes prereg.json is an amendment, recorded in it:
python scripts/nosidewalk_profile.py dev --amend "<reason>"
# confirmation set, once (a later snapshot's faces.csv from nosidewalk_laurens.py faces --out $C, committed):
python scripts/nosidewalk_profile.py stretches --snapshot <later snapshot dir> --faces $C/faces.csv --out $C
python scripts/nosidewalk_profile.py score --read-test face --confirm $C   # -> $C/score_confirm_face.json
```

- **Environment.** Python 3.12.13, numpy 2.5.1, matplotlib 3.11.2 (the `sidewalk-auto-labeler` conda env, Windows).
  Runtimes above are on the Windows desktop, one process.
- **Seeds.** 20261208 for every bootstrap (2,000 street reps), permutation null (2,000) and run2 shuffle (200), and
  for the figure gallery and jitter.
- **Inputs.** `prereg.json` `inputs_sha256` holds the sha256 of all 23 inputs (LF-normalised for text, raw bytes for
  `.gz`) and `script_sha256` that of this script (`d6086cdbd69e…` since amendment 2; `46a6ffe6615a…` at amendment 1, `ae713d195c64…` at `24b1279`). The main ones: `faces.csv` `50539b878970…`,
  `view_bands.jsonl.gz` (Laurens) `b2dfaa0825d5…`, `views_mly.csv` `8dc0e6a632a4…`, `views_gsv.csv` `b9cd35bca270…`,
  `raw_labels.csv.gz` `beabc2291e61…`, `streets.geojson` `3ee60e7e9049…`, Seattle `face_scores.csv` `b559a7abc96e…`
  and `view_bands.jsonl.gz` `5617eca73344…`, `nosidewalk_zeroshot.py` `493bc85cb2f8…` (#201's pin).
- **Committed vs regenerated.** Committed: everything in `docs/data/nosidewalk_profile/` and
  `docs/figures/nosidewalk-profile/`. All of it regenerates byte for byte in place from the commands above (from an empty
  directory `prereg.json` lacks its two amendments; see 1.7) (the figures were run
  twice and `figures_manifest.json` compared identical). Nothing is fetched or kept outside the repo.

## 6. Where each number lives

| Number | File | Key / column |
|---|---|---|
| Stretch truth per view | `docs/data/nosidewalk_profile/stretches.csv` | `truth`, `klass`, `truth_*` sensitivities, `d_own_m`, `nearest_label_uid` |
| Class counts, faces with both classes | `stretches_summary.json` | `class_counts`, `faces_with_both_classes` |
| Label spacing, lateral SD | `stretches_summary.json` | `labels.consecutive_gap_m`, `labels.lateral_sd_m` |
| Reach of one view, of a side's views | `stretches_summary.json`, `view_reach.csv` | `reach`; `share_within_reach` |
| Label feet and anchors (figure input) | `label_feet.csv` | `kind`, `s_m` |
| Laurens dev face AUC, CIs, recall, specificity | `dev.json` | `laurens_dev.<src>.point` / `.ci95`, keys `auc|<stat>`, `disc_auc|<stat>`, `full_auc|<stat>`, `partial_auc|<stat>`, `recall@seattle|<stat>`, `auc_minus_q75|<stat>` |
| Dev-refit taus (frozen for stage 2) | `dev.json`, `prereg.json` | `laurens_dev.<src>.refit_tau`; `refit_tau` |
| Seattle dev weighted AUC | `dev.json` | `seattle_dev.<src>.weighted_auc` / `_ci95` |
| Selection | `dev.json`, `prereg.json` | `selection.<src>`; `selected` |
| Dev within-face T1, stretch AUC, sensitivities | `dev.json` | `laurens_dev.<src>.stretch.within_face.<tier>`, `.stretch_auc`, `.sensitivity` |
| Per-view dev shares, per-face dev statistics | `dev_views.csv`, `dev_faces.csv` | `share`, `share_near`; `q75`, `min`, `min2`, `run2` |
| Input and script hashes | `prereg.json` | `inputs_sha256`, `script_sha256` |
| Figure data | `docs/figures/nosidewalk-profile/<name>.csv` | one per figure |
| Baselines of the registered comparison (q75 discordant AUC 0.639 [0.414, 0.817] on 13 test streets, absent side lower on 7 / 8 of 13, test overall 0.853, partial-vs-present 0.748, full tier 0.918) | `baseline_208.json` (from `baseline`) | `<src>`: from #208's published test-split face scores (`docs/data/nosidewalk_laurens/face_scores.csv`), no band read; `test_disc_streets_both_scored` is the denominator of "absent side lower". `score` re-derives the first two as `face.<src>.registered.q75_disc_auc` / `q75_disc_auc_ci95` when every discordant test face has at least 2 observed views in that source, which can be known only at the read |
| Stage 2 face read (section 2a) | `score_face.json` | `face.<src>.registered`, `.point`, `.ci95`, `.run2_shuffled`; `seattle_test_descriptive` |
| Stage 2 stretch read (held) | `score_all.json` (not written) | `stretch.<src>.within_face` |

## 7. Decisions for Jon

- **A. The test read (load-bearing; a read cannot be undone).**
  - Options: hold everything; read `face` and hold `all`; read `all`.
  - Recommended: read `face` and hold `all`. The face-level question gains nothing from waiting, and its answer informs
    decision B.
  - **Decided 2026-12-11 (Jon): read `face`, hold `all`.** Read the same day; section 2a. The cost is that a later face-level statistic from a finer profile would be designed knowing this
    result.
- **B. A finer profile.**
  - (a) Along-street bins from the 3,006 archived label maps: CPU only, needs the archive copied from the lab share.
  - (b) More panos per street plus bins: the run records hold a median 78 (Mapillary) and 41 (GSV) panos near each
    study street, against 5 rendered. This needs a klone render and segmentation job.
  - Recommended: (a) on dev first. With 13 and 8 dev faces carrying both stretch classes, it will be suggestive, not
    decisive.
- **C. Stretch truth (provisional).**
  - Question: do `loose` reaches (no label within 20 m, no positive evidence) count as present, or only `anchor` and
    `bounded`?
  - Recommended: count them, with the stricter tier reported beside it. On test this moves 6 of 51 (Mapillary) and 7
    of 50 (GSV) present stretches on absent faces.
  - Changing it before an `all` read costs nothing. Also provisional: the 10 and 20 m radii.
- **D. When to score the confirmation set.** Recommended: once, when Laurens is declared fully audited, as in #208.

## 8. Amendments

**Amendment 1 (2026-12-10 UTC, before any test read, in response to review 1 of PR #216).** Recorded in `prereg.json`
`amendments`. No statistic, threshold, selection or stage-1 number changed, and the dev numbers regenerate
identically. One reading rule was added (item 3): it has no effect at the 13 test streets, but a confirmation set with
fewer than 10 discordant streets reads "undetermined". What changed:

1. `git_dirty` also refuses untracked and git-ignored files (`git ls-files --error-unmatch`, `git status --ignored`):
   review 1 showed a read from an ignored `--data` directory passed every guard. A `--confirm` directory's inputs are
   commit-checked and hashed into the read; the read stamps the git HEAD.
2. Figures moved to `scripts/nosidewalk_profile_figures.py`; `dev` needs `--amend` to re-stamp after a read.
3. The registered discordant CI is computed only at 10 or more streets (#208's rule; the 13 test streets clear it).
4. `dev.json` gains `baseline_208_published_scores` (the provenance of section 1.5's baselines) and reports the
   unrounded q75 check (`check_q75_equals_208_face_score`).
5. Figure data CSVs now carry every column (the pooled rows' CI, null and p; the reach footprint; label ids). Two
   figure images changed cosmetically (`dev_face_pooling`: the "selected" label; `dev_within_face`: the legend).
6. Corrections to the text: the pre-registration date (2026-12-09 PT / 2026-12-10 UTC), GSV's 32 dev streets, the
   power note in 1.6, and #208 / #209 naming (#208 is the issue, #209 its PR).

Twenty-one tests were added to pin the registered quantities (`tests/test_nosidewalk_profile.py`, from
`test_reading` on).

**Amendment 2 (2026-12-10 UTC, before any test read, in response to review 2 of PR #216).** Recorded in `prereg.json`
`amendments` as entry 2. No rule, statistic, threshold, selection or stage-1 number changed; the dev numbers
regenerate identically. What changed:

1. `git_dirty` resolves paths against the working directory before asking git, as the loaders do. Review 2 showed
   that a relative `--data` run from another directory passed the guard on the committed files while the read used
   others. It also refuses a tracked file whose bytes differ from HEAD's blob, which catches
   `update-index --assume-unchanged` / `--skip-worktree`. `score` resolves `--data` and `--confirm` once.
2. `dev` computes first and needs `--amend` only when the re-stamp would change `prereg.json`, before or after a
   read. An identical re-stamp needs nothing, so `dev` stays reproducible after stage 2, and every hash change is
   logged, provided `prereg.json` exists (known gap in 1.7).
3. The q75 baselines moved from `dev.json` to `baseline_208.json` (new `baseline` subcommand), so `dev` reads the
   dev split only. The block now also reports how many streets have both sides scored, and gives a CI only at 10 or
   more streets.
4. `study_faces`, an unused function, was removed, and the script docstring describes amendments 1 and 2.

Eleven tests were added (49 in all), covering the baselines, the q75 check, the `dev` wiring and the git guards.
