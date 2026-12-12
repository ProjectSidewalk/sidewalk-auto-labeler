# NoSidewalk: does the Sonnet 5.5 teacher hold up off Seattle? (Laurens, IA)

Part of #220; stacks on PR 230 (the Claude teacher pilot), which picked `claude-sonnet-5-5`, effort low,
Message Batches API, with a Seattle dev tau of 0.28. Code: `scripts/nosidewalk_claude_rural.py`; small data:
`docs/overnight/data/nosidewalk_claude_rural/`. Written by Claude Opus 5.5 (`claude-opus-5-5`). Approved by
Jon Froehlich (2026-12-12): a cap of $10, paid from a Claude subscription's monthly API credit.

**Result in brief** (full run, A1 and section 3; the 326-view pilot is section 2). Laurens only; Columbus has
no imagery yet. On all of #209's 3,006 views (148 test faces, 1,417 test views), Sonnet's AUC is **0.907**
[0.865, 0.943] on faces and **0.882** [0.847, 0.913] on views, against Seattle's 0.989 and 0.947. Laurens is
measurably below Seattle (face difference -0.082 [-0.125, -0.045]), and non-inferiority at -0.05 is not shown,
so the pre-registered verdict is **INCONCLUSIVE** (not unfit, not fit). **Seattle's tau 0.28 transfers by the
registered bar**, but only just: precision 1.000, recall 0.594 (the bar is 0.52). A Laurens dev tau of 0.88
gives precision 0.962 at recall 0.752. The gap is **partial sides**: on full absent faces vs present faces Sonnet
is Seattle-grade (face AUC 0.977, non-inferior, FIT on that tier); on partial absent faces vs present it is not
(0.804, UNFIT on that tier). Mapillary and GSV do not differ (paired -0.015 [-0.068, +0.035]). Spend $5.56 for
the full run, $6.16 for the whole check.

## 1. Pre-registration (committed and pushed before any API call)

**Question.** On rural and small-town streets, does Sonnet 5.5 keep the ranking quality it showed on Seattle
(test weighted AUC 0.989 [0.981, 0.995]), and does Seattle's frozen tau of 0.28 transfer, or does each domain
need its own threshold?

**Score direction.** Every score is PR 230's `p_present`: the model's probability that a sidewalk is
**present** (confidence/100 for `yes`, 1 - confidence/100 for `no`). NoSidewalk, i.e. **absent, is the
positive class**, so a lower score means absent, AUC is P(score of an absent face < score of a present
face), and a face is called absent when its pooled score is <= tau.

### Imagery: only what is already on this machine

The brief forbids any imagery download (GSV, Mapillary, Panoramax), any lab host, and any Gemini call.

- **Laurens, IA.** #209's views (`docs/data/nosidewalk_laurens/views_{mly,gsv}.csv`, 3,006 views on 1,502
  panoramas) were rendered on klone; the rendered views are not on this machine (klone's work dir and the
  lab-share archive are off limits). A full listing of every JPEG, PNG and tar on `D:\` and `C:\Users\jonf`
  (692k files, 2026-12-12) found **165 of #209's 1,502 panoramas** locally, all left over from other studies:
  RampNet's `laurens_gsv` / `laurens_mapillary` benchmark panos and the crosswalk track's native copies
  (`sal-scratch-keep`), plus the 37 review-sheet panoramas of #221 at 2048 x 1024.
  - **Native arm (primary): 131 panoramas** (78 Mapillary at 5,760 px, 53 GSV at 16,384 px) -> **262
    views**. Each is resized BILINEAR to 4096 x 2048 (what `panorama.py` and `sources/mapillary.py` do) and
    rendered by `nosidewalk_zeroshot.render_views` with #209's frozen headings: 1024 px, 90 deg FOV, pitch
    -30 deg, along the face's outward normal; saved as JPEG quality 95, as #209 did.
  - **Low-res arm (sensitivity only): 32 more Mapillary panoramas** known only from the review sheet at
    2048 x 1024, upsampled to 4096 x 2048 and rendered the same way -> 64 views. Thumbnails narrower than
    2048 px are not used.
  - **No local copy is pixel-identical to #209's input** (0 of 96 checked against `fetched_*.csv`
    `image_sha256`; #209 fetched Mapillary's server-side 4096 px thumbnail and GSV zoom 3, the local copies are
    natives). The views therefore have #209's geometry but not its bytes. Each rendered view's sha256 is in
    `views.csv`.
- **Columbus, OH: not run.** No Columbus GSV panorama or per-side view is on this machine (the only Columbus
  imagery is sidewalk-validator crops centred on labels, which have neither the view geometry nor whole sides).
  Columbus needs a fetch, which this check may not do.

**Sample size is set by the local imagery, not by the budget.** 326 views at PR 230's measured $1.85 per
1,000 batch views projects to about **$0.60**, far under the $8 planning ceiling; there is nothing more to
send without downloading imagery.

### Truth and units (frozen before any call)

- **Truth:** #209's frozen `faces.csv`, study faces only (110 expert-complete streets), `truth` column:
  absent = at least one expert NoSidewalk label on the face, present = none, unknown dropped. **With Jon's
  2026-12-12 decision 2 applied:** gravel gaps count as NoSidewalk, so `laurens:67:left` and
  `laurens:128:left` (cards 17 and 34 of #221's review sheet) are absent. Sensitivities: without that
  relabel, and `truth_full` (full absent faces vs present).
- **Domain split:** #209's committed street split (`split` column, seed 20261208, 30% dev).
- **Face score (primary unit):** q75 over at least 2 observed views of the face (`nosidewalk_gemini.face_scores`,
  unchanged). Both sources' views of a face pool together in the primary analysis, because too few faces have
  two views from one source; this differs from Seattle (GSV only) and is a stated deviation. Per-source analyses
  are reported as secondary.
- **View score (secondary unit):** each view's `p_present` against its face's truth, so faces with one local
  view still count. Same street bootstrap.
- **Weights:** Laurens has no sampling weights (the study population is every expert-complete street), so every
  Laurens face and view weighs 1. Seattle's face numbers are population-weighted, as in PR 230; Seattle's view
  numbers are unweighted, for a like-for-like view comparison.

**Counts (native arm, both sources, from the rendered views before any call):** 70 faces with two or
more views, of which study faces with truth: dev 17 absent / 7 present (the relabel moves one dev face),
test 21 absent / 10 present. Test views of study faces with truth: 132. Discordant (one-sided) test streets with both faces pooled:
2. **This is a small check.** Its CIs will be wide, and the decision rule below is written so that a small
sample reads INCONCLUSIVE rather than a pass.

### Request and run rules (PR 230's code paths)

- `nosidewalk_claude.request_params('sonnet', ...)` unchanged: P1 byte for byte (sha256 `b6e9c757...e72ab`,
  checked by `check_prompt`), structured output schema, `effort` low, `max_tokens` 16,384, no system prompt.
  Records, USD and ledger rows come from `nosidewalk_claude.record_from_message` / `ledger_row`; parser,
  `p_present`, q75 pooling, `absent()`, AUC, threshold and the stratified street bootstrap (2,000 reps, seed
  20261127) are PR 230's / #203's / #201's functions, imported, not copied.
- **No synchronous pilot:** the request is PR 230's, whose pilot already measured cost and failure modes.
- **One Message Batches API leg** for all native and low-res views (326), in chunks under 150 MB.
- **Budget:** cap $10; a chunk is submitted only if spend so far (from `usage`, this study's own ledger
  `claude_ledger/rural.jsonl`) + pending estimates + its own estimate (n x Sonnet's PR 230 pilot mean
  synchronous cost x 0.5 x 2) stays under **$9**. Raw responses are cached under
  `D:/data/nosidewalk_zeroshot/claude_cache_rural/`.
- The views read once; no prompt, effort, or view change after any answer is seen.

### Metrics (test split, read once)

For the primary analysis and each secondary one:

1. **AUC** of faces (q75) and of views; 95% CI from the stratified street bootstrap (strata = #209's street
   patterns AA / PP / AP / AU, with AP the discordant stratum).
2. **One-sided streets AUC** (discordant AP streets): reported as a test number only if at least 5 discordant
   test streets have both faces scored; otherwise descriptive only. (Expected: 2, so descriptive.)
3. **Precision and recall of `absent` at Seattle's frozen tau 0.28**, faces and views.
4. **Per-domain tau:** `threshold_for_recall` at 0.67 (#203's rule) on the domain's **dev** faces, only if
   dev has at least 5 absent and 5 present scored faces; precision and recall at it read on test.
5. **Non-inferiority to Seattle:** Laurens minus Seattle Sonnet test AUC, faces and views separately, CI from
   the two independent bootstraps (rep i minus rep i). **Margin: the CI's lower bound must exceed -0.05**
   (wider than PR 230's paired -0.02 against Neon, because this comparison is across cities and unpaired).
6. Refusals, `max_tokens`, unparsed answers, `cannot_tell`; spend from `usage`.

### Decision rule (primary analysis)

- **Seattle tau transfers** if, on Laurens test faces at tau 0.28, precision >= 0.90 and recall >= 0.52
  (the 0.67 target minus 0.15). Else **NEEDS PER-DOMAIN TAU** if the Laurens dev tau meets both bars on test;
  else **NEITHER TAU MEETS THE BARS**.
- **UNFIT as a rural teacher** if the face AUC CI's upper bound or the view AUC CI's upper bound is below
  0.90, or the precision CI's upper bound at the operating tau (the per-domain tau if one was chosen, else 0.28)
  is below 0.90.
- **FIT** if face AUC >= 0.95 (PR 230's teacher-grade bar), precision at the operating tau >= 0.90, and both
  the face and the view AUC are non-inferior to Seattle under the margin.
- Otherwise **INCONCLUSIVE**.

Secondary analyses (Mapillary only, GSV only, with the low-res arm, without the gravel relabel, full-face
tier) get the same numbers and labels but do not change the primary verdict.

**Exploratory:** Sonnet's view answers against Jon's 58-card review sheet (#221, 2026-12-11; dev streets
only), on the cards whose view was rendered: Jon's `none` or `partial` as absent, `cant_tell` dropped.

**Not done here:** Columbus (no local imagery), Opus or Haiku, other prompts or effort levels, any re-render
or re-fetch.

## Amendment A1 (2026-12-12, after the pilot result, before any full-run call)

Jon approved a follow-up: Sonnet on **all of #209's Laurens views**, on the same credit, **cap $8, abort at
$7** (this run's own spend). #209's rendered views were copied from klone's #209 work dir to
`D:/data/nosidewalk_zeroshot/views/laurens_209/views/{gsv,mly}/` with #209's `input_manifest.json` beside them.

- **Verification (done before this commit, `register-full`):** the copied manifest equals the repo's
  `docs/data/nosidewalk_laurens/input_manifest.json.gz`. Of the 3,008 rows in `views_{mly,gsv}.csv`,
  **3,006 match the manifest in sha256 and byte length**, 0 mismatch, 0 extra files. The 2 without a file are
  `gsv_vWBIWkdjM4v39tyyYQJAxQ_22_{left,right}`, the one panorama #209 could not fetch (no metadata). The list
  is `views_full.csv` (arm `full209`).
- **The 326-view run above stays as the recorded pilot.** Its views are re-renders from other copies, so its
  answers are not mixed into the full run; the full run has its own cache, answers file and batch state.
- **Unchanged:** the request and every code path, truth (with the gravel relabel), the decision rule, the
  margins, the bars, the metrics and the bootstrap. Only the sample grows.
- **Split:** no new streets enter. #209's split (seed 20261208, 30% of streets as dev within each street
  pattern) already assigns every one of the 110 study streets, so the full run uses it as is. Faces with two
  or more views: dev 45 absent / 19 present, test 101 absent / 47 present; 1,418 test views of study faces with
  truth; 13 discordant test streets, so the one-sided streets AUC is now a reported test number (>= 5).
- **Laurens tau** is re-chosen on the full dev split (recall 0.67, #203's rule) and read once on test. The
  pilot's 0.7575 is not reused.
- **Secondary analyses** on the full run: Mapillary only, GSV only, without the gravel relabel, full absent
  faces vs present (`truth_full`), partial absent faces vs present (`truth_partial`, new), and **Mapillary vs
  GSV paired** (new): on test faces scored by both sources, each with its own q75 score, Mapillary minus GSV
  face AUC with a bootstrap CI. Descriptive: per tier (full, partial, present) the median face score and the
  share called absent at 0.28 and at the Laurens tau. The low-res arm does not apply (all views are #209's).
  The two gravel-relabelled faces count as partial: in `truth_partial`, not in `truth_full`.
- **Budget:** one ledger, rows tagged `laurens209`. A chunk's estimate is n x the pilot's measured batch USD per
  view ($0.001847) x 1.25; before a chunk is submitted, this run's spend + pending estimates + its estimate must
  stay under $7. When they would not, the batches in flight are collected first, so measured spend replaces
  their estimates, and the check is made again. If it still fails, the run stops. Projected total: about $5.55.
- Outputs: `metrics_full.json`, `face_scores_full.csv`, `answers_sonnet_p1_laurens_full.csv`.

<!-- RESULTS BELOW ARE WRITTEN AFTER THE PRE-REGISTRATION ABOVE -->

## 2. Pilot results (326 re-rendered views, Laurens test split)

**What ran** (2026-12-12). Pre-registration 832496d pushed at 16:38:35Z. One Message Batches API batch of
326 views (`msgbatch_014VU29XsK7gUWgL2NZBDJYF`), submitted right after, all 326 `succeeded`, all `end_turn`:
0 refusals, 0 `max_tokens`, 0 unparsed, 0 `cannot_tell`. **Spend $0.602** from `usage` at list batch prices
($1.85 per 1,000 views, the same as PR 230's Seattle run).

Seattle comparator, recomputed from PR 230's committed files with the same bootstrap (it reproduces PR 230's
row): faces 0.989 [0.982, 0.994] weighted AUC, precision 0.965, recall 0.903 at 0.28; views (unweighted)
0.947 [0.934, 0.959].

### Primary (native views, both sources, gravel relabel applied)

31 test faces (21 absent, 10 present) and 132 test views; dev 24 faces (17 absent, 7 present).

| number | Laurens | Seattle (PR 230) | Laurens minus Seattle | non-inferior (lower bound > -0.05)? |
|---|---|---|---|---|
| face AUC | **0.933** [0.848, 0.995] | 0.989 [0.982, 0.994] | -0.055 [-0.143, +0.007] | **not shown** |
| view AUC | **0.905** [0.850, 0.956] | 0.947 [0.934, 0.959] | -0.042 [-0.096, +0.010] | **not shown** |
| one-sided streets AUC (faces) | 0.75 (2 streets, descriptive) | 0.895 | | |
| precision / recall at Seattle tau 0.28 (faces) | 1.000 / **0.333** [0.19, 0.43] | 0.965 / 0.903 | | |
| Laurens dev tau (recall 0.67 on dev) | **0.7575** | 0.28 | | |
| precision / recall at Laurens tau (faces) | 1.000 / **0.810** [0.67, 0.95] | | | |
| precision / recall at 0.28 (views) | 0.981 / 0.627 | 0.880 / 0.906 | | |
| precision / recall at Laurens tau (views) | 0.955 / 0.759 | | | |

The precision CIs at the face level are [1.0, 1.0] because no present test face was called absent at either
tau; with only 10 present faces that says little about the false-alarm rate.

**Seattle's tau does not transfer: NEEDS PER-DOMAIN TAU.** At 0.28, Sonnet finds a third of Laurens's absent
faces (recall 0.33 < 0.52); the Laurens dev tau, 0.7575, recalls 0.81 on test at precision 1.0. The reason
is visible per view: Sonnet answers `yes` (sidewalk present) on 33% of the views of absent Laurens faces (43 of
131), against 7% in Seattle (84 of 1,173), and q75 pooling lifts a face to its upper views, so absent faces
pool to high scores. Many Laurens absent faces are partial (61 of 144 in #209: the sidewalk "ends abruptly"),
where a `yes` on some views is correct. On full absent faces only (`truth_full`) view recall at 0.28 rises to
0.78.

**Verdict (pre-registered rule): INCONCLUSIVE.** Not UNFIT: both AUC upper bounds (0.995, 0.956) are above
0.90, and precision is high. Not FIT: face AUC 0.933 is under the 0.95 teacher bar, and non-inferiority to
Seattle is not shown for faces or views (both lower bounds below -0.05). The point estimates sit 0.04-0.06
below Seattle, and the intervals allow anything from parity to a 0.14 drop.

### Secondary analyses (do not change the verdict)

| analysis | test faces / views | face AUC | view AUC | tau | label |
|---|---|---|---|---|---|
| Mapillary only | 10 / 77 | 1.000 (9 absent, 1 present: degenerate) | 0.926 [0.871, 0.971] | no dev tau (1 present dev face) | INCONCLUSIVE |
| GSV only | 6 / 55 | 0.75 [0.5, 1.0] | 0.868 [0.771, 0.952] | no dev tau (0 present dev faces) | INCONCLUSIVE |
| with the low-res arm | 31 / 132 | 0.933 | 0.905 | 0.765 | INCONCLUSIVE, NEEDS PER-DOMAIN TAU |
| no gravel relabel | 31 / 132 | 0.933 | 0.905 | 0.7425 | INCONCLUSIVE, NEEDS PER-DOMAIN TAU |
| full absent faces only | 17 / 89 | 0.900 [0.714, 1.0] | 0.934 [0.864, 0.994] | 0.73 | INCONCLUSIVE, NEEDS PER-DOMAIN TAU |

The low-res arm and the relabel touch only dev streets (the review sheet was built on dev), so they move only
the dev tau (0.7425-0.765), never a test number. GSV views rank worse than Mapillary views (0.87 vs 0.93), the
reverse of #209's segmentation arm, but on 55 and 77 views the difference is not resolved.

**Exploratory, Jon's review sheet (#221, dev streets):** on 57 of the 58 cards (1 `cant_tell` dropped), view AUC
0.922 against Jon's verdict (`none` or `partial` = absent). At 0.28 Sonnet called 7 of Jon's 8 absent views
absent and 5 of his 49 sidewalk views absent.

### What the pilot meant (superseded by section 3)

- **Sonnet still ranks rural sides well, but less well than in Seattle, and this sample cannot say by how
  much.** Face AUC 0.93, view AUC 0.91: usable for ranking, not shown to be Seattle-grade.
- **A teacher label for rural streets needs a per-domain threshold.** With Seattle's 0.28, Sonnet labels would
  miss two thirds of rural absent sides; a Laurens tau near 0.75 recovers about 0.8 recall without false alarms
  in this sample. Choosing it needs a few dev faces per domain, which the inventory cities (Columbus) can supply.
- **Partial sides are the main rural difficulty**, as for the segmentation arm (#209): a per-face yes/no
  teacher with q75 pooling turns "ends abruptly" into "present". Teacher labels for training should be per
  view, or the along-side profile (#212), not per face.
- **To settle it** (not done here: no download allowed): Sonnet on all 3,006 #209 views (about $5.60 at batch
  prices) once they are back on disk (the lab-share archive, or a re-fetch), and Columbus GSV views per
  inventory segment.

### Pilot caveats

- **Small sample from leftovers.** 131 of #209's 1,502 panoramas happened to be on disk; they are not a random
  sample of Laurens (they come from RampNet benchmark and crosswalk-track selections). 31 test faces.
- **Not #209's bytes.** Same panoramas and view geometry, but rendered from native-resolution copies
  resized here, not from the exact JPEGs #209 segmented.
- **Mixed sources per face** in the primary analysis (Seattle was GSV only).
- **Different weighting**: Laurens faces weigh 1, Seattle faces carry population weights.
- **Expert labels as truth**: a face without a NoSidewalk label is "present", even where nobody labelled a real gap
  (the review sheet found up to 5 such views on dev).
- Spend is estimated from `usage` at list prices, not reconciled with the Console.

## 3. Full run (amendment A1: #209's own 3,006 views)

**What ran** (2026-12-12). A1 was committed and pushed in f806f67 at 17:42:48Z. Ten Message Batches API
batches (232-351 views each) were submitted from that time on, with $6.94 of estimates pending against the $7
line, and all were collected. 3,006 of 3,006 requests `succeeded`, all `end_turn`: 0 refusals, 0 `max_tokens`,
0 unparsed, 3 `cannot_tell`. **Spend $5.558** from `usage` ($1.85 per 1,000 views). With the pilot, the whole
check spent **$6.16**.

### Primary (both sources, gravel relabel applied)

148 test faces (101 absent, 47 present), 1,417 test views, 13 one-sided test streets; dev 64 faces (45 / 19).

| number | Laurens (full) | Seattle (PR 230) | Laurens minus Seattle | non-inferior (lower bound > -0.05)? |
|---|---|---|---|---|
| face AUC | **0.907** [0.865, 0.943] | 0.989 [0.982, 0.994] | **-0.082** [-0.125, -0.045] | **no** |
| view AUC | **0.882** [0.847, 0.913] | 0.947 [0.934, 0.959] | **-0.065** [-0.102, -0.032] | **no** |
| one-sided streets AUC (faces, 13 streets) | 0.621 [0.426, 0.805] | 0.895 [0.846, 0.939] | | |
| one-sided streets AUC (views) | 0.676 [0.597, 0.746] | 0.857 | | |
| precision / recall at Seattle tau 0.28 (faces) | 1.000 [1.0, 1.0] / **0.594** [0.495, 0.683] | 0.965 / 0.903 | | |
| Laurens dev tau (recall 0.67 on dev) | **0.88** | 0.28 | | |
| precision / recall at Laurens tau (faces) | 0.962 [0.922, 1.0] / **0.752** [0.663, 0.832] | | | |
| precision / recall at 0.28 (views) | 0.961 / 0.699 | 0.880 / 0.906 | | |
| precision / recall at Laurens tau (views) | 0.863 / 0.845 | | | |

**Verdict (pre-registered rule): INCONCLUSIVE.**
- **Not UNFIT:** the face AUC CI's upper bound (0.943) and the view AUC CI's upper bound (0.913) are both
  above 0.90, and precision at the Laurens tau is 0.962.
- **Not FIT:** face AUC 0.907 is under the 0.95 bar, and non-inferiority is not shown.
- **Not a tie with Seattle either:** both difference intervals lie wholly below zero, so Sonnet ranks Laurens
  faces measurably worse than Seattle's. The rule cannot rule out a drop smaller than the 0.05 margin (the face
  interval's upper end is -0.045).

**Tau: TRANSFERS (registered bar), but barely.** At 0.28 no present test face is called absent (precision 1.0
over 47 present faces), and recall is 0.594 against the 0.52 bar, down from 0.903 in Seattle. The Laurens dev
tau, 0.88, trades a little precision (0.962) for recall 0.752. The pilot's 31 faces had read NEEDS PER-DOMAIN
TAU (recall 0.33); on the full sample, Seattle's tau clears the bar. A rural teacher label still gains about
0.16 recall from a per-domain tau.

### Full absent vs partial faces

| truth (test) | faces / views | face AUC | view AUC | face difference vs Seattle | tier label |
|---|---|---|---|---|---|
| full absent vs present (`truth_full`) | 107 / 1,031 | **0.977** [0.940, 1.0] | **0.950** [0.918, 0.975] | -0.012 [-0.048, +0.012], non-inferior | **FIT**, tau transfers (P 1.0, R 0.783 at 0.28) |
| partial absent vs present (`truth_partial`) | 88 / 839 | **0.804** [0.721, 0.878] | 0.779 [0.728, 0.828] | -0.185 [-0.270, -0.111] | **UNFIT**, neither tau meets the bars |

Descriptive, primary test faces: median face score 0.20 for full absent faces (60), 0.895 for partial absent
faces (41), 0.96 for present faces (47). At 0.28, 78% of full absent faces are called absent, 32% of partial
ones, 0% of present ones; at the Laurens tau 0.88: 95%, 46% and 6%.

So the whole shortfall against Seattle is on **partial sides**, where the sidewalk "ends abruptly" or the
other side "has a sidewalk". Per view, Sonnet answers whether a sidewalk is in view. A partial face has some
views that truly show one, and q75 pools the face up to those views. On whole sides with no sidewalk, Sonnet
is as good on Laurens as on Seattle. On the one-sided streets whose absent face is full, the one-sided AUC is
1.0 (descriptive: a few streets).

### Mapillary vs GSV

| | test faces / views | face AUC | view AUC | Laurens tau (own dev) | P / R at 0.28 (faces) |
|---|---|---|---|---|---|
| Mapillary only | 148 / 712 | 0.888 [0.837, 0.931] | 0.864 [0.823, 0.901] | 0.88 | 1.000 / 0.574 |
| GSV only | 144 / 705 | 0.906 [0.859, 0.947] | 0.899 [0.865, 0.930] | 0.88 | 1.000 / 0.649 |
| **paired, Mapillary minus GSV** (144 faces scored by both) | | **-0.015** [-0.068, +0.035] | | | |

No detectable source gap at this n, as for #209's segmentation arm. Both per-source analyses read INCONCLUSIVE,
and Seattle's tau transfers by the bar on each.

### Other secondary analyses and the review sheet

- **No gravel relabel:** the same test numbers (the relabel touches dev only); dev tau 0.88. INCONCLUSIVE.
- **Jon's review sheet (exploratory, dev, #209's own views):** view AUC 0.939 on 57 cards. At 0.28 Sonnet called
  7 of Jon's 8 absent views absent and 5 of his 49 sidewalk views absent.

### What the full run changes for #220

- **Sonnet is a usable rural teacher for whole-side absence, not for partial sides.** On full absent vs
  present faces it matches Seattle (AUC 0.977, precision 1.0 at Seattle's tau). Partial sides are where it, and
  any per-face yes/no label pooled by q75, fails.
- **Teacher labels for rural training should be per view** (each view's own yes/no), or along the side (#212),
  not per face. A per-face label turns "ends abruptly" into "present".
- **Seattle's tau is acceptable for high-precision rural labels** (no false absent in 47 present faces), at
  recall about 0.6. A per-domain tau (0.88 here) buys recall 0.75 at precision 0.96.
- Columbus (an inventory that resolves partial sides per segment) is the natural next check once its views
  are on disk.

### Caveats (full run)

- Expert labels are the truth: a face without a NoSidewalk label counts as present, even where nobody labelled a
  real gap.
- Laurens faces weigh 1, while Seattle faces carry population weights.
- Mapillary and GSV views pool per face in the primary analysis.
- The full run was registered after the pilot's result was known. Its rules and split are the pilot's,
  unchanged, and only the tau was re-chosen on dev, as registered.

Full-run files: `metrics_full.json` (`analyses.<name>`, `mly_vs_gsv`, `tier_descriptive`, `jon_review_sheet`,
`failures`, `cost`), `face_scores_full.csv`, `answers_sonnet_p1_laurens_full.csv`, `views_full.csv`. Replicate
with `--run full register-full`, `--run full batch` and `--run full score`.

## 4. Replication

```bash
# Inventory of local panoramas (paths + sizes) -> laurens_local_panos.json, then:
python scripts/nosidewalk_claude_rural.py render --inventory laurens_local_panos.json   # views.csv + JPEGs
python scripts/nosidewalk_claude_rural.py batch     # ANTHROPIC_API_KEY scoped to the command
python scripts/nosidewalk_claude_rural.py score --sheet-dir <#221>/docs/nosidewalk-phase0/review_sheet
python scripts/nosidewalk_claude_rural.py ledger
```

| number | file | key |
|---|---|---|
| all registered numbers | `metrics.json` | `analyses.<name>.point`, `.ci95`, `.non_inferiority`, `.tau_transfer`, `.verdict` |
| Seattle comparator | same | `seattle_sonnet_test` |
| failures, cost | same | `failures`, `cost` |
| review sheet | same | `jon_review_sheet` |
| per-face scores (primary) | `face_scores.csv` | `score` |
| per-view answers | `answers_sonnet_p1_laurens.csv` | `answer`, `confidence`, `p_present`, tokens, `usd` |
| views and their sources | `views.csv` | `arm`, `sha256`, `source_path` |
| tokens and USD per call | `usage_ledger.jsonl` | `kind: call` rows |
