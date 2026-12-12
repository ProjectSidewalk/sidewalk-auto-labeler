# NoSidewalk: does the Sonnet 5.5 teacher hold up off Seattle? (Laurens, IA)

Part of #220; stacks on PR 230 (the Claude teacher pilot), which picked `claude-sonnet-5-5`, effort low,
Message Batches API, with a Seattle dev tau of 0.28. Code: `scripts/nosidewalk_claude_rural.py`; small data:
`docs/overnight/data/nosidewalk_claude_rural/`. Written by Claude Opus 5.5 (`claude-opus-5-5`). Approved by
Jon Froehlich (2026-12-12): a cap of $10, paid from a Claude subscription's monthly API credit.

**Result in brief** (section 2): Laurens only; Columbus has no imagery on this machine and needs a fetch.
On 31 test faces / 132 views, Sonnet's AUC is 0.933 [0.848, 0.995] (faces) and 0.905 [0.850, 0.956] (views),
against Seattle's 0.989 and 0.947: non-inferiority is **not shown**, so the pre-registered verdict is
**INCONCLUSIVE** (not unfit). **Seattle's tau 0.28 does not transfer** (recall 0.33); a Laurens dev tau of
0.7575 gives recall 0.81 at precision 1.0. Spend $0.60.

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

## 3. What it means for #220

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

## 4. Caveats

- **Small sample from leftovers.** 131 of #209's 1,502 panoramas happened to be on disk; they are not a random
  sample of Laurens (they come from RampNet benchmark and crosswalk-track selections). 31 test faces.
- **Not #209's bytes.** Same panoramas and view geometry, but rendered from native-resolution copies
  resized here, not from the exact JPEGs #209 segmented.
- **Mixed sources per face** in the primary analysis (Seattle was GSV only).
- **Different weighting**: Laurens faces weigh 1, Seattle faces carry population weights.
- **Expert labels as truth**: a face without a NoSidewalk label is "present", even where nobody labelled a real gap
  (the review sheet found up to 5 such views on dev).
- Spend is estimated from `usage` at list prices, not reconciled with the Console.

## 5. Replication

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
