# NoSidewalk: does the Sonnet 5.5 teacher hold up off Seattle? (Laurens, IA)

Part of #220; stacks on PR 230 (the Claude teacher pilot), which picked `claude-sonnet-5-5`, effort low,
Message Batches API, with a Seattle dev tau of 0.28. Code: `scripts/nosidewalk_claude_rural.py`; small data:
`docs/overnight/data/nosidewalk_claude_rural/`. Written by Claude Opus 5.5 (`claude-opus-5-5`). Approved by
Jon Froehlich (2026-12-12): a cap of $10, paid from a Claude subscription's monthly API credit.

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
