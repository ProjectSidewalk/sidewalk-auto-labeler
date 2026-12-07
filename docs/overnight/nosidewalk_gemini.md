# NoSidewalk per block face: a Gemini arm beside the segmentation arm (Seattle vs SDOT)

Study slug `nosidewalk_gemini`, stacked on the zero-shot segmentation study
(`docs/overnight/nosidewalk_zeroshot.md`, PR 201). Plan: drafted by Claude Fable 5.2 and
reviewed by Claude Opus 5.5 (PR 201 comment 7460595217). Jon Froehlich did not read or review
the plan text. On 2026-12-06 he asked for the pipeline to run and decided four points in chat:
pull the exact views the segmentation arm read; launch without reviewing the prompt texts; use
`gemini-4-neon` instead of Argon; open a stacked PR. Code: `scripts/nosidewalk_gemini.py`; small data:
`docs/overnight/data/nosidewalk_gemini/`. Written by Claude Opus 5.5 (`claude-opus-5-5`).

## 1. Pre-registration (written 2026-12-06 after the dev legs and before any test-split call)

**Question.** Shown the same per-face views the segmentation arm saw, does a Gemini VLM judge
sidewalk presence per block face better or worse than the segmentation rule, on the same
seeded test faces and the same pre-registered metrics?

**The prompts were frozen and committed (commit 59d0f43) before any call. Jon did not review
them before the run.**

**Unit of a call.** One view: the exact 1024 px JPEG the segmentation arm read (90 deg FOV,
pitch -30 deg, aimed along the face's outward normal), sent as its stored bytes, followed by the
prompt. All 2,793 views of sampled faces (dev 426, test 2,367) were pulled from the study's klone
work directory and each matched its sha256 in PR 201's `input_manifest.json.gz` (0 missing, 0
mismatched).

**Models.** `gemini-4-neon` and `gemini-3.8-flash` on Vertex AI (`global`), temperature 0,
the model's default thinking, `max_output_tokens` 16,384 (set after the smoke test, whose
largest call used 5,462 thinking tokens), a response schema restricting the answer to the enum
and the confidence to an integer 0-100.

**Prompts.** Both end with the same output instruction.

- **P1** (sha256 `b6e9c757cf43a874dce5a3d4488f11033bd0ef900d8e26982711d228e27e72ab`), the
  generic definition only: "This photo looks sideways from a vehicle on the road, toward one
  side of the street. Is there a sidewalk (a walkway for pedestrians running along this side of
  the street) in view?"
- **P2** (sha256 `f8dd6f8162222568ecf600ddeb7c541a43ad6d1c8d723d8eadeec5757cbbfd7d`) = P1 plus:
  "Driveways do not count, and neither do the sidewalks of a crossing street. Paved or asphalt
  walkways count. Answer cannot_tell only when vehicles or objects block the roadside."
- Output instruction: `Answer with JSON only: {"sidewalk": "yes" | "no" | "cannot_tell",
  "confidence": 0-100}, where confidence is how sure you are of your answer.`

**Per-view score.** `p_present` = confidence/100 for `yes`, 1 - confidence/100 for `no`.
`cannot_tell`, a response that does not parse, or a finish reason other than STOP leaves the
view unobserved, as an occluded view is in the segmentation arm.

**Per-face score.** Unchanged from PR 201: the 75th percentile (numpy linear) of the face's
observed views, at least 2 observed views, `absent` when the score is <= tau.

**Dev choice.** Of the four (model, prompt) configurations, the one with the highest
population-weighted AUC on the dev faces that **all four** observe, ties broken by discordant
AUC. Coverage is reported beside each, so abstaining on hard faces cannot win. Tau =
`threshold_for_recall` at 0.67 on the chosen configuration's observed dev faces (as in PR 201).
The second model is run on test with its own dev-best prompt and its own dev tau, reported only.

**Gemini's own verdict.** PR 201's CONTINUE / STOP / INCONCLUSIVE rule, unchanged, on the test
set: precision of `absent` at tau (population-weighted), discordant AUC, the side-swap null
(each stratum-D face scored with the other face's Gemini score), beating the way-type prior
(bootstrap CI of the AUC difference above 0), coverage.

**The comparison** (Gemini minus segmentation, on test faces observed by both arms). One call
to PR 201's `bootstrap()` (stratified by stratum, streets resampled, 2,000 reps, seed
20261127) whose function computes both arms on the same resample.

- **BETTER:** the 95% CI of the discordant-AUC difference is above 0, and the lower bound of
  the weighted-AUC difference's CI is above -0.02.
- **WORSE:** the CI of the discordant-AUC difference is below 0.
- **NOT SHOWN:** anything else.
- If P2 wins dev, a BETTER verdict is labelled exploratory, because P2's exclusions echo
  error types PR 201 found on test faces.

**Reported, not decisive.** Precision and recall at each arm's own dev tau (Gemini's face
scores are coarse, so the arms may sit at different recalls); a tie count for the Gemini face
scores; coverage; the second model; slices by way type and stratum; each arm's call on the
other's errors; an ensemble row (`absent` only when both arms say absent at their own tau).

**Guards** (in the code, tested). No call starts after 2026-12-07 06:00 PST. A hard cap of
$250 across all legs (each leg checks the ledger at start; legs running at once get budgets that
sum under the remaining cap). Before every call the run refuses when spent + in-flight worst
case + this call's worst case would exceed the leg's budget. 429 / RESOURCE_EXHAUSTED backs off
(10 s doubling to 300 s) and is not a failure; concurrency starts at 4 per process and halves
after 3 rate limits in 2 minutes. A leg exits non-zero above 2% real failures, and after 15
minutes without a completed call. Request timeout 10 minutes.

### Dev result and the frozen choice

Dev: 91 faces, 426 views per configuration, run 2026-12-06 08:35-09:09 PST. Every configuration
observed 90 of 91 dev faces; all four observe the same 90, so "common" and "own" agree here.
`dev_choice.json` holds the table.

| configuration | weighted AUC (90 common faces) | discordant AUC | coverage | dev tau | views not STOP |
|---|---|---|---|---|---|
| **neon / P1** | **0.986** | **0.880** | 0.989 | **0.0575** | 6 MAX_TOKENS |
| neon / P2 | 0.976 | 0.857 | 0.989 | 0.050 | 5 MAX_TOKENS |
| flash / P1 | 0.975 | 0.862 | 0.989 | 0.020 | 0 |
| flash / P2 | 0.974 | 0.860 | 0.989 | 0.020 | 0 |

For context only (not part of the rule): on the 89 dev faces both arms observe, the
segmentation arm's q75 walkway share has weighted AUC 0.953 and discordant AUC 0.837; neon / P1
has 0.986 and 0.880. Dev is small (28 discordant faces), so this says little about test.

**Frozen for test:**

- **Primary: `gemini-4-neon` with P1** (config sha256 `665a4c3b91450f21…`), **tau = 0.0575**: a
  face is `absent` when the 75th percentile of its views' `p_present` is <= 0.0575, i.e. most
  views say `no` with confidence >= about 95. P1 won, so a BETTER verdict would not need the
  exploratory label.
- **Second model (reported): `gemini-3.8-flash` with P1** (`387fa888e1a6d796…`), tau = 0.020.
- Six of Neon's 426 dev views (all right-side views) ended MAX_TOKENS: 16,384 thinking tokens and
  no answer. They count as unobserved, as pre-registered; the cap is not raised (it would change
  the frozen configuration), and each such call costs about $0.25.
- Neon's dev face scores take only 22 distinct values on 90 faces (coarse confidences), which is
  why the plan reports a tie count and precision/recall at each arm's own tau.
- Other-side test views (1,635, the all-faces swap null and street-mean score) are **not run**:
  they were not part of the approved pull, so those two controls stay segmentation-only.

### Amendments and deviations (dated)

- **D1, 2026-12-06, smoke.** The smoke ran 4 seeded dev views x both prompts per model (8 calls
  per model, 16 in all; the plan's table said 4 views per model). All ended STOP with valid
  JSON. `max_output_tokens` was set to 16,384 from it (the plan left the value to the smoke).
  The 16 smoke answers at 8,192 are kept in the ledger and not used; the dev legs re-ran those
  views at 16,384.
- **D2, 2026-12-06, implementation.** Each (model, prompt) leg ran as its own process at
  concurrency 4, the four dev legs at the same time. Each leg writes its own ledger file
  (two threads appending to one file on Windows can overwrite a line; found by the ledger test
  before any call). The Neon test leg was split into two shards (`--shard 0/2`, `1/2`) after
  the first minutes of the dev legs showed about 5 Neon calls per minute per process (the
  full dev legs averaged 12-16). Neither changes any answer. Two small code commits (28f91e0,
  37ebac7: the answers directory resolved at call time, and `--shard`) landed about a minute
  after the dev legs started, so the dev legs ran from a tree one step behind the branch; the
  config sha256 in every dev cache file matches `dev_choice.json`, so no answer is affected
  (noted 2026-12-06 after review 1).
- **D3, 2026-12-06, pricing.** Neon's price ($3.00 / $15.00 per M tokens, thinking billed as
  output) was read on Google's AI Studio pricing page on 2026-12-06; the Vertex AI pricing page
  did not render its table that day. Flash uses RampNet's `pricing.py` ($0.75 / $3.75, read
  2026-11-08, re-read 2026-12-06). Token counts are the durable record; dollars are estimates.

- **D4, 2026-12-06, bookkeeping (written after scoring).** The pre-registration commit (55f92ca) says the usage ledger
  is committed, but `*.jsonl` is git-ignored in this repo, so the file was not in it. It is added
  (forced) with the results; its rows are timestamped and match the per-leg files outside the repo.
- **D5, 2026-12-06, scope (written after scoring; reworded the same evening, see D7).** As first
  written: "The 1,635 other-side test views were not run (see the frozen choice above); the
  optional leg needed a second pull that was not part of the approved one." Jon then chose to run
  them (D7). One correction to the frozen-choice bullet above, which says these views were needed
  for "the all-faces swap null and street-mean score": the per-face street-mean *scores* of the
  345 A/P faces with an other-side view do need them, but the street-mean **discordant AUC**, the
  only street-mean number PR 201 reports, never did. Every test D street is one `none` face and
  one `present` face, both sampled; the street mean is the same number on both, so the absent and
  present scores are the same multiset in every resample and the AUC is exactly 0.5 (PR 201:
  0.5 [0.5, 0.5]). The all-faces side-swap AUC is the one new number. No number moves.

- **D6, 2026-12-06, after review 1 (no number changes).** (a) Whether a Gemini face exactly at
  tau counts as `absent` no longer depends on the float path: `score` now compares the face
  score and tau both rounded to 6 decimals (`absent()`), where before it relied on `p_present`
  having been written to the answers CSV at 6 decimals. Ties still count as `absent`, as
  pre-registered. Every committed file regenerates byte for byte after the change, and a test
  now checks that. (b) `choose` and `score` refuse an answers file that does not cover its
  split's views. (c) The pre-registration's "22 distinct values on 89 faces" was a typo for
  90 faces.

- **D7, 2026-12-06 evening, the other-side leg (pre-registered before any of its calls).** Jon
  chose (16:20 PST) to run the 1,635 GSV views of the unsampled faces on test streets
  (`view_list('test-other')`, sorted-list sha256 `6e5637f7b9a6c30f…`; 345 faces on 345 streets,
  partners of 178 P and 167 A test faces; 12 A test faces have no other-side GSV view, and
  `seattle:5908:right` has one view and cannot pool). The views are pulled from PR 201's klone
  work dir in one `tar` stream and must all match `input_manifest.json.gz` before any call.
  - *Configuration:* the frozen primary, `gemini-4-neon` / P1, config sha256 unchanged; two
    shards at concurrency 4, $18 each. **No call starts after 2026-12-07 05:00 PST**
    (`--stop-after`; the pre-registered limit stays 06:00 and this only brings it forward).
    A partial leg is not scored and is reported as partial.
  - *Computed* (`scripts/nosidewalk_gemini_otherside.py score`; one paired cluster bootstrap,
    seed 20261127, 2,000 reps, the 509 test faces, PR 203's row order): the all-faces
    side-swap AUC (population-weighted) of each arm on the faces it observes, and of both arms
    on the faces where both arms observe the face and its partner, with their difference on that
    common set only; the street-mean discordant AUC of each arm (0.5 by construction, a pin).
  - *Gate:* the segmentation arm in this bootstrap must reproduce PR 201's `swap_auc_w`,
    `swap_disc_auc` and `street_mean_disc_auc`, point and CI, to 6 decimals; otherwise no Gemini
    number is reported. (Checked before this addendum from the committed CSV: `swap_auc_w`
    0.860321 [0.831885, 0.888107] reproduces.)
  - *No verdict:* no threshold, no BETTER/WORSE label, no clause of PR 201's rule. The swap AUC of
    an arm rises with its overall AUC (0.990 vs 0.947 here), so no conclusion is drawn from a gap
    between the arms' swap AUCs.
  - *Unchanged:* CONTINUE, BETTER and every CI above; the discordant swap null 0.088; precision,
    recall, coverage, ties, the second model, slices; dev choice and tau 0.0575. Every PR 203
    file except this doc keeps its bytes (a test pins their sha256); the leg writes
    `answers_neon_p1_test-other.csv`, `metrics_otherside.json`, `face_scores_otherside.csv` and
    `usage_ledger_otherside.jsonl` only.
  - *Not run:* Flash or P2 on these views, the 288 dev other-side views, Mapillary, a figure.
- **D7 note, 2026-12-06, after scoring (D7 itself is unedited).** (a) D7's "12 A test faces have
  no other-side GSV view" is wrong; see D8 at the end of the other-side results subsection.
  (b) Provenance: the other-side plan was drafted by Claude Sonnet 5.5 (standing in for Fable
  5.2) and reviewed and amended by Claude Opus 5.5, which also implemented and ran it (plan
  comment on PR 203). (c) Three plan defaults are **provisional until Jon confirms them**: no
  Flash run on these views, D5 and the section 4 caveat reworded, no figure. (d) Timing: the
  D7 commit (ada7560) was on the remote by 2026-12-07 05:21:22 UTC, when PR 205's CI run
  47755667277 started on it; the first other-side call began about 2026-12-07 05:21:32 UTC
  (2026-12-06 21:21:32 PST). (e) D7's
  "the swap AUC of an arm rises with its overall AUC" cited no data. The only evidence here
  is two arms (own AUC 0.990 and 0.947, swap AUC 0.874 and 0.860), consistent with it but not
  a test of it.

<!-- RESULTS BELOW ARE WRITTEN AFTER THE PRE-REGISTRATION ABOVE -->

## 2. What ran

| step | when (PST, 2026-12-06) | result |
|---|---|---|
| pull the 2,793 sampled-face views from klone | 08:19-08:22 | 1.23 GB, one `tar` stream; 2,793 of 2,793 sha256 match `input_manifest.json.gz` |
| code + tests, prompts frozen | commit 59d0f43, 08:31:24 | `tests/test_nosidewalk_gemini.py`, no network, no google-genai |
| smoke, 4 dev views x 2 prompts x 2 models | 08:31-08:34 (after the freeze at 08:31:24) | 16 calls, all STOP, valid JSON; sets `max_output_tokens` (D1) |
| dev legs, 4 x 426 views | 08:35-09:09 | 0 failures, 0 rate limits; `dev_choice.json` |
| **pre-registration pushed** | **commit 55f92ca, 09:10** | before any test-split call |
| test legs: neon / P1 (2 shards), flash / P1 | 09:10-10:22 (first call 09:10:26) | 2,367 + 2,367 views, 0 failures, 0 rate limits |
| `score`, `figures` | 10:25 | `metrics.json`, `face_scores.csv`, `figures/`; a re-run reproduces each byte for byte |

**Cost and time** (from `usage_ledger.jsonl`; dollars are estimates from the per-token prices in
D3, thinking tokens billed as output; Vertex calls carried the labels
`experiment=nosidewalk-gemini`, `leg=<leg>` for attribution in billing):

| leg | model | calls | input tokens | output tokens (of which thinking) | est. USD | wall min |
|---|---|---|---|---|---|---|
| smoke (4 legs) | both | 16 | 21,620 | 16,535 (16,191) | 0.19 | 2.1 |
| dev-neon-p1 | gemini-4-neon | 426 | 598,104 | 367,676 (356,298) | 7.31 | 34.2 |
| dev-neon-p2 | gemini-4-neon | 426 | 613,014 | 350,475 (339,036) | 7.10 | 27.3 |
| dev-flash-p1 | gemini-3.8-flash | 426 | 538,038 | 147,856 (141,366) | 0.96 | 9.4 |
| dev-flash-p2 | gemini-3.8-flash | 426 | 553,374 | 156,067 (149,680) | 1.00 | 9.5 |
| test-neon-p1 (2 shards) | gemini-4-neon | 2,367 | 3,323,268 | 1,529,486 (1,465,796) | 32.91 | 71.7 (shards in parallel) |
| test-flash-p1 | gemini-3.8-flash | 2,367 | 2,989,521 | 769,355 (733,913) | 5.13 | 48.9 |
| **total** | | **6,454** | | | **54.60** | |

Per view, Neon costs about $0.014 and Flash about $0.002. Neon's input is about 1,400 tokens per
1024 px view, and its output is almost all thinking (a few hundred tokens for most views, but 21 of the 2,793
neon / P1 calls, and 5 of the 426 neon / P2 dev calls, ran to the 16,384-token cap and
returned nothing). The estimates have not been
reconciled against the billing console.

## 3. Results (test set; configuration and tau fixed on dev first)

**Key takeaways**

1. Gemini 4 Neon with the generic prompt meets every CONTINUE clause of PR 201's rule on its own:
   precision 0.978 at recall 0.733, discordant AUC 0.912 (`metrics.json` `point.gem_*`).
2. Against the segmentation arm on the same 496 faces it is **BETTER** under the pre-registered
   rule: discordant AUC +0.069 [+0.013, +0.127], weighted AUC +0.043 [+0.024, +0.066] (figure;
   `figures/auc_comparison.csv`).
3. At nearly the same recall, the gain is fewer false `absent` calls (5 vs 11 on the paired
   faces), the error that costs most if AI NoSidewalk labels are ever sent; sending them would
   still need the server change PR 201 describes (`reported.cross_errors`).
4. Gemini 3.8 Flash is close behind (AUC 0.986, discordant 0.905) at about one-sixth of Neon's
   cost per view (`second_model`, `usage_ledger.jsonl`).
5. The extra rules in P2 (driveways, cross streets, asphalt) did not help either model on dev
   (`dev_choice.json`).

Primary: `gemini-4-neon`, P1, tau 0.0575. 501 of 509 test faces observed (coverage 0.984);
15 of 2,367 test views ended MAX_TOKENS and 3 answered `cannot_tell`, all unobserved.

![Both arms' AUCs on the same 496 test faces, and the paired difference](data/nosidewalk_gemini/figures/auc_comparison.png)

*Figure: on the 496 test faces both arms observe, Gemini's weighted and discordant AUCs sit
above the segmentation arm's, and both paired-difference intervals exclude 0. Data:
`figures/auc_comparison.csv`. Alt text: two dot-and-interval panels; left, weighted AUC
Gemini 0.990 vs segmentation 0.947 and discordant AUC 0.912 vs 0.844; right, differences +0.043
[+0.024, +0.066] and +0.069 [+0.013, +0.127], both right of 0.*

### Gemini's own verdict (PR 201's rule, unchanged): **CONTINUE**

| metric | Gemini (neon / P1) | 95% CI | segmentation (PR 201) | bar |
|---|---|---|---|---|
| AUC, absent vs present (pop.-weighted) | **0.990** | 0.985-0.995 | 0.947 | |
| precision of `absent` at tau (pop.-weighted) | **0.978** | 0.959-0.995 | 0.924 | CONTINUE >= 0.80 |
| recall of `absent` at tau | 0.733 | 0.676-0.788 | 0.721 | target 0.67 |
| discordant-street AUC | **0.912** (146 faces) | 0.869-0.950 | 0.844 (145) | CONTINUE >= 0.80 |
| side-swap null, discordant AUC | **0.088** | 0.050-0.131 | 0.158 | collapses if <= 0.55 |
| discordant AUC minus swap null | 0.825 | 0.738-0.900 | 0.685 | STOP if <= 0.05 |
| AUC minus way-type prior | **0.402** | 0.366-0.438 | 0.356 | beats if CI > 0 |
| coverage | **0.984** | 0.969-0.996 | 0.976 | STOP < 0.50 |

Every CONTINUE clause holds and no STOP clause does. Unlike the segmentation arm, the
discordant AUC's CI lower bound (0.869) also clears 0.80.

### The comparison: **BETTER**

On the 496 test faces both arms observe (one paired bootstrap, 2,000 reps, seed 20261127):

| | Gemini | segmentation | difference (Gemini - seg.) | 95% CI | rule |
|---|---|---|---|---|---|
| weighted AUC | 0.990 | 0.947 | **+0.043** | +0.024 to +0.066 | lower bound > -0.02: yes |
| discordant AUC | 0.912 | 0.844 | **+0.069** | +0.013 to +0.127 | CI above 0: yes |

P1 (the generic prompt) won dev, so BETTER is not labelled exploratory. The segmentation
arm's numbers inside this bootstrap reproduce PR 201's `metrics.json` exactly (points and
CIs), which checks that the two arms were resampled the same way.

### Reported, not decisive

| row (496 paired test faces, pop.-weighted) | precision of `absent` | recall |
|---|---|---|
| Gemini at its dev tau (0.0575) | 0.978 | 0.739 |
| segmentation at its dev tau (0.0305) | 0.923 | 0.720 |
| ensemble: `absent` only when both say absent | 0.983 | 0.570 |
| second model, `gemini-3.8-flash` / P1 at its dev tau 0.020 (all its 502 observed test faces) | 0.978 | 0.734 |

- **The two arms sit at nearly the same recall** (0.74 vs 0.72), so the precision gap is a
  like-for-like comparison here, not an artefact of different operating points.
- **Ties.** Gemini's 501 face scores take 52 distinct values in `face_scores.csv`
  (`metrics.json` says 53, because it counts the unrounded scores, and two of them differ only
  by float noise); 3 faces sit exactly at tau. Flash's coarser scores put **92 of its 502
  observed faces exactly at its tau (0.02)**: on each of them the 75th-percentile view says
  `no` at 98 (only 2 of the 92 have every view at `no` 98). Its precision / recall row counts
  those ties as `absent`, as pre-registered; counted as present, its recall would fall to about
  0.37. Flash's row rests on that tie rule.
- **Flash is close to Neon**: AUC 0.986, discordant AUC 0.905 (497 faces both arms observe:
  segmentation 0.947 / 0.844), at about one-sixth of the cost per view. No interval was computed
  for it (reported leg).
- **The ensemble** buys almost no precision (0.978 -> 0.983) for a large recall loss.
- **Errors at each arm's own tau, paired faces.** Segmentation makes 80 errors (69 missed
  absent faces, 11 false `absent`); Gemini gets 49 of them right, 41 of the 69 misses and 8 of
  the 11 false `absent`s. Gemini makes 71 errors on the same faces (66 missed, 5 false
  `absent`; 69 and 5 over all its observed faces), and segmentation gets 40 of those right.
  The arms miss different faces; Gemini's gain is mostly fewer false `absent`s (11 -> 5) at
  the same recall. `reported.cross_errors` in `metrics.json` stores the error totals and
  segmentation's split, but not Gemini's own split (66 / 5, and 69 / 5). All of them follow
  from `face_scores.csv`: a test face is a Gemini error when (`gem` <= 0.0575) differs from
  (`truth2` == `none`), a segmentation error when (`seg` <= 0.030465) does. The 80, the 71 and
  the 66 / 5 count paired faces only (`gem` and `seg` both present); the 69 / 5 count every
  face with a `gem` score (74 errors).
- **The side-swap null is not independent evidence here.** Gemini's swap discordant AUC
  (0.088) is exactly 1 minus its discordant AUC (0.912): all 146 observed discordant faces come
  in complete street pairs, so scoring each face with its partner's score gives the complement
  by construction (and "discordant AUC minus swap null" is 2 x AUC - 1). The clause is kept as
  PR 201 defined it; it adds nothing beyond the discordant AUC for this arm.
- **Slices** (test, observed, Gemini): residential (412 faces) AUC 0.994, discordant 0.920, P
  0.98 / R 0.75; secondary (42) P 1.00 / R 0.43; tertiary (41) P 0.88 / R 0.77; primary (6) too
  small. By stratum: discordant faces P 0.90 / R 0.60 (side resolution is the hard part),
  absent-street faces R 0.77, no false `absent` on present-street faces.

### What the errors look like (images not committed)

Rule: the two error lists are Gemini's over all its observed test faces (69 missed, 5 false
`absent`), each sorted by `face_uid`. One `random.Random(20261127)` instance draws
`.sample(missed, 2)` first and then `.sample(false_absent, 2)` (a fresh instance for the second
list draws a different pair). The per-view answers of all 4 faces were read from
`answers_neon_p1_test.csv`, and Claude (the implementing agent, not a human rater) looked at
the views named below.

- **Missed absent faces (69):** SDOT unimproved, Gemini face score just above tau. The two drawn
  faces are `seattle:10830:left` (score 0.15) and `seattle:2197:right` (0.08): four of each
  face's five views say `no` at 85-98, and one says `yes` (75 and 85). The q75 pooling lets that
  one `yes` view lift the face above tau, the same mechanism that PR 201 found for driveways.
  Two views of `10830:left` were looked at. A `no` view (`gsv_q08f7VdCspzcZxHMdZU5jA_10830_left`,
  `no` at 98) shows a gravel parking shoulder with no walkway. The `yes` view that lifted the
  score (`gsv_uFRiWgRIFgURA6d5JMxelA_10830_left`, `yes` at 75) shows a strip of pavers between
  the road and a wooden fence, which reads as a walkway.
- **False `absent` (5, all on discordant streets):** every view says `no` at 95-98. The two drawn
  faces are `seattle:2190:left` and `seattle:22290:left`. The view looked at
  (`gsv_C7KPiDrj1a9nR6ql1Bbrtg_2190_left`) shows a curb edge with dense vegetation right behind
  it and no visible walkway; SDOT counts the face as built, so this may be an overgrown or very
  narrow sidewalk, or a join error.

### All-faces side swap and street mean (the other-side leg, D7; reported, not decisive)

Written 2026-12-06 after the leg, under D7. The 1,635 other-side views (pulled 21:13-21:19 PST, 727,179,772 bytes,
1,635 of 1,635 sha256 match `input_manifest.json.gz`) ran on `gemini-4-neon` / P1 from 21:21 to
22:07 PST: 8 canary calls, then two shards (814 and 813 calls, 38 and 43 minutes in parallel);
0 failures, 0 rate limits, 5 MAX_TOKENS and 9 `cannot_tell` answers (unobserved), about $20.76.
356 of the 357 A/P test faces now have a scored partner (`seattle:5908:right` has one view).

The gate passed: in this bootstrap the segmentation arm reproduces PR 201's swap and street-mean
rows to 6 decimals (`metrics_otherside.json` `reproduces_pr_201`).

| all-faces side-swap AUC (weighted) | faces | Gemini | segmentation | Gemini minus segmentation |
|---|---|---|---|---|
| each arm on the faces it observes | 501 / 496 | 0.874 [0.854, 0.895] | 0.860 [0.832, 0.888] (PR 201's value) | not paired |
| both arms, faces where both observe the face and its partner | 495 | 0.874 [0.853, 0.896] | 0.860 [0.831, 0.888] | +0.014 [-0.013, +0.043] |
| for scale: each arm's own weighted AUC on those 495 faces | 495 | 0.990 [0.984, 0.995] | 0.947 [0.923, 0.967] | |

The street-mean discordant AUC is 0.500 [0.500, 0.500] in both arms (146 and 144 discordant faces),
as it must be by construction (D5). The discordant swap null is unchanged at 0.088 (Gemini) and
0.158 (segmentation).

What this says: on the 495 common faces, the difference (Gemini minus segmentation) in swap
AUC is +0.014 [-0.013, +0.043]. The interval includes 0 and runs from about 1 point in the
segmentation arm's favour to about 4 points in Gemini's, so it shows neither a difference nor
equivalence. In both arms the swap AUC is below the arm's own AUC on the same faces (0.874 vs
0.990; 0.860 vs 0.947). As D7 pre-registered, no conclusion is drawn from the gap between the
arms' swap AUCs.

D8, after scoring (a description error in D7, no number affected): D7 said 12 A test faces have
no other-side GSV view. They do: they are the 12 faces of 6 A streets on which both faces were
sampled, so their partners were already among the 2,367 test views and their swaps already in
PR 203's `face_scores.csv` (a test checks all 164 such swaps are unchanged).

## 4. Caveats

- **SDOT is silver ground truth** (see PR 201), and no human rater has looked at Gemini's
  errors; the two views above were looked at by Claude, not by a person.
- **The prompts were not reviewed by Jon before the run**; P2's extra rules did not help on dev
  for either model.
- **Gemini's scores are coarse** (confidences cluster at 85-100), so tau sits on a small set of
  face-score values; a different dev sample could move it a step.
- **Seattle only, recent Google car imagery, one view geometry.** The same views were used for
  both arms, so the comparison is fair, but neither arm has been tried on Mapillary or Panoramax
  imagery here.
- The all-faces side-swap AUC needs the other-side views. They were run after the results above
  (D7) and are reported in their own subsection; they change no number above. The street-mean
  discordant AUC never needed them: it is 0.5 by construction (D5).
- A model or prompt update on the provider side can change answers; `model_version` is stored with
  every cached response, and the answers CSVs keep each response text and its token counts.

## 5. Replication

```bash
# 1. The exact views the segmentation arm rendered (PR 201's klone work dir), checked against
#    docs/overnight/data/nosidewalk_zeroshot/input_manifest.json.gz; any copy whose sha256 matches works.
#    Default location: D:/data/nosidewalk_zeroshot/views/gsv (set NOSIDEWALK_WORK to change it).
# 2. Calls (google-genai; ADC for a Vertex project; any venv with google-genai >= 2.14 and numpy):
python scripts/nosidewalk_gemini.py run --model neon  --prompt p1 --smoke 4 --leg smoke-neon-p1 --budget 2
python scripts/nosidewalk_gemini.py run --model neon  --prompt p1 --split dev --leg dev-neon-p1 --budget 25
python scripts/nosidewalk_gemini.py run --model neon  --prompt p2 --split dev --leg dev-neon-p2 --budget 25
python scripts/nosidewalk_gemini.py run --model flash --prompt p1 --split dev --leg dev-flash-p1 --budget 8
python scripts/nosidewalk_gemini.py run --model flash --prompt p2 --split dev --leg dev-flash-p2 --budget 8
python scripts/nosidewalk_gemini.py choose                       # -> dev_choice.json
python scripts/nosidewalk_gemini.py run --model neon  --prompt p1 --split test --shard 0/2 --leg test-neon-p1-s0 --budget 40
python scripts/nosidewalk_gemini.py run --model neon  --prompt p1 --split test --shard 1/2 --leg test-neon-p1-s1 --budget 40
python scripts/nosidewalk_gemini.py export --model neon --prompt p1 --split test
python scripts/nosidewalk_gemini.py run --model flash --prompt p1 --split test --leg test-flash-p1 --budget 12
python scripts/nosidewalk_gemini.py ledger                       # copies the per-leg ledgers in (not PR 205's test-other-* legs)
# 3. Scoring and the figure, from the committed files alone (no network):
python scripts/nosidewalk_gemini.py score                        # reproduces metrics.json, face_scores.csv
python scripts/nosidewalk_gemini.py figures                      # reproduces figures/ byte for byte
# 4. The other-side leg (D7). verify-views, export, ledger and score need no network; the run calls do.
python scripts/nosidewalk_gemini_otherside.py verify-views       # 1,635 of 1,635 vs input_manifest.json.gz
python scripts/nosidewalk_gemini_otherside.py run --leg test-other-neon-p1-canary --limit 8 --budget 2 --stop-after 2026-12-07T05:00:00-08:00
python scripts/nosidewalk_gemini_otherside.py run --leg test-other-neon-p1-s0 --shard 0/2 --budget 18 --stop-after 2026-12-07T05:00:00-08:00
python scripts/nosidewalk_gemini_otherside.py run --leg test-other-neon-p1-s1 --shard 1/2 --budget 18 --stop-after 2026-12-07T05:00:00-08:00
python scripts/nosidewalk_gemini.py export --model neon --prompt p1 --split test-other
python scripts/nosidewalk_gemini_otherside.py ledger             # -> usage_ledger_otherside.jsonl
python scripts/nosidewalk_gemini_otherside.py score              # reproduces metrics_otherside.json, face_scores_otherside.csv
```

**Order matters for PR 203's `ledger` (step 2).** It reads every `*.jsonl` in the ledger
directory, so run it before the other-side legs' per-leg files (`test-other-*.jsonl`) exist, or
move those files aside by hand first. Run afterwards, it writes 185 rows instead of 147 into PR
203's `usage_ledger.jsonl` (the other-side leg's 38 rows added), and
`tests/test_nosidewalk_gemini_otherside.py::test_pr_203_artifacts_are_unchanged` then fails.
The committed file is PR 203's; the other-side rows live in `usage_ledger_otherside.jsonl`.

Run on Windows 11 with google-genai 2.14.0 (calls) and Python 3.12 / numpy / matplotlib 3.11.2
(scoring). Raw responses are cached one file per (model, config sha, view) under
`gemini_cache/`, outside the repo, so a re-run of a leg makes no calls; the committed answers
CSVs carry every response's text, finish reason and token counts. Re-running the calls
themselves need not reproduce the answers exactly (provider-side model updates), which is why
the answers are committed.

### Where each number lives

| number | file | key / column |
|---|---|---|
| dev table, primary, tau, second model | `data/nosidewalk_gemini/dev_choice.json` | `table`, `primary`, `tau`, `second`, `tau_second` |
| Gemini verdict and clauses | `data/nosidewalk_gemini/metrics.json` | `gemini_verdict`, `gemini_clauses` |
| Gemini test metrics + CIs | same | `point.gem_*`, `ci95.gem_*` |
| paired comparison + CIs, verdict | same | `point.paired_*`, `point.diff_*`, `ci95.diff_*`, `comparison` |
| segmentation inside the same bootstrap | same | `point.seg_*`, `ci95.seg_*` |
| precision / recall at own tau, ensemble, ties, cross errors | same | `reported` |
| second model | same | `second_model` |
| slices | same | `slices` |
| per-face scores, both arms | `data/nosidewalk_gemini/face_scores.csv` | `seg`, `gem`, `gem_swap`, `gem2` |
| per-view answers | `data/nosidewalk_gemini/answers_<model>_<prompt>_<split>.csv` | `answer`, `confidence`, `p_present`, `finish_reason` |
| tokens, cost, wall time per leg | `data/nosidewalk_gemini/usage_ledger.jsonl` | `kind: leg_summary` rows (sum `kind: chunk` rows for spend) |
| the figure and its data | `data/nosidewalk_gemini/figures/` | `auc_comparison.{png,svg,csv}` |
| all-faces swap AUC, both arms, common set, difference; street-mean discordant AUC (D7) | `data/nosidewalk_gemini/metrics_otherside.json` | `point.*`, `ci95.*`, `reproduces_pr_201`, `partner_faces` |
| per-face swap and street-mean scores, both arms (D7) | `data/nosidewalk_gemini/face_scores_otherside.csv` | `gem_swap`, `gem_street_mean`, `seg_swap`, `seg_street_mean` |
| other-side answers, tokens, cost (D7) | `answers_neon_p1_test-other.csv`, `usage_ledger_otherside.jsonl` | as above |
