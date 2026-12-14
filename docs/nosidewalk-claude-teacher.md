# NoSidewalk: Claude as a teacher (pilot, Seattle vs SDOT)

Part of #220. Study slug `nosidewalk_claude`. Code: `scripts/nosidewalk_claude.py`; small data:
`docs/overnight/data/nosidewalk_claude/`. Written by Claude Opus 5.5 (`claude-opus-5-5`).
Approved by Jon Froehlich (2026-12-12): a hard cap of $50, paid from a Claude subscription's
monthly API credit.

**Result in brief** (test, 2,367 views, the same views and prompt as #203; section 2):

- Opus 5.5 and Sonnet 5.5 at effort low match Gemini 4 Neon as per-side judges: weighted AUC
  0.991 and 0.989 vs 0.990, both non-inferior to Neon under the pre-registered margins; Haiku 5.5
  is behind (0.974; WORSE than both Gemini models on discordant AUC under #203's rule).
- **The pre-registered teacher rule picks Sonnet 5.5**: the cheapest model that is non-inferior
  to Neon, at **$1.85 per 1,000 views** in batches (Opus $3.74, Haiku $0.09). Sonnet's dev tau
  also lands at a much higher recall on test (0.90 at precision 0.965).
- Claude and Gemini agree on 92-95% of views (Opus vs Neon kappa 0.91). Where Sonnet and Neon
  agree on a face (90% of faces), the consensus `absent` call has precision 0.982 at recall 0.885.
- 0 refusals, 0 `max_tokens`, 0 unparsed answers in 8,469 calls. Total spend **$16.20** (from
  `usage`, list prices).

## 1. Pre-registration (committed before any API call)

**Question.** Asked #203's frozen P1 about the same per-face views Gemini answered, how good are
Claude's per-side answers as **teacher labels**, against SDOT truth and against Gemini? Under
#220's design principle (2026-12-12), production runs on our own or open-weight models; Claude,
like Gemini, can only label views to train or distil the deployable arms (D, O) and serve as a
ceiling. The pilot decides whether Claude, paid from monthly API credit, can be that teacher.

**Views.** The 2,793 GSV views of #203 (dev 426, test 2,367), each the exact 1024 px JPEG the
segmentation arm read. All 2,793 were re-checked against PR 201's `input_manifest.json.gz`
(sha256 and byte length) before this commit: 2,793 match.

**Models.** `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, through the official
`anthropic` Python SDK (2.20.0) on the first-party API.

**Request (identical for every call).**
- One user message: the image (stored bytes, base64 `image/jpeg`), then the P1 text from
  `scripts/nosidewalk_gemini.py` byte for byte (sha256 `b6e9c757...e72ab`, P1 plus #203's
  output instruction). No system prompt.
- Structured outputs: `output_config.format` is a JSON schema with `sidewalk` in
  {yes, no, cannot_tell} and `confidence` an integer, no extra keys. A confidence outside 0-100
  fails #203's parser and leaves the view unobserved.
- `output_config.effort` = `low` for all three models. Thinking is left at each model's default
  (adaptive; it cannot be disabled on Opus 5.5). No `temperature`, no `tool_choice`, no tools.
  `max_tokens` 16,384 (#203's output cap).
- **Effort change clause (dev only).** If the pilot leaves more than 10% of a model's 30 views
  unobserved (`max_tokens`, refusal, no parse), that model moves to `medium` before dev, recorded
  as an amendment. No other effort change; dev scores do not change effort.

**Score mapping, pooling, threshold: unchanged from #203** (reused code, not reimplemented).
`p_present` = confidence/100 for `yes`, 1 - confidence/100 for `no`. A `cannot_tell`, a
response that does not parse, or a `stop_reason` other than `end_turn` (`refusal`,
`max_tokens`) leaves the view unobserved; `stop_reason` is read before any content. Faces pool
by the 75th percentile of at least 2 observed views; `absent` when the score is <= tau, compared
at 6 decimals (`ng.absent`).

**Splits.**
1. **Pilot:** 30 seeded dev views per model (`random.Random(20261127).sample` of the dev list),
   synchronous calls. Used only for tokens, cost per view, failure modes and the effort clause.
   Pilot answers are not scored; dev re-runs those views in the batch.
2. **Dev:** all 426 dev views per model, Message Batches API. Per model, tau =
   `threshold_for_recall` at 0.67 on its own observed dev faces (#203's rule). `dev_choice.json`
   with the taus is **committed and pushed before any test request**.
3. **Test:** all 2,367 test views per model, batches, read once.

**Metrics (test), per Claude model, beside `gemini-4-neon` / P1 and `gemini-3.8-flash` / P1 from
#203's committed answers on the identical views, with Gemini at its own frozen tau (0.0575,
0.020).** One stratified cluster bootstrap (#201's `bootstrap`, streets resampled within
stratum, 2,000 reps, seed 20261127) computes all arms on each resample.
- Population-weighted AUC (absent vs present); discordant-street AUC ("one-sided street
  agreement", #201/#203); precision and recall of `absent` at the model's dev tau; coverage;
  #201's CONTINUE / STOP / INCONCLUSIVE rule, reported per model.
- **Against Gemini, paired** on faces both arms observe: difference in weighted AUC and in
  discordant AUC, Claude minus Neon and Claude minus Flash, with CIs; #203's BETTER / WORSE /
  NOT SHOWN rule; and **non-inferior to Neon** when the weighted-AUC difference's CI lower bound
  is above -0.02 and the discordant-AUC difference's CI lower bound is above -0.05.
- **Agreement** (teachers that agree are more trustworthy labels): per view, the share of
  identical yes/no answers and Cohen's kappa on views both arms answer yes/no; per face, the
  share of identical `absent` calls at each arm's own tau, kappa, Spearman correlation of face
  scores, and the precision and recall of the consensus (faces where both agree). For every pair
  that includes a Claude model.
- **Cost:** from `response.usage` of every call at Anthropic list prices (Opus 5.5 $4 / $20,
  Sonnet 5.5 $2 / $10, Haiku 5.5 $0.10 / $0.50 per M input / output tokens; thinking is billed
  inside output tokens; batches at 50%). Per view and per 1,000 views at batch prices, and the
  pilot's synchronous price.
- **Refusals and failures:** counts of `refusal` (with category), `max_tokens`, unparsed
  `end_turn`, `cannot_tell`, and batch request errors or expiries.

**Teacher rule (decides the recommendation).** A model is *teacher-grade* when, on test,
precision at tau >= 0.90, weighted AUC >= 0.95, discordant AUC >= 0.80, and refusals +
`max_tokens` + unparsed answers <= 2% of its views. The recommended teacher is the cheapest
teacher-grade model per view (batch price) that is non-inferior to Neon; if none is, the
teacher-grade model with the highest weighted AUC, labelled "below Neon"; if none is
teacher-grade, no Claude model is recommended. Ensembles (e.g. Claude and Neon agreeing) are
reported, exploratory.

**Budget plan.** Cap $50, abort at **$45** cumulative, estimated from `usage` and tracked in a
ledger outside the repo (copied in at the end).
- Planning estimate (about 1,500 input and 300 output tokens per view, unverified until the
  pilot): batch cost per view Opus ~$0.006, Sonnet ~$0.003, Haiku ~$0.0002, so dev + test for all
  three ~$26, plus ~$0.6 of pilot.
- Pilot: a call starts only if spent + in-flight worst cases + its own worst case (16,384 output
  tokens) stays under $45.
- After the pilot, cost per view is extrapolated per model; a model whose dev + test would not fit
  under $45 with the others is dropped (Opus first, as the dearest), recorded as an amendment.
- Batches go in chunks of about 260 views (under 150 MB each). Before each chunk: spent + (views x
  the model's pilot mean synchronous cost x 0.5 x 2) must stay under $45, or the run stops.
- Order: dev for Haiku, Sonnet, Opus; then test in the same order, so an abort costs the dearest
  model's test leg first.
- No call or batch starts after 2026-12-17 12:00 PST.

**Not done here:** Mapillary or other cities, P2, other effort levels (except the clause above),
the other-side views (#205's D7), server-side refusal fallbacks (the Batches API rejects them;
refusals are counted instead).

### Dev result and the frozen taus (committed before any test request)

Dev: 91 faces, 426 views per model, Message Batches API, 2026-12-12. Every request ended
`end_turn`; `cannot_tell` answers: Haiku 8, Sonnet 2, Opus 1 (unobserved). Weighted and
discordant AUC on the 89 dev faces that all five arms observe (`dev_choice.json`):

| arm | weighted AUC | discordant AUC | coverage | dev tau (recall 0.67) |
|---|---|---|---|---|
| claude-opus-5-5 | 0.995 | 0.952 | 0.989 | **0.20** |
| claude-sonnet-5-5 | 0.991 | 0.929 | 0.989 | **0.28** |
| claude-haiku-5-5 | 0.981 | 0.901 | 0.978 | **0.365** |
| gemini-4-neon / P1 (#203) | 0.985 | 0.880 | 0.989 | 0.0575 |
| gemini-3.8-flash / P1 (#203) | 0.975 | 0.862 | 0.989 | 0.020 |

The Gemini taus recomputed here equal #203's frozen values, a check that the reused code
reads the same data. Dev is small (28 discordant faces), so this says little about test.
**Frozen for test:** tau 0.20 (Opus), 0.28 (Sonnet), 0.365 (Haiku); Gemini at #203's taus.
Dev spend: $2.43 (all three models), $2.77 cumulative with the pilot.

## Amendments (dated)

- **A1, 2026-12-12, after the pilot, before dev.** 90 synchronous pilot calls, all `end_turn`,
  all parsed (30 of 30 observed per model), $0.343 in all. Mean input 1,749 tokens per view for
  every model; mean output 22 (Haiku), 20 (Sonnet), 28 (Opus, max 175) tokens, so at effort low
  the models barely think. Synchronous cost per view: Haiku $0.00019, Sonnet $0.0037, Opus
  $0.0076. Extrapolated to dev + test at batch prices: Haiku ~$0.26, Sonnet ~$5.2, Opus ~$10.5,
  about $16 in all, well under the $45 abort line. So: **no effort change, and all three models
  run on dev and test.**
- **A2, 2026-12-12, implementation (no request parameter changed).** After the first dev chunk,
  `batch` was changed to submit every chunk of a leg first and then collect them (7c5c1aa), so
  the chunks run in parallel. Each submission is guarded by spent + the estimates of chunks not
  yet collected. The dev run was stopped while it waited on its first batch and resumed; the
  resume collected that batch and submitted nothing twice. Every cached record carries the same
  config sha256.
- **A3, written after scoring (wording only).** Two phrases in section 1 were reworded for a
  public repo: the account that pays ("a Claude subscription's monthly API credit") and the
  deadline line. No rule changed.

<!-- RESULTS BELOW ARE WRITTEN AFTER THE PRE-REGISTRATION ABOVE -->

## 2. Results (test; taus fixed on dev)

**What ran** (2026-12-12, PST; commit times from git, call times from the ledger and batch
state files). Pre-registration 51b95a9 committed at 07:03:58 and pushed; pilot, 90 synchronous
calls, answers returned 07:04:17-07:05:09; A1 committed 07:05:26. Dev: 6 batches submitted
07:06:31-07:23:36, last result collected 07:26:10. Taus committed and pushed in bb1dd8d at
07:26:59; test: 27 batches of 258-268 views submitted 07:28:03-07:53:09, collected by 07:55:27.
Every one of the 8,379 batch requests succeeded: no request errors, expiries or cancellations.

### Per model, beside Gemini on the identical faces

Population-weighted, 95% CIs from one stratified street bootstrap (2,000 reps, seed 20261127)
that computes all five arms on each resample (`metrics.json`, `point` and `ci95`). "One-sided
streets" is the discordant-street AUC: on streets where SDOT has a sidewalk on one side only,
how often the absent side scores lower.

| arm | tau (dev) | weighted AUC | one-sided streets (disc. AUC) | precision at tau | recall at tau | coverage | #201 rule |
|---|---|---|---|---|---|---|---|
| claude-opus-5-5 | 0.20 | **0.991** [0.984, 0.996] | 0.899 [0.850, 0.942] | 0.976 [0.955, 0.995] | 0.675 [0.616, 0.734] | 0.986 | CONTINUE |
| claude-sonnet-5-5 | 0.28 | **0.989** [0.981, 0.995] | 0.895 [0.846, 0.939] | 0.965 [0.945, 0.982] | **0.903** [0.868, 0.936] | 0.986 | CONTINUE |
| claude-haiku-5-5 | 0.365 | 0.974 [0.962, 0.985] | 0.859 [0.806, 0.906] | 0.944 [0.863, 0.995] | 0.596 [0.536, 0.657] | 0.980 | CONTINUE |
| gemini-4-neon / P1 (#203) | 0.0575 | 0.990 [0.985, 0.995] | 0.912 [0.869, 0.950] | 0.978 [0.959, 0.995] | 0.733 [0.676, 0.788] | 0.984 | CONTINUE |
| gemini-3.8-flash / P1 (#203) | 0.020 | 0.986 [0.978, 0.992] | 0.905 [0.856, 0.947] | 0.978 [0.958, 0.995] | 0.734 [0.679, 0.787] | 0.986 | (reported) |

The Neon row reproduces #203's `metrics.json` (0.990 / 0.912 / 0.978 / 0.733, coverage 0.984),
and Flash's reproduces #203's second-model row, so the reused code scores the Gemini answers as
#203 did. The arms sit at different recalls because each tau was fixed on 91 dev faces; Sonnet's
dev tau happens to land at recall 0.90 on test, Opus's at 0.68. AUC is the like-for-like number.

### Paired against Gemini (Claude minus Gemini, faces both observe)

| pair | faces | weighted AUC diff | discordant AUC diff | #203 rule | non-inferior to Neon |
|---|---|---|---|---|---|
| Opus vs Neon | 501 | +0.001 [-0.005, +0.006] | -0.013 [-0.046, +0.018] | NOT SHOWN | **yes** |
| Sonnet vs Neon | 501 | -0.002 [-0.006, +0.003] | -0.017 [-0.049, +0.015] | NOT SHOWN | **yes** |
| Haiku vs Neon | 499 | -0.016 [-0.026, -0.007] | -0.055 [-0.097, -0.019] | **WORSE** | no |
| Opus vs Flash | 502 | +0.005 [-0.003, +0.013] | -0.006 [-0.039, +0.027] | NOT SHOWN | |
| Sonnet vs Flash | 502 | +0.003 [-0.003, +0.008] | -0.010 [-0.039, +0.020] | NOT SHOWN | |
| Haiku vs Flash | 499 | -0.012 [-0.021, -0.003] | -0.049 [-0.090, -0.013] | **WORSE** | |

Opus and Sonnet are statistically indistinguishable from both Gemini models; their intervals
rule out a weighted-AUC deficit larger than 0.006 against Neon. Haiku is measurably worse.

### Agreement between teachers

Per view: share of identical yes/no answers on views both arms answered yes or no, and Cohen's
kappa. Per face: share of identical `absent` calls at each arm's own tau, kappa, Spearman
correlation of face scores, and the precision / recall of the consensus (faces where both
agree) against SDOT.

| pair | views: agree / kappa | faces: agree / kappa | Spearman | consensus faces | consensus P / R |
|---|---|---|---|---|---|
| Opus ~ Neon | **0.953 / 0.906** | 0.898 / 0.778 | 0.932 | 450 of 501 | 0.989 / 0.748 |
| Sonnet ~ Neon | 0.923 / 0.846 | 0.898 / 0.793 | 0.926 | 450 of 501 | 0.982 / **0.885** |
| Haiku ~ Neon | 0.908 / 0.815 | 0.850 / 0.665 | 0.870 | 424 of 499 | 0.988 / 0.731 |
| Opus ~ Flash | 0.899 / 0.799 | 0.902 / 0.788 | 0.919 | 453 of 502 | 0.984 / 0.750 |
| Sonnet ~ Flash | 0.915 / 0.827 | 0.894 / 0.785 | 0.922 | 449 of 502 | 0.978 / 0.893 |
| Haiku ~ Flash | 0.858 / 0.719 | 0.862 / 0.692 | 0.881 | 430 of 499 | 0.982 / 0.726 |
| Sonnet ~ Opus | 0.936 / 0.872 | 0.873 / 0.739 | 0.954 | 438 of 502 | 0.981 / 0.874 |
| Haiku ~ Opus | 0.918 / 0.835 | 0.868 / 0.697 | 0.906 | 433 of 499 | 0.987 / 0.680 |
| Haiku ~ Sonnet | 0.898 / 0.796 | 0.822 / 0.633 | 0.900 | 410 of 499 | 0.983 / 0.867 |

Face-level agreement is lower than view-level partly because each arm's tau sits at a different
recall (Sonnet's call set is much larger than Opus's). Consensus labels are a little cleaner than
either teacher alone (precision 0.98-0.99 against 0.965-0.978) at the cost of dropping the
10-18% of faces where the teachers disagree (exploratory, as pre-registered).

### Cost, refusals and failures

From `usage` on every call (`usage_ledger.jsonl`), Anthropic list prices, batches at 50%.
Every view is about 1,749 input tokens (the 1024 px JPEG plus the prompt) for all three models.

| model | output tokens per view (mean / max) | batch USD per view | per 1,000 views (batch) | per 1,000 views (synchronous, pilot) | refusals | `max_tokens` | unparsed | `cannot_tell` (test) |
|---|---|---|---|---|---|---|---|---|
| claude-opus-5-5 | 24 / 315 | $0.00374 | **$3.74** | $7.55 | 0 | 0 | 0 | 3 |
| claude-sonnet-5-5 | 19 / 24 | $0.00185 | **$1.85** | $3.70 | 0 | 0 | 0 | 2 |
| claude-haiku-5-5 | 25 / 453 | $0.000094 | **$0.09** | $0.19 | 0 | 0 | 0 | 41 |
| gemini-4-neon (#203, Vertex, not batched) | ~650 (mostly thinking) | | ~$14 | | | 21 of 2,793 views | | 3 |
| gemini-3.8-flash (#203, Vertex, not batched) | ~325 | | ~$2 | | | 0 | | |

At effort low the Claude models answer with almost no thinking (about 20-25 output tokens), so
input dominates the bill. Gemini's prices are #203's estimates for synchronous calls; a Gemini
batch price was not measured here.

| spend | USD |
|---|---|
| pilot (90 synchronous calls) | 0.34 |
| dev (3 x 426 views, batches) | 2.42 |
| test (3 x 2,367 views, batches) | 13.43 |
| **total** | **16.20** of the $50 cap |

The dollars are estimates from `usage` at list prices; they have not been reconciled with the
Console's billing page.

## 3. Recommendation

**Teacher rule (pre-registered): Sonnet 5.5.** All three models are teacher-grade (precision at
tau >= 0.90, weighted AUC >= 0.95, discordant AUC >= 0.80, no failures). Opus and Sonnet are
non-inferior to Neon; Sonnet is the cheaper per view (`metrics.json` `teacher_rule`).

For distillation into our own detector (D) and an open-weight VLM (O):

1. **Default teacher: `claude-sonnet-5-5`, effort low, batches.** About $1.85 per 1,000 views,
   Neon-level ranking, and the highest recall at its frozen tau. **About 54,000 views per $100.**
   With roughly 4.6 views per street side (this study's sampling), that is about 11,600 street
   sides per $100.
2. **Ensemble for clean labels: Sonnet + Neon consensus**, where Gemini answers already exist:
   precision 0.982 at recall 0.885 on the 90% of faces where they agree, the disagreements
   kept out of training or sent to a human. Where no Gemini answer exists, Sonnet + Opus consensus
   (0.981 / 0.874 on 87% of faces) costs $5.59 per 1,000 views; use it for the evaluation set
   rather than bulk labels.
3. **Not Haiku as the teacher.** At $0.09 per 1,000 views it could label about 1 million views
   per $100, but it is measurably worse than both Gemini models on one-sided streets, and its
   labels would teach the student its errors. It may serve as a cheap pre-filter (e.g. to find
   candidate absent sides for a stronger teacher), which was not tested here.
4. **Opus 5.5** buys nothing measurable over Sonnet here at twice the price (paired intervals
   overlap; Opus agrees with Neon most closely, kappa 0.91 per view).

## 4. Caveats

- **SDOT is silver truth**, and Seattle with recent Google car imagery and one view geometry is
  the easy case (#209 and #216 show the rural and Mapillary cases are harder). A teacher chosen
  here should be re-checked on Laurens or Columbus views before it labels rural training data.
- **One prompt, one effort level.** P1 and effort low were fixed in advance; neither was tuned.
- **Taus come from 91 dev faces**, so each arm's operating point is noisy (Sonnet's recall
  0.90 vs Opus's 0.68 is mostly tau placement, not model quality). The AUCs are the comparison.
- **Claude's confidences are coarse**, as Gemini's are: 22-28 distinct values per model on test,
  most at 72-97 (Opus's most common are 88, 72 and 95). Tau sits on a small set of face-score
  values.
- **Model updates** on the provider side can change answers; every response is cached outside
  the repo and the answers CSVs keep each response's text and token counts.
- No human rater has looked at Claude's errors.

## 5. Replication

```bash
# Views: #203's 2,793 GSV views under D:/data/nosidewalk_zeroshot/views/gsv (NOSIDEWALK_WORK).
python scripts/nosidewalk_claude.py verify-views                 # 2,793 of 2,793 vs input_manifest.json.gz
# Calls (anthropic SDK; ANTHROPIC_API_KEY scoped to the command). Raw responses are cached under
# $NOSIDEWALK_WORK/claude_cache, so a re-run makes no call for a view already answered.
python scripts/nosidewalk_claude.py pilot --model haiku          # likewise sonnet, opus
python scripts/nosidewalk_claude.py batch --model haiku --split dev    # likewise sonnet, opus
python scripts/nosidewalk_claude.py choose                       # -> dev_choice.json (commit before test)
python scripts/nosidewalk_claude.py batch --model haiku --split test   # likewise sonnet, opus
python scripts/nosidewalk_claude.py ledger                       # -> usage_ledger.jsonl
# Scoring, from the committed files alone (no network):
python scripts/nosidewalk_claude.py score                        # -> metrics.json, face_scores.csv
```

Run on Windows 11, Python 3.12, `anthropic` 2.20.0, numpy. `score` reads #203's committed Gemini
answers and `dev_choice.json` for the Gemini arms.

### Where each number lives (`docs/overnight/data/nosidewalk_claude/`)

| number | file | key |
|---|---|---|
| dev table, taus | `dev_choice.json` | `table`, `taus` |
| test metrics and CIs, all five arms | `metrics.json` | `point.<arm>_*`, `ci95.<arm>_*` |
| paired differences vs Gemini, rule labels | same | `point.<claude>_vs_<gemini>_*`, `comparison_with_gemini` |
| #201 verdict per model | same | `verdict_201_rule` |
| agreement | same | `agreement.view`, `agreement.face` |
| refusals and failures | same | `failures` |
| cost | same | `cost` |
| teacher rule | same | `teacher_rule` |
| per-face scores, all five arms | `face_scores.csv` | `opus`, `sonnet`, `haiku`, `neon`, `flash` |
| per-view answers | `answers_<model>_p1_<split>.csv` | `stop_reason`, `answer`, `confidence`, `p_present`, tokens, `usd` |
| tokens and USD per call | `usage_ledger.jsonl` | `kind: call` rows |
