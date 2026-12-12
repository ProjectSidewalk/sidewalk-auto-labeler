# NoSidewalk: Claude as a teacher (pilot, Seattle vs SDOT)

Part of #220. Study slug `nosidewalk_claude`. Code: `scripts/nosidewalk_claude.py`; small data:
`docs/overnight/data/nosidewalk_claude/`. Written by Claude Opus 5.5 (`claude-opus-5-5`).
Approved by Jon Froehlich (2026-12-12): a hard cap of $50, paid from the claude20 account's API
credit.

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
- No call or batch starts after 2026-12-17 12:00 PST, before the credit expires.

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
