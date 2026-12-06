# NoSidewalk per block face: a Gemini arm beside the segmentation arm (Seattle vs SDOT)

Study slug `nosidewalk_gemini`, stacked on the zero-shot segmentation study
(`docs/overnight/nosidewalk_zeroshot.md`, PR 201). Plan reviewed and approved by Jon Froehlich
2026-12-06 (PR 201 comment 7460595217). Code: `scripts/nosidewalk_gemini.py`; small data:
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

Dev: 91 faces, 426 views per configuration, run 2026-12-06 08:35-09:10 PST. Every configuration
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
- Neon's dev face scores take only 22 distinct values on 89 faces (coarse confidences), which is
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
  the dev legs showed about 5 Neon calls per minute per process. Neither changes any answer.
- **D3, 2026-12-06, pricing.** Neon's price ($3.00 / $15.00 per M tokens, thinking billed as
  output) was read on Google's AI Studio pricing page on 2026-12-06; the Vertex AI pricing page
  did not render its table that day. Flash uses RampNet's `pricing.py` ($0.75 / $3.75, read
  2026-11-08, re-read 2026-12-06). Token counts are the durable record; dollars are estimates.

<!-- RESULTS BELOW ARE WRITTEN AFTER THE PRE-REGISTRATION ABOVE -->
