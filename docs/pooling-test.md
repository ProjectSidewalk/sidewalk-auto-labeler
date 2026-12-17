# Pooling test: can a face score other than q75 find partial NoSidewalk faces without breaking Seattle? (issue 246)

**Status: SUPERSEDED, 2026-12-17. Never frozen, never scored.** Jon chose target (a), whole faces only, after
Gemini 4 Neon (high) checked the three decisions below (`docs/data/band_oracle/neon_review_2026-12-17_decisions.json`).
That review found two fatal problems with this draft. Gap localization is ill-posed on the 5-pano, ±15 m band
geometry, and reusing Seattle's 509 test faces as held-out partial-face truth breaks held-out discipline. It
also found that this draft's Seattle non-regression bar would fail a pooler for flagging partial faces, because
SDOT truth counts them as present. The follow-up is the whole-face study, `docs/whole-face.md`. The text below is
kept as written.
It follows `docs/band-oracle.md` (sections 8 and 9) and takes in Gemini 4 Neon's review of those results.
Written by Claude Opus 5.5 (`claude-opus-5-5`).

## Decisions for Jon before freezing

1. **Target.** Should NoSidewalk call a face *absent* when only part of it lacks sidewalk? This is
   #208's truth rule, and here it is a product question. If the answer is no, the gain this test looks for is
   not wanted, and the test reduces to the Seattle non-regression check alone.
2. **Held-out data.** The partial-face gain cannot be tested on any street already inspected: the 18 discordant
   streets, and so #208's test split. Options:
   - **(a)** spend #208's **confirmation set**, about 49 Laurens streets audited after the 2026-12-09
     snapshot. It is one-shot by #208's rules, and Neon advised keeping it for a final frozen pipeline.
   - **(b)** have streets with partial faces newly audited in a city with no NoSidewalk study yet. That costs
     your audit time (single rater).
   - **(c)** both: (b) for this test, (a) kept for the final pipeline. **Recommended.**
3. **Arms.** One primary challenger, or two (q25 and the per-view call)? Two halves the alpha per comparison.
   **Recommended: q25 primary**, because it is threshold-free and was pre-registered in the oracle study, where
   it was already best on Mapillary. The per-view call is secondary.

## Design (proposed)

**Arms**, on the same segmenter output (Mask2Former-Vistas `walk_share`, the committed band):
- **A, q75** (current).
- **B, q25** of the per-view shares (threshold-free).
- **C, per-view call then mean:** each view is a 1 when its share is ≥ the arm's Seattle dev tau (frozen,
  0.0305), then the calls are averaged.
- **Secondary only:** raw mean, min; EoMT-DINOv3-ADE under B and C.

Nothing is fitted on any street used here. Each arm's face threshold, for the operating-point readings only, is
fitted on **Seattle dev** by #201's recall-0.67 rule, as for q75.

**Datasets:**
- **Seattle test** (#201, 509 faces, GSV; Mapillary as a variant). SDOT truth counts partial faces as
  present, so Seattle measures **non-regression**, not gain.
- **Held-out partial-face set** (decision 2), with #208's truth rules and pano/view pipeline, frozen before any
  view is segmented. This measures **gain**.
- **Laurens test AA and PP faces** (uninspected), as a further non-regression check. AP streets are reported but
  marked contaminated.

**Primary readings:**
- **Gain (held-out set, per source):** paired discordant AUC(B) − AUC(A), with a street-cluster bootstrap CI.
  Reported beside the strict within-street win/tie/loss counts, split into full and partial faces, since ties
  are not wins.
- **Non-regression (Seattle test, GSV):**
  - weighted AUC(B) ≥ AUC(A) − 0.02;
  - precision of `absent` at the dev tau ≥ A's − 0.05;
  - discordant AUC ≥ A's − 0.03.
- **Adopt B** only if the gain CI is wholly above 0 **and** every non-regression bar holds. C is read the same
  way as a secondary.

**Controls:**
- the side-swap and street-mean controls, as in #208;
- stratification by `truth_mid`, to exclude faces whose labels are all at block ends (inside the 12 m end buffer);
- full vs partial absent faces, reported separately;
- the score scale per source: Seattle Mapillary sits 15× lower, so no tau crosses sources.

**Kept separate, not part of this test:** band geometry (the 3 m near edge for curb-tight sidewalks, and the band
reaching past the 12 m end buffer into cross streets). These are ablations of their own, because changing them
alongside pooling would confound the two.
