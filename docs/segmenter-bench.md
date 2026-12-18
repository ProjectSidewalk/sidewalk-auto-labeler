# Segmenter bench for the zero-shot NoSidewalk arm (issue 246, R2a)

**Issue:** [#246](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/246) (R2a). This bench builds on
[#201](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/201), `docs/overnight/nosidewalk_zeroshot.md`,
and [#208](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/208), `docs/nosidewalk-laurens.md`.

**Code:**
- `scripts/segmenter_bench.py`, run on klone by `scripts/segmenter_bench_klone.sh`.
- Scored by the two studies' own `score` commands, unchanged.

**Status:** pre-registered 2026-12-16, before any arm was scored. Smoke runs on 8 views per arm (written to klone
scratch) checked only that the code runs. Nothing from them is read here.

## 1. Pre-registration

**Question.** Does a newer semantic segmenter beat Mask2Former-Vistas
(`facebook/mask2former-swin-large-mapillary-vistas-semantic`) as the instrument of the zero-shot NoSidewalk arm? The
bench holds everything else fixed:

- the views (the #201 Seattle sample, 5,776 views; the #208 Laurens, IA sample, 3,006 views);
- the band, pooling (q75), the dev-split threshold rule, the bootstrap and the scoring.

**Why it matters beyond NoSidewalk.** For SurfaceProblem (#246), the same segmenter would supply the walkway corridor.
Its weak points are the ones measured below: side resolution outside a dense city, and the 3–8 m near band.

**Arms.** Each arm's native label map is remapped to Mapillary Vistas ids through a fixed table
(`segmenter_bench.ARM_CLASS_MAP`, committed with this section). The scorers therefore read every arm the same way.

| arm | model (HF) | walkway after remap |
|---|---|---|
| baseline | Mask2Former Swin-L, Vistas (the committed #201/#208 bands, not re-run) | Sidewalk + Pedestrian Area + Curb Cut |
| `eomt-dinov3-ade` | `tue-mps/eomt-dinov3-ade-semantic-large-512` | `sidewalk` |
| `eomt-cityscapes` | `tue-mps/cityscapes_semantic_eomt_large_1024` | `sidewalk` |
| `oneformer-cityscapes` | `shi-labs/oneformer_cityscapes_swin_large` | `sidewalk` |
| `sam3` | `facebook/sam3`, text prompts (amendment below) | `sidewalk` prompt |
| `eomt-dinov3-ade-paths` (reported variant, never decides) | as `eomt-dinov3-ade` | + `path`, `dirt track` |

- Occluders map to Vistas occluder classes: vehicles, persons, riders and animals.
- Native classes with no street meaning (ADE20K's indoor classes) map to an extra *Unlabeled* id. That id counts as
  observed ground, neither walkway nor occluder.
- Each model's processor runs at its defaults. Label maps are produced at view size.
- Revisions are resolved at run time and recorded in each `segment_manifest.json`.

**Taxonomy caveat.** No challenger has Vistas' Pedestrian Area or Curb Cut classes. The like-for-like baseline is
therefore #201's existing **Sidewalk-only** variant (`variants["gsv/q75/all/sidewalk_share"]`), reported beside the
primary. The decision below is read against the **primary** baseline, because that is what a replacement must beat.

**Readings, per arm.** Each arm gets its own dev threshold, by the rule that set the baseline's.
- **Seattle:** weighted AUC, discordant-street AUC, precision and recall of `absent` at the dev tau, and the
  near-band (3–8 m) variant's precision.
- **Laurens:** AUC and discordant AUC on the primary truth, Mapillary and GSV.
- **Both:** throughput (img/s, recorded per job).

**Decision rule.** Fixed now. An arm **replaces** Mask2Former-Vistas as the corridor segmenter when the third
condition holds and either of the first two does:

1. its Laurens discordant-street AUC (GSV) is ≥ 0.72 with a 95% CI lower bound > 0.50; or
2. its Seattle near-band (3–8 m) precision is ≥ the baseline's + 0.10;
3. **and** its Seattle weighted AUC is no more than 0.02 below the baseline's (0.947).

If no arm qualifies, Mask2Former-Vistas stays. If several do, the one with the highest Laurens discordant AUC wins.

**Controls.**
- The side-swap null (already inside both scorers) must still collapse for any replacement: Seattle discordant AUC
  ≤ 0.55 under swap.
- **Sanity check:** re-scoring the baseline through the bench's copied data directory must reproduce the committed
  `metrics.json` primary numbers exactly, before any arm is scored.

**Also reported, no decision.**
- Gallery counts of false `present` (the driveway-apron and lawn modes).
- The `-paths` variant.
- **Amendment, 2026-12-16, before any score:** SAM 3 (`facebook/sam3`) joins this round as arm `sam3`, under the
  same rule. An earlier access check from klone returned 403; the same token returned 200 later the same day.
  - SAM 3 has no label set, so the arm prompts each view with the fixed list `segmenter_bench.SAM3_PROMPTS`
    (sidewalk, road, car, truck, bus, person, bicycle, motorcycle, grass, tree, building).
  - Each pixel takes the prompt whose semantic-head sigmoid score is highest, if that score is ≥ 0.5 (the
    processor's default). Otherwise the pixel is `none`, which counts as observed and not walkway.
  - The prompts map to Vistas classes through `SAM3_MAP`.

## 2. What ran

On klone `ckpt-all`, 2026-12-16, one sbatch per arm (`scripts/segmenter_bench_klone.sh`), env
`sidewalkcv2` (transformers 5.15.0, torch 2.6.0). The inputs are the same views #201 and #208 used:
5,776 Seattle and 3,006 Laurens. Every arm wrote one label map per view and one bands row per view.

| arm | HF revision | GPU | img/s (Seattle / Laurens) | notes |
|---|---|---|---|---|
| eomt-dinov3-ade (+ `-paths` remap) | `1d1f1727` | Quadro RTX 6000 | 1.69 / 1.88 | |
| eomt-cityscapes | `8d6b6d1a` | RTX 2080 Ti | 0.99 / 1.11 | |
| oneformer-cityscapes | `8ed649db` | RTX 2080 Ti | 1.16 / 1.08 | batch 4 ran out of memory on the 11 GB card; re-run at `BATCH=1`, which resumed past 12 maps made at batch 4. The load report lists the Swin backbone's final `layernorm` as MISSING. OneFormer's pixel decoder reads the per-stage feature maps, not that norm, so it is unused. |
| sam3 | `3c879f39` | first 3,837 Seattle maps on job 44273276 (node z3005), the rest on an A40 | 0.62 / 0.70 (A40) | 11 prompt passes per image. Klone's scrubbed filesystem reached 98% cluster-wide on 2026-12-16 and refused writes mid-run; the run was copied to `/gscratch/makelab` and resumed there, after decoding every existing map (0 bad). |

The first three smoke tests of SAM 3 failed on API details (gated-token path under `HF_HOME`,
and `forward()` wanting the text output object plus its attention mask). None of them produced a
score.

## 3. Results

`python scripts/segmenter_bench.py compare` (data in `docs/data/segmenter_bench/<arm>/`):

| arm | Sea AUC_w | Sea disc AUC | Sea P / R at dev tau | Sea near-band P | Sea swap disc | Sea sidewalk-only AUC | Lau GSV AUC | Lau GSV disc AUC | Lau Mly AUC | Lau Mly disc | replaces? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.947 [0.92, 0.97] | 0.844 [0.78, 0.90] | 0.924 / 0.721 | 0.647 | 0.158 | 0.949 | 0.838 | 0.590 [0.44, 0.73] | 0.822 | 0.583 | — |
| eomt-cityscapes | 0.937 [0.91, 0.96] | 0.825 [0.76, 0.89] | 0.901 / 0.780 | 0.496 | 0.177 | 0.937 | 0.818 | 0.549 [0.39, 0.71] | 0.850 | 0.657 | no |
| eomt-dinov3-ade | 0.954 [0.93, 0.97] | 0.817 [0.75, 0.88] | 0.896 / 0.817 | 0.667 | 0.185 | 0.954 | 0.779 | 0.630 [0.45, 0.80] | 0.831 | 0.509 | no |
| eomt-dinov3-ade-paths | 0.954 [0.93, 0.97] | 0.818 [0.75, 0.88] | 0.871 / 0.817 | 0.636 | 0.183 | 0.954 | 0.780 | 0.633 [0.44, 0.81] | 0.837 | 0.515 | variant (not eligible) |
| oneformer-cityscapes | 0.900 [0.87, 0.93] | 0.803 [0.74, 0.86] | 0.716 / 0.642 | 0.511 | 0.199 | 0.900 | 0.802 | 0.577 [0.39, 0.76] | 0.716 | 0.460 | no (also loses Seattle AUC) |
| sam3 | 0.871 [0.84, 0.90] | 0.764 [0.69, 0.84] | 0.494 / 0.751 | 0.319 | 0.243 | 0.871 | 0.823 | 0.676 [0.46, 0.85] | 0.777 | 0.577 | no (loses Seattle AUC) |

**Verdict: no arm replaces Mask2Former-Vistas.** None reaches the Laurens GSV discordant
AUC of 0.72; every CI still holds 0.5. None lifts Seattle near-band precision by 0.10; the best,
EoMT-DINOv3-ADE, adds 0.02. Every arm passes the swap control.

What the table says beyond the rule (descriptive, not a decision):

- **Backbones move the Laurens discordant number only inside its noise.** Four quite different
  segmenters (two taxonomies, three architectures) land at 0.55–0.68 on the same small discordant
  set (18 streets, 36 observed faces). That points away from the segmenter as the reason #208's gate failed, and toward what
  the discordant streets are (the labels, the visible extent, or the face geometry).
- **EoMT-DINOv3-ADE trades precision for recall** in Seattle (P 0.896, R 0.817 vs 0.924 / 0.721
  at each arm's own dev tau) with the same AUC. Each arm's tau is refit on the same 89 dev faces
  (0.062 vs the baseline's 0.030), so this is a different operating point, not a better ranking.
  *(Corrected 2026-12-17: this said "at the frozen tau ... set on the baseline", which is wrong;
  `nosidewalk_zeroshot.py score` refits tau per arm, as section 1 registered.)*
- **Counting ADE `path` and `dirt track` as walkway changes nothing** (AUC equal to 3 places),
  so unpaved paths are not where the Laurens misses are.
- **EoMT-Cityscapes ranks the Laurens Mapillary faces best** (AUC 0.850, disc 0.657), but the
  rule reads GSV, and one unplanned bright spot among ten columns is not evidence.
- **SAM 3 open-vocabulary prompts are the worst Seattle arm** (AUC 0.871, near-band precision
  0.32, precision 0.49 at its own dev tau) while posting the highest Laurens discordant AUC (0.676,
  CI 0.46–0.85). A per-prompt sigmoid threshold of 0.5 with an argmax over 11 nouns is a crude
  semantic segmenter; where its false walkway comes from was not inspected. Its Laurens number is
  inside every other arm's CI and is not read as a signal.
- Both Cityscapes-trained arms lose near-band precision (0.50 / 0.51 vs 0.65), but EoMT-DINOv3-ADE,
  which also has only a `sidewalk` class, does not (0.67). So the loss is not shown to come from Vistas'
  finer walkway classes (Curb Cut, Pedestrian Area). *(Corrected 2026-12-17: this said those classes
  "earn their keep" and listed Crosswalk - Plain, which `walk_share` does not count.)* Near-band
  precision is read at each arm's own dev tau, so arms sit at different recalls (0.60 baseline, 0.62–0.73
  challengers); near-band AUC (baseline 0.893, EoMT-DINOv3-ADE 0.907, others 0.76–0.86) gives the
  same verdict.

## 4. Combinations: a Stage 1 screen (pre-registered 2026-12-18, before any candidate was scored)

**Why.** Whole-face 9(e)–(f) (`docs/whole-face.md`): the hold-out's exact-zero present faces are mostly
segmenter misses, and although no single arm separates the 93 zero-sheet photos better than the baseline, 22 of the
baseline's 25 empty "yes" photos are read as walkway by some other arm. This section asks whether a small, fixed
combination of the baseline with one or two challengers improves **whole-face** ranking on the committed views. It is
a screen on spent data, not an adoption test.

**Contamination, stated before scoring.** The challengers and the rule forms below were chosen after section 3 and
after 9(f). Section 3 scored these same 5,776 Seattle (#201) and 3,006 Laurens (#208) views; 9(f) scored 93 photos
from 20 faces of the fresh Seattle hold-out, which shares no street with #201. Laurens dev and test were both read
by the whole-face held-out run. Nothing here is confirmatory, so the CIs are plain paired 95% intervals with no
multiplicity claim. The sealed Laurens confirmation set (~49 streets) is not read here and is not the next step after
a pass (see "Outcome").

**Truth and sets.** Whole-face truth, exactly as `scripts/whole_face.py` loads it, with the dev truth overrides the
held-out run used: Seattle #201 sample dev+test, GSV, HT-weighted, full-absent vs full-present (partial faces out);
Laurens dev+test `truth_full`, GSV and Mapillary separately, unweighted. Street-clustered paired bootstrap, 2,000 reps,
seed 20261217.

**What is held fixed.** The views, the band (d 3–15 m, |a| ≤ 15 m), the walkway and occluder classes, the observed
rule and `nz.pool`. **Primary feature: share with q75 pooling** (whole-face `lat3-15_al15_share_q75`). Secondary,
reported and never deciding: the same candidates with median pooling, because 9(a) shows median pooling is where
exact zeros grow. Strip needs per-arm label-map grids (klone) and belongs to Stage 2. No threshold is fitted: every
reading is threshold-free, so the per-arm dev tau of section 1 plays no part.

**Per-view values.** For each arm and view, `nz.view_score` on that arm's committed `all` histogram. The
**baseline's observed flag decides coverage**: a view the baseline calls unobserved stays unobserved in every
candidate, and a challenger contributes only on views it also calls observed. Challengers are put on the baseline's
scale by one **truth-free scalar** per arm, `k_arm = mean(baseline share) / mean(arm share)` over Seattle #201 GSV views
observed by both (no labels read); `cal(x) = min(1, k_arm · x)`. The constants are computed once, recorded, and used
for both cities and both sources.

**Donors.** `eomt-dinov3-ade` (ADE20K) and `eomt-cityscapes` (Cityscapes): one per taxonomy, the two strongest on
Seattle AUC. Excluded: `sam3` (Seattle precision 0.49, 13/32 false walkway on the zero sheet, 11 passes per image),
`oneformer-cityscapes` (a second Cityscapes model, Seattle AUC 0.900) and the `-paths` variant.

**Candidates** (three, no others). `b` = baseline share, `e` = cal(ADE share), `c` = cal(Cityscapes share); a donor
that is unobserved on the view is dropped from the expression; with no donor left the value is `b`.
1. **mean2:** `(b + e) / 2`. Breaks zeros and halves one model's false walkway.
2. **max2:** `max(b, e)`. Recall-seeking; the false-walkway risk is what the guards are for.
3. **cascade3:** `b` if `b ≥ 0.02` (9(f)'s "empty" line); otherwise `max(b, mean of the observed donors among e, c)`.
   Touches only near-empty baseline views.

**Readings, each candidate minus the baseline (paired).**
- **Primary (any one, CI lower bound > 0):** Seattle weighted pAUC over FPR ≤ 0.05 (normalised, as in 9(a));
  Laurens GSV full-face AUC; Laurens Mapillary full-face AUC.
- **Guards (point estimates):** Seattle weighted full-face AUC ≥ −0.01; Seattle weighted pAUC (FPR ≤ 0.05) ≥ −0.02;
  Seattle discordant-street AUC ≥ −0.03;
  Laurens GSV and Mapillary full-face AUC ≥ −0.02 each, and Laurens GSV and Mapillary pAUC (FPR ≤ 0.05) ≥ −0.02 each;
  coverage ≥ −0.02 on every set (by construction it cannot move; checked anyway).
- **Zero mass, reported, not deciding:** the weighted share of full-present faces scoring exactly 0, and below
  0.01, per set. No candidate can raise the exact-0 share (max2 and cascade3 never lower a view; mean2 is 0 only
  where the baseline is), so that is asserted as an invariant. A "< 0.01" bar would trip only mean2, so it is not one.
- **A candidate passes** when at least one primary CI lies above 0 and every guard holds. Only passing candidates
  can win.
- **Ranking scalar:** the Seattle pAUC gain if any passing candidate's Seattle pAUC CI lies above 0; otherwise the mean
  of its Laurens GSV and Mapillary full-face AUC gains.
- **Winner (parsimony):** if cascade3 (three segmenters) is the only passing candidate, it wins. If cascade3 and at
  least one of mean2/max2 pass, cascade3 wins only if it beats the best passing two-segmenter candidate by ≥ 0.02 on
  the ranking scalar; otherwise the passing two-segmenter candidate with the higher ranking scalar wins.
- **Reported, not deciding:** the swap run as a pipeline check (swap discordant AUC near 1 − unswapped); the share of
  views where a donor changed the value; #201/#208-truth AUCs for continuity; the 93 zero-sheet photos per candidate
  (illustration).

**Sanity check before any candidate is scored.** `nz.view_score` on the committed histograms must equal
`whole_face.view_values` on the grids for every view, and the identity candidate's face scores (q75 and median) must
equal `whole_face.scores_for` exactly, per city and source. Its readings are printed beside 9(a)'s for reference. 9(a)
scored only the faces common to all four of its configs, so those need not match to the last digit.

**Outcome.**
- **Pass:** the winner earns a **Stage 2** proposal, pre-registered in its own section, with its own bars, before it
  runs. It would segment the fresh Seattle hold-out's views with the winner's donors on klone and build grids so strip
  can be read too. 20 of the hold-out's faces (the zero sheet) were already inspected across all arms in 9(f), so Stage
  2 must report the hold-out with and without them, or draw a clean second Seattle sample from unsampled SDOT streets.
  Laurens test is spent and cannot serve as Stage 2's evidence. Stage 2 is not run without Jon's approval. The sealed Laurens set stays locked until a full
  system (segmenter, feature, threshold rule) is frozen.
- **No pass:** a view-level combination of these arms is not pursued. 9(f)'s next option, fine-tuning a segmenter on
  the missed walkway types, is the alternative, and needs its own plan.

**Review.** Gemini 4 Neon (xhigh) reviewed two drafts adversarially (`docs/data/segmenter_bench/combo/neon_review_r1.json`:
reject, 3 fatal and 4 major; `neon_review_r2.json`: approve with changes, 3 major and 1 minor, all applied as written
above). Round 1 moved the screen to whole-face truth and threshold-free readings, replaced whole-row copying with
calibrated scalar values, cut SAM 3 and OneFormer, retired the vacuous swap bar, fixed the 93 photos' provenance and kept
the sealed set off the pass path.

**Pixel-level combinations** (per-pixel votes) are out of scope. The label maps are archived to
`/gscratch/makelab/jfroehli/segmenter-bench-2026-12-keep` in case Stage 2 wants them.

### 4.1 Result (scored 2026-12-18, after e3cb351 froze the rule)

`python scripts/segmenter_combo.py ...` (output `docs/data/segmenter_bench/combo/screen.json`, log `screen.log`). The
sanity check passed: the histogram path equals the grid path on every view, and the identity candidate's face scores
equal `whole_face.scores_for` exactly; its readings match 9(a)'s to four places. Calibration: ADE ×0.810, Cityscapes
×0.880.

Candidate minus baseline, q75 pooling (the deciding reading), paired 95% CIs:

| set | reading | mean2 | max2 | cascade3 |
|---|---|---|---|---|
| Seattle (w) | AUC (base 0.950) | +0.006 [−0.007, +0.019] | −0.017 [−0.030, −0.003] | −0.011 [−0.020, −0.003] |
| Seattle (w) | pAUC ≤ 0.05 (base 0.725) | +0.001 [−0.029, +0.030] | −0.036 [−0.069, −0.004] | −0.005 [−0.080, +0.113] |
| Seattle (w) | discordant AUC | −0.024 | −0.046 | −0.054 |
| Laurens GSV | AUC (base 0.904) | −0.005 [−0.036, +0.024] | −0.039 [−0.084, −0.003] | −0.044 [−0.087, −0.013] |
| Laurens GSV | pAUC ≤ 0.05 (base 0.669) | **−0.116** | −0.119 | −0.095 |
| Laurens Mly | AUC (base 0.895) | +0.006 [−0.033, +0.045] | −0.034 [−0.081, +0.012] | −0.027 [−0.059, 0.000] |
| Laurens Mly | pAUC ≤ 0.05 (base 0.671) | −0.035 | −0.083 | **−0.159** |
| Seattle (w) | exact-0 present share (base 0.73%) | 0.73% | 0.73% | 0.12% |

**Verdict: no candidate passes; no Stage 2.** No primary CI lies above 0 for any candidate. mean2 holds every Seattle
guard and Laurens full-face AUC, but loses 0.12 of Laurens GSV pAUC (guard −0.02). max2 and cascade3 fail most guards.
Median pooling (reported only) tells the same story: Laurens GSV pAUC −0.07 to −0.15 for all three.

What it says (descriptive): the donors' extra walkway is not confined to the missed sidewalks. cascade3 does what it
was built for in Seattle, cutting the exact-0 present share from 0.73% to 0.12%, but the same rule lifts absent
Laurens faces into the high-specificity tail. That is §2's driveway-and-apron failure mode, which a second segmenter
adds to rather than removes. A view-level combination of these arms is not pursued. 9(f)'s other option, a segmenter
fine-tuned on the missed walkway types (brick, narrow walks, plain sidewalks it skips), needs its own plan.
