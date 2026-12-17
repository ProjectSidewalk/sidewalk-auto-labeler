# Band oracle: does a person see the sidewalk the segmenters miss? (issue 246)

**Issue:** [#246](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/246). Follows
`docs/segmenter-bench.md` and [#208](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/208)
(`docs/nosidewalk-laurens.md`). **Code:** `scripts/band_oracle.py`. **Data:** `docs/data/band_oracle/`.
Written by Claude Opus 5.5 (`claude-opus-5-5`). The plan was reviewed by Gemini 4 Neon (xhigh, via agy),
and this design takes in its findings.

**Status: pre-registered 2026-12-17, before any card was rated.** This section, the script and
`cards.csv` are committed before the page is opened. Nothing below is changed after rating; notes made
after scoring go in a dated section at the end.

## 1. Why

On the 18 Laurens streets with one absent and one present face, five segmenters rank the two faces
at about chance (discordant AUC 0.55–0.68). 13 of the 18 absent faces are partial (the sidewalk ends
partway along the block), and on those the baseline wins 6 of 13 streets; on the 5 clean streets it
wins 5 of 5. The question is where the signal is lost:

- **the segmenter**: there is sidewalk in the band and the model does not label it;
- **the geometry**: the sidewalk is in view but outside the scored band (camera height, heading, GPS);
- **the pooling**: q75 over a face's views hides a partial face;
- **the views or labels**: no view of the absent face shows its gap, or the label does not match what
  the views show.

## 2. Design (frozen)

**Rater:** Jon only (single-rater policy). He made many of these labels himself and knows every rated
street is discordant. Both are limits of this study and cannot be removed here.

**Cards** (`band_oracle.py plan`, seed `20261217`, `cards.csv`):
- **342 main cards:** every view of the 36 faces on the 18 discordant streets (174 GSV, 168 Mapillary).
- **24 silent repeats** of main cards, each at least 100 cards after its original, to measure
  intra-rater agreement.
- **6 unscored warm-up cards** first, one view each from six faces on agreeing (AA or PP) study streets.
- **Order:** shuffled across faces and sources. Two main cards of one street are always at least 11
  cards apart, and any two cards of one street at least 6 (checked on the frozen plan).
- **Opaque ids** (`c001`…, `w01`…): the page shows no street, side, pano, source, label, score or
  segmentation.

**Images** (`render`): each view at its native 1024 px, checked by sha256 against #208's
`input_manifest.json.gz` (all 348 matched).
- Outside the scored band, pixels are dimmed to 45% brightness.
- The band is the per-row column span of `nosidewalk_zeroshot.band_pixels()`: rows 320–600, 3–15 m at
  camera height 2.5 m. The script asserts that every scored pixel lies inside it.
- Short ticks at both edges mark 8 m (row 397).

**Question:** is there sidewalk inside the undimmed band? Number keys 1–5:

| verdict | meaning | primary value |
|---|---|---|
| yes | a sidewalk runs through more than half the band's width | 1 |
| some | sidewalk in the band over half its width or less (ends, starts, stub, grazes the edge) | 0.5 |
| no | no sidewalk anywhere in view | 0 |
| outside band | a sidewalk is visible but does not enter the band | 0 |
| can't tell | band blocked, blurred or too dark | unobserved |

The page's rubric adds the edge cases:
- not sidewalk: a walk to a front door, a driveway apron, a gravel or dirt path;
- sidewalk: cracked, weathered or grass-edged concrete.

**Primary rating:** the first time a view appears. Its repeat is used only for agreement.

## 3. Analysis (frozen; `band_oracle.py score`, dry-run on a seeded mock export before rating)

**Stage 1: per view (the powered test).** For each view Jon rated yes, some, no or outside, and the
segmenter observed (its occlusion rule), the segmenter's band share is compared with Jon's verdict.
- **Primary:** baseline Mask2Former-Vistas `walk_share`, both sources pooled. It is the AUC of `yes` vs
  `no` + `outside`, with a street-cluster bootstrap 95% CI (2,000 replicates, seed 20261208).
- **Also reported:**
  - per source;
  - the baseline's `sidewalk_share` (no Curb Cut or Pedestrian Area, which can pick up driveway aprons);
  - each challenger's `walk_share`;
  - Spearman's rho against no/outside < some < yes, with its CI;
  - AUC of `yes` + `some` vs `no` + `outside`;
  - miss rate on `yes` views and false rate on `no`/`outside` views, at each arm's own Seattle dev tau;
  - how many `yes` views 0–5 arms miss.

**Stage 2: per face, the 18 discordant streets, per source.**
- Jon's values are pooled per face with q75 (at least 2 observed views), as the segmenters are.
- **Primary:** discordant AUC(oracle) − AUC(baseline) as a paired difference, with a street-cluster
  bootstrap CI.
- Within-street win/tie/loss counts for oracle and baseline, split into the 5 clean and 13 partial
  streets (raw counts, no CIs).
- **Decomposition, all reported:**
  - oracle pooled by mean, q25 and min (the pooling cost);
  - the baseline restricted to the views Jon could judge (`common`);
  - the baseline binarised per view at its tau, then q75;
  - the same paired difference against each challenger.
- **Sensitivities** (q75 and mean):
  - `outside` = 1 (the geometry cost);
  - `some` = 0, 0.25 or 1;
  - `can't tell` = 0;
  - minimum observed views = 1.
- **Diagnostic table:** each street and source where Jon's mean does not rank the present face above the
  absent one. It lists the absent face's tier, label and mid-block counts, and how many of its labels
  sit on panos outside the run records.

**Reliability:** linear-weighted kappa between originals and repeats (outside counted as no, can't
tell dropped), exact agreement, and the verdict mix in the first vs second half.

## 4. Readings (fixed now)

**R1, per view (baseline `walk_share`, both sources):**
- AUC ≥ 0.85 with CI lower bound ≥ 0.75: the segmenter sees the sidewalk Jon sees in the band.
- AUC ≤ 0.70: segmenter misses are material.
- Otherwise undetermined.

**R2, per face (per source):**
- CI of AUC(oracle) − AUC(baseline) wholly above 0: the segmenter loses face-level information a
  person has.
- CI holds 0 and the oracle's q75 AUC is below 0.75: a person pooled the same way cannot separate the
  faces either, so the loss is in the band, the pooling, the views or the labels.
  - In that case, the mean/min pooling rows, the `outside` = 1 sensitivity and the diagnostic table say
    which. That split is descriptive, not a decision.
- Anything else: undetermined.

**Reliability gate:** if the repeats' weighted kappa is below 0.40, both readings are reported as
unreliable and not acted on.

The two readings can disagree, for example a good per-view segmenter on faces nobody can separate.
That pattern is itself the answer to the question in section 1, and it is reported as such.

## 5. Replication

```bash
python scripts/band_oracle.py plan            # rewrites cards.csv; must be byte-identical
# fetch the 348 views listed in docs/data/band_oracle/views_needed.txt from #208's work dir
# (archived: /projects/makeabilitylab/RampNet/archives/nosidewalk_inputs_201_208_2026-12/
#  nslaurens_inputs_2026-12.tar, views under nosidewalk-laurens-2026-12/work/views/<source>/)
python scripts/band_oracle.py render --views <dir> --out <page>
python scripts/band_oracle.py sheet --out <page>
python scripts/band_oracle.py score --export band_oracle_246_verdicts.json
```

## 6. Clarification, 2026-12-17, after warm-up card 5 and before any scored card

On warm-up 5 (GSV), a sidewalk tight against the curb ran the full width of the band, but the band's
3 m near edge cut it lengthwise, so only its far half was inside. The rubric said a sidewalk that
"grazes the band's edge" is **some**, which could be read to cover this. That line now says width is
judged left to right: a sidewalk cut lengthwise by the top or bottom edge counts by its width (here
**yes**), and **some** is for a sidewalk entering only at one end or a corner. Jon notes cards where
the band edge cuts a sidewalk. No value, reading or analysis changed. The card ids, and so the page's
storage key, are unchanged.

Not pre-registered, noted for later: a curb-tight sidewalk on a narrow street sits partly nearer than
the band's 3 m edge, so its `walk_share` counts only part of it. A band from 2 m, re-scored from the
existing label maps (CPU only), would be an exploratory follow-up.

## 7. Clarification, 2026-12-17, at main card 21

Card 21 (Mapillary, near an intersection) shows a cross street's sidewalk running away from the
camera through the band, with no sidewalk along the face. "Paved walkway along the street" could be
read as this face's street only. Clarified: **any street's sidewalk counts**, rated by the share of
the band's width it covers (usually **some**), with "cross street" in the note. That keeps Stage 1 a
comparison of the same pixels the segmenter scores. **Added, descriptive only:** the number of scored
cards noted "cross street", by source and truth class, as a count of corner spill-over (the band
reaches ±15 m along the street, past the 12 m end buffer). No value, reading or other analysis changed.

## 8. Results (scored 2026-12-17; nothing in sections 1–4 changed)

Export `docs/data/band_oracle/verdicts_jonf_2026-12-17.json` (all 372 cards); metrics in
`metrics.json`, console output in `score.log`.

**Reliability: passes.** The 24 repeats agree at weighted kappa 0.85 (20 of 24 exact; the 4 misses are
one step apart). *(Corrected in section 9: the mix is not steady; **yes** rises in the second half.)*

**What Jon saw.** On present faces 152 of 171 views are **yes** and 5 are **no**. On absent faces only 48
of 171 are **no**; 84 are **yes** and 32 **some**. Most absent faces are partial, and most of their views
show sidewalk inside the band.

**R1, per view: undetermined, close to the upper bar.** Baseline `walk_share` vs Jon's yes / no
(both sources) has AUC **0.828 [0.74, 0.91]** (bar: ≥ 0.85 with lower bound ≥ 0.75). By source:
GSV 0.888 [0.79, 0.96], Mapillary 0.774 [0.64, 0.91]. At its tau, the segmenter misses 10% of Jon's
**yes** views and reports walkway on 27% of his **no** views. Its errors are mostly false walkway, not
missed sidewalk. `sidewalk_share` reads the same (0.829). 48 of 236 yes views are found by every arm.
Only 5 are missed by all five.

**R2, per face: under q75, the loss is not in the segmenter** *(narrowed in section 9)*. Oracle − baseline at q75: GSV +0.077 [−0.09, 0.23],
Mapillary +0.057 [−0.19, 0.32]; both CIs hold 0. The oracle's own q75 AUC is 0.667 (GSV) and 0.640
(Mapillary), below 0.75. Pooled like the segmenter, a person cannot separate these faces either.

**Where it is lost (decomposition, descriptive):**

| oracle pooling | GSV disc AUC | Mly disc AUC | partial streets W/T/L (GSV) |
|---|---|---|---|
| q75 (as scored) | 0.667 | 0.640 | 2 / 11 / 0 |
| mean | **0.864** [0.73, 0.98] | **0.824** [0.69, 0.94] | 9 / 3 / 1 |
| q25 | 0.846 | 0.812 | 8 / 4 / 1 |
| min | 0.810 | 0.796 | 9 / 3 / 1 |

- **Pooling is the largest single loss.** q75 needs only 2 of 5 views to show sidewalk. A partial
  face nearly always has that, so 11 of 13 partial streets tie. Mean pooling recovers 9 of them.
- **Geometry is small.** Counting **outside band** as sidewalk moves nothing at q75, and the mean moves
  only from 0.864 to 0.877 (GSV). Only 3 of 342 views were rated **outside**.
- **Corner spill-over is real and one-sided:** 12 cross-street notes on absent-face views vs 1 on
  present.
- **Views and labels, where even the mean fails** (6 streets, the diagnostic table) *(the pano reading below is withdrawn in section 9)*:
  - On 4 streets (`laurens:46`, `:128`, `:151`, `:164`), most of the absent face's labels sit on Project
    Sidewalk panos that are not in the run records. The sampled panos do not show the gap.
  - On 2 (`laurens:130`, `:140`), the labels are near the block ends. `:140` has none mid-block, and
    the 12 m end buffer keeps those panos out.
- With mean pooling, oracle − baseline is GSV +0.269 [0.10, 0.41], Mapillary +0.201 [−0.00, 0.42]. Once
  pooling is fixed, segmenter error becomes the remaining limit.

**Exploratory (not pre-registered):** the baseline thresholded per view at its tau, then mean-pooled, reaches
discordant AUC **0.767** on GSV (partial 8 / 5 / 0, clean 4 / 1 / 0) and 0.679 on Mapillary, vs 0.590 /
0.583 as scored. EoMT-DINOv3-ADE GSV does the same (0.761). The segmenter's raw share varies from
street to street, and q75 over it is what scores at chance. A per-view presence call pooled by mean
recovers most of what a person gets. This needs a pre-registered test on Seattle (dev/test) and the
#208 Laurens test split before any adoption.

**Answer to section 1.** Mostly pooling, then pano sampling and labels; geometry is minor, and the
segmenter matters only once pooling is fixed. Swapping segmenters (#246 R2a) could not have fixed
this.

**Limits.** One rater, who made many of these labels and knew every street was discordant. 18 streets.
The exploratory row is post hoc.

## 9. Review of the results (Gemini 4 Neon, xhigh, 2026-12-17) and corrections

Neon's points were checked against the data. Withdrawn or corrected:

1. **"The loss is not in the segmenter" is too broad.** It holds as pre-registered, at q75: pooled that way,
   a person does no better. With the mean, Jon reaches 0.864 (GSV) while the baseline's mean of raw shares stays
   at 0.596. So once pooling changes, the segmenter's continuous share is the limit. Its per-view errors are
   larger on Mapillary (AUC 0.774, 13% misses) than on GSV (0.888, 7%). Read: *swapping segmenters under q75
   cannot fix the Laurens partial faces; the segmenter's per-view output then limits any better pooler.*
2. **The pano-sampling diagnosis is withdrawn.** Labels on panos outside the run records are just as common on the
   12 streets the oracle gets right (for example `laurens:110`, 19 of 19; `:56`, 4 of 4) as on the 4 it misses.
   PS labels sit on PS's own pano ids, which rarely match ours even at the same spot. The diagnostic has no base
   rate and shows nothing. The end-buffer reading for `laurens:130` / `:140` (no or few mid-block labels)
   stands.
3. **The verdict mix drifts toward yes.** Within each truth class, **yes** rises from the first half to the
   second: absent faces 0.45 → 0.54, present 0.85 → 0.92. **some** on absent faces falls from 22 to 10. Two of the
   four repeat disagreements are also some → yes. Neither shift is significant within its class, but "steady"
   was wrong.
4. **The exploratory result is weaker than written.**
   - Most of the GSV gain from 0.590 to 0.767 comes from losses becoming ties: strict wins go from 11 to
     12 of 18, with 6 ties.
   - On Mapillary it recovers 40% of the gap to the oracle.
   - The threshold-free **q25 of the raw share** (pre-registered, `seg q25`) already reaches 0.719 (GSV) and
     **0.705** (Mapillary), beating it there with no second threshold.
5. **The Laurens test split cannot confirm a pooling rule.** 13 of the 18 discordant streets are in #208's
   test split, and they are the streets the rule was found on.

**Kept:** q75 hides partial absent faces from any pooler, human or machine (11 of 13 partial streets tie
for the oracle at q75). The negative result for #246 stands.

**Open decision, not a statistics question.** Under Jon's truth rule, a face with any gap is absent. 68% of the
absent-face views here show sidewalk. Moving pooling from q75 toward q25/mean/min makes the detector a *gap*
detector, and that trades away tolerance of occlusion on present faces. Whether NoSidewalk should find
partial faces at all is a product decision.

`score.log`'s per-view `n` counts views with any verdict; the AUC is on yes vs no + outside only (292 views,
56 negative). `report()` now prints both.
