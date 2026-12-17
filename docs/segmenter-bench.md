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
