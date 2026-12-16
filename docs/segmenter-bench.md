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
- SAM 3 is not in this round: `facebook/sam3` is gated, and access from klone returned 403 on 2026-12-16. It joins
  as a later arm under this same rule.

## 2. What ran

*(to be filled after the runs)*

## 3. Results

*(to be filled after the runs)*
