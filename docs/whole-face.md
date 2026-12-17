# Whole-face NoSidewalk: fixing q75's misses (issue 246)

**Status: DRAFT pre-registration, 2026-12-17. Not frozen; nothing is pre-registered until this line
says so.** Written by Claude Opus 5.5 (`claude-opus-5-5`) for Jon. Script: `scripts/whole_face.py`
(+ `whole_face_klone.sh`).

## 1. Why

Jon chose the whole-face target on 2026-12-17: NoSidewalk should flag a face only when it has no
sidewalk along its whole length. Partial faces and gap localization are out of scope
(`docs/pooling-test.md`, superseded). The reasoning is in Gemini 4 Neon's check of the three decisions,
`docs/data/band_oracle/neon_review_2026-12-17_decisions.json`.

#201's zero-shot arm is the baseline: Mask2Former-Vistas, walk_share in a 3–15 m × ±15 m ground band,
and q75 over at most 5 panos. On whole faces it is not finished. At Seattle's thresholds it misses
30 of 83 Mapillary and 31 of 81 GSV full-absent Laurens faces (#208). This study asks whether a
different band geometry, view feature or pooling rule recovers those misses without breaking
Seattle. It needs no new segmentation: every label map of #201 and #208 is archived, and
`whole_face.py grid` reads them into a ground-sample grid (d 1–20 m, a ±20 m, step 0.25 m).

## 2. Miss diagnosis (dev only, done before any candidate was scored)

`docs/data/whole_face/diagnosis/tags.md` tags every full-absent face that the baseline misses in the
dev splits: Laurens 11 GSV and 14 Mapillary, Seattle 15 GSV. The primary causes, out of 40:

| cause | faces |
|---|---|
| driveway aprons, pads, roads or lots | 20 |
| cross streets, door walks, thin lines | 9 |
| setback strips parallel to the street | 9 |
| threshold effect | 5 Mapillary faces with no view above 0.05 |

Six faces may have wrong truth (a real sidewalk may be visible); section 6 says how they are handled.
The candidates in section 3 come from this table: the parallel-strip feature targets the first two
rows, and the narrower and nearer bands target corner spill-over and curb-tight walks.

## 3. Candidates and the selection rule (dev only)

**Geometries.** Six, each at the baseline's q75:
- lateral 3–15 m or 2–15 m;
- along-street ±15 m, ±10 m or ±8 m.

The 90° view clips the nominal band to a trapezoid. The baseline's 5,929 ground samples include
3,545 in frame, and only in-frame samples count.

**View features.**
- `share`: #201's walk_share, which is walkway / observed band.
- `strip` (new): the parallel-strip score.
  1. Along each along-street column, measure the run of walkway samples across d. Keep walkway only
     where its run is 0.75–4.0 m wide. That is sidewalk-like: it removes roads, lots, pads and
     driveways that fill many metres, and lines thinner than a walk.
  2. For each 1.5 m lateral window inside the band, take the fraction of observed columns (at least
     half of the window's samples in frame and not occluded) holding such walkway.
  3. The view's value is the best window, given at least 4 m of observed columns.

  A sidewalk runs along the street at one setback, so it scores near 1. Driveway aprons, door walks
  and cross-street sidewalks cross only a few columns.
  The constants are fixed here: 0.75/4.0 m, 1.5 m, 4 m. Their unit tests are the doctests in
  `strip_scores`.

**Stage 1.** 6 geometries × 2 features, at q75 (12 configs, baseline included).

**Stage 2.** On stage 1's winner:
- q75;
- median;
- `capmean`: the mean of min(value, cap), where cap is the median view value over Seattle-dev
  full-present faces' GSV views, for that geometry and feature.

**Truth.**
- Laurens: `truth_full` (full-absent vs present).
- Seattle: SDOT `truth2 = none` is absent, and built_frac ≥ 0.9 is full present.
- Seattle faces with 0.2 ≤ built_frac < 0.9 (partial) are left out of every metric. That removes the
  paradox in which a pooler that flags partial faces would lose precision.

**Thresholds.** Each config refits tau per source on Seattle dev. The fit uses Seattle's full-face
truth, HT-weighted, with #201's recall target 0.67 (`nz.threshold_for_recall`).

**Selection rule** (`whole_face.select`). Among configs that pass both guards:
- Seattle-dev GSV full-face AUC (weighted) ≥ baseline − 0.02;
- Seattle-dev side-swap AUC on discordant streets ≤ 0.55;

pick the highest mean of the Laurens-dev full-face AUCs (GSV and Mapillary, unweighted). Any config
within 0.01 of the best goes to the one with the fewest changes from the baseline. Stage 2 includes
the baseline among its choices, so the rule can keep it.

`dev` writes `docs/data/whole_face/dev_grid.json` (every config's numbers) and `selection.json`. Both
are committed before any held-out score.

## 4. Held-out test (scored once: baseline vs the selected config)

`whole_face.py heldout` refuses to run unless `selection.json` and this doc are committed and
unmodified, and it records both files' sha256. Every tau is the Seattle-dev tau of that arm.

**Pass bars, per source:**
1. **Laurens test, full-face AUC gain.** The paired street-cluster bootstrap 95% CI (2,000 reps,
   seed 20261217) of arm − baseline lies above 0.
2. **Laurens test, recall at the arm's Seattle-dev tau.** At least +0.10 over the baseline at its
   own tau, with specificity no worse than −0.05.
3. **Fresh Seattle hold-out, GSV (non-regression).** Full-face weighted AUC ≥ baseline − 0.02,
   precision at tau ≥ baseline − 0.05, and side-swap AUC ≤ 0.55.

**Reading.**
- **Adopt** for a source: all three hold.
- **Partial:** 1 holds but 2 does not. The ranking improved and the operating point did not, so
  calibration is the next problem.
- **Not adopted:** otherwise.

**The fresh Seattle hold-out.**
- `whole_face.py holdout` reruns #201's sampler with seed 20261217 and the same strata (90
  discordant streets, 210 A and 210 P faces).
- It first removes every street #201 sampled (504 streets).
- Truth is the same SDOT table (sp_face sha256 `3768d98a…`).
- Streets come from a fresh PS API pull, whose sha256 is in `population.json`.
- The sample is 600 faces on 505 streets, of which 21 are partial and therefore dropped.
- GSV views only, with #201's view pipeline, segmenter and settings on klone. Mapillary is covered
  by Laurens.

**Reported, not bars:**
- Laurens test without the 18 band-oracle streets, whose views Jon has seen.
- Seattle test, which was scored many times, for continuity.
- Mapillary calibration: the arm's Seattle tau vs a Laurens-dev tau, as a ceiling on how much of the
  miss is threshold.

**Power.** Before the held-out run, a bootstrap on dev variance gives the expected CI half-width of
the Laurens test AUC gain. It is recorded in section 7 but does not move the bars.

## 5. Contamination, stated

- **Laurens test.** Jon rated views from 13 of its 18 discordant streets in the band oracle, and the
  candidate list above was inspired partly by those ratings ("cross street" notes). The
  no-band-oracle sensitivity addresses this.
- **Seattle test.** It was scored by #201, the segmenter bench and earlier pooling variants, so it is
  continuity only.
- **Clean sets.** The fresh Seattle hold-out and the sealed Laurens confirmation set (about 49
  streets) are untouched. The confirmation set stays sealed until the final freeze, after
  calibration.
- **Dev splits.** The diagnosis in section 2 looked at dev-split faces only.

## 6. Possible truth errors

Six faces in the diagnosis may have wrong truth (`tags.md`): laurens:99:right, laurens:116:right,
laurens:134:left, seattle:5922:left, seattle:25678:left and seattle:186:left. The primary truth stays
as labeled. If Jon re-rates them before the freeze, his verdicts run as a sensitivity only.

## 7. Results

*(empty until the freeze, then the dev grid, the selection and the one held-out run)*

## 8. Replication

```bash
# klone: label maps from the archived input tars -> ground-sample grids; fresh Seattle hold-out
B=/gscratch/makelab/$USER/whole-face-246            # code/ = this branch
sbatch --export=ALL,B=$B,STEP=grid scripts/whole_face_klone.sh
sbatch --export=ALL,B=$B,STEP=hgsv scripts/whole_face_klone.sh
sbatch --export=ALL,B=$B,STEP=hsegment --gpus=1 --mem=64G scripts/whole_face_klone.sh
# Mac (grids copied back)
SP=../Planning/reference/sidewalk-presence-sdot-study/results/sp_face.csv.gz
python scripts/whole_face.py check --grid grid_seattle.npz --bands docs/overnight/data/nosidewalk_zeroshot/view_bands.jsonl.gz
python scripts/whole_face.py check --grid grid_laurens.npz --bands docs/data/nosidewalk_laurens/view_bands.jsonl.gz
python scripts/whole_face.py reproduce --grid-seattle grid_seattle.npz --grid-laurens grid_laurens.npz --sp-face $SP
python scripts/whole_face.py dev --grid-seattle grid_seattle.npz --grid-laurens grid_laurens.npz --sp-face $SP
python scripts/whole_face.py heldout --grid-seattle grid_seattle.npz --grid-laurens grid_laurens.npz \
    --grid-holdout grid_holdout.npz --holdout-work <holdout work dir> --sp-face $SP
```
