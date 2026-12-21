# DC G2 failed on QC-a: report and options for Jon (issue 246), 2026-12-19

Written overnight by Claude under Jon's delegation. Every decision below was settled with Neon (gemini-4-neon-xhigh)
in rounds `g2r1` and `g2r2` (`~/Git/labeler-wt/whole-face-246/p0h_decisions/`). **No revision has been spent.**
QC-b is untouched, C8 (the rest of the city) is blocked, and the cached 2015/2017 Planimetrics layers have not been
ray-cast. The Houston P0-H numbers stay sealed, and nothing here depends on them.

## Run of record
- Ray-cast of QC-a: 1,034 streets, 2,002 faces, vintages 2019/2021/2023.
  - Run on klone, job 44370922, frozen code at 485596d.
  - The code was reviewed by Fable 5.2 and by Neon (rc1, then rc2 approve) before it ran.
- **G1b PASS** (`gates/g1b.json`):
  - OSM class agreement is 0.934 against a 0.90 bar.
  - Recall of OSM full-present faces is 0.991.
  - The sensitivity rule holds in every run.
  - The high-minus-low tercile gap in unknown rate is −1.8 pp.
- **G2 FAIL** (`gates/g2.json`):
  - The rule is pre-registered in plan §2.4: among unchanged QC-a faces with at least 2 valid NoSidewalk labels (M2),
    `P(GIS full absent) ≥ 0.70`. Partial and unknown faces stay in the denominator.
  - **P(GIS full absent) = 118/248 = 0.476 → FAIL.** Counting only faces with labels from 2 or more users gives 71/150.
  - False absent = 1/132 = 0.008 → pass.
  - Side check = 44/44 → pass.
  - P(at least 1 NoSidewalk label | GIS full absent) = 0.970 (reported, not gated).
- M2 faces by GIS class: full absent 118, partial 68, full present 52, unknown 10.

## Diagnostics (read-only, on the failed QC-a output; `g2_diag/`)
1. **OSM against the GIS on M2 faces.**
   - On the 52 full-present faces, OSM is full present on 32 (62%), partial on 4, has no sidewalk mapped on 15 (29%)
     and is unknown on 1.
   - In DC, "no OSM sidewalk" is the main absence signal: 114 of the 118 full-absent M2 faces are `osm_none`. So the
     15 are candidates for genuine GIS false presents.
   - OSM may draw on DCGIS, so its 32 agreements are not independent corroboration.
2. **Where each NoSidewalk label lands.** This is the 2023 station class at the label's projected position, pooled
   over labels.
   - Partial faces: absent 440, built 61, crossing 34, corner trim 46. **82% of interior labels sit on stations the
     GIS itself calls absent.**
   - Full-present faces: **built 266**, crossing 6, absent 4, unobserved 1, trim 42. 96% of interior labels sit on
     GIS sidewalk.
   - Full-absent faces: absent 1,210 of 1,245 interior labels.
   - Unknown faces: 132 of 169 interior labels are unobserved, mostly no curb found.
   - These are pooled counts. How they spread per face across the 68 partial faces is **not verified**.
   - A full-present face can still hold a few absent stations, since its threshold is built_frac ≥ 0.9.
3. **The derivation's knobs don't move these faces.**
   - Partial faces stay partial in 65/68 at w5 (the other 3 become full absent) and 65/68 at w12 (2 become unknown,
     1 full present). They stay partial in 68/68 under stairs and canopy_asym.
   - Full-present faces stay full present in 51/52 at w5 (1 becomes partial) and 52/52 in every other run.
   - So re-tuning a parameter is not a productive use of the one revision.
4. **When the labelled panos were captured.** Dates come from `pano_data`, one extra read-only query
   (`g2_diag/capture_dates.sql`), at label level.

   | GIS class | median year | p10 | p90 | max | share before 2015 |
   |---|---|---|---|---|---|
   | full present | 2014 | 2007 | 2016 | 2017 | 0.72 |
   | partial | 2014 | 2011 | 2016 | — | 0.85 |
   | full absent | 2014 | 2012 | 2018 | — | 0.80 |

   - Label creation years have a median of 2017.
   - DCGIS publishes Planimetrics for 2010, 2013, 2015 and 2017.
   - Even 2010 leaves the pre-2010 tail of the full-present labels uncovered.

## What the evidence supports (hypotheses, not findings)
- **H1, partial faces (pooled-label observation).**
  - NoSidewalk labels on partial faces mostly sit on gaps the GIS also sees.
  - G2's whole-face rule then counts these faces against the GIS.
  - This part of the shortfall looks structural, a mismatch between point labels and whole-face classes, rather than
    a GIS error. Per-face heterogeneity is unverified, and 61 interior labels on partial faces do land on GIS sidewalk.
- **H2, full-present faces.** These are genuine disagreements at the label's own location. Five causes cannot be told
  apart here:
  - construction after a 2007–2016 pano;
  - a 2023 GIS false present;
  - a label error;
  - a label projected onto the wrong face of the street;
  - clustering by a single auditor.

  52/170 = 0.31 of the full-class M2 faces is therefore an **unattributed upper bound** on false-present risk, not a
  measured GIS error rate.

## Options (Jon decides; no default action is taken)
0. **Before choosing: a cheap visual spot-check.**
   - Take about 20–25 of the 52 full-present QC-a faces, stratified 32 / 15 / 4 by OSM class.
   - Compare each label's historical pano with current GSV or aerial imagery, and add opposite-face class and
     distinct-auditor counts.
   - This separates post-pano construction and label or projection error from 2023 GIS false presents.
   - These QC-a faces are already spent, so nothing leaks into QC-b.
1. **O1: spend the one revision on a label-era change rule** (2010/2013/2015/2017 + the current vintages).
   - Drop or rescore the faces whose class changed since the label era.
   - Bounds on false present, all under the plan's denominator:
     - If O1 only *drops* the 52 full-present faces and no partial face changes, the result is 118/196 = 0.60, which
       fails. Excluding unknown faces gives 0.63.
     - If label-era *scoring* reclassified all 52 to full absent, the result is 170/248 = 0.685, or 0.714 without
       unknown faces.
     - Any partial face that was filled in after 2010 raises these numbers. That is unmeasured.
   - A second failure drops DC (plan §2.4).
2. **O2: a post-hoc amendment to G2, labelled as such**, for faces that carry point labels.
   - The check moves to station level.
   - It must be **face-weighted** (for example, a per-face pass rate on interior labels landing on GIS-absent
     stations), because pooled labels weight full-absent faces by about 10.6 labels per face and full-present faces
     by only about 5.3.
   - Crossing stations, unobserved stations, trim-only faces (require ≥ 2 interior labels) and the 10 unknown faces
     get rules fixed in advance.
   - It is validated on **QC-b (fresh)**, not QC-a.
   - It is locked **before** the Houston P0-H numbers are unsealed, so the gate change is also blind to Houston.
3. **O3: accept the pre-registered drop of DC** and move the slot to a backup city (survey ranks: Madison, West
   Chester).

Neon's and my shared view: pick O2 only if Jon judges the gate miscalibrated for DC's base rates, which have about as
many partial faces as full-absent ones. The case for that is H1. The open question is H2, and the spot-check (0) is
the cheapest way to size it. O1 on its own is unlikely to pass.

## Files
- `gates/g1b.json`, `gates/g2.json` are the gate outputs of record.
- `raycast/raycast_qc_a.{csv.gz,json}` is the face table.
- `g2_diag/g2_diag.{py,json}` is the diagnostic script and its output.
- `g2_diag/capture_dates.sql` and the sha256 of its extract are here. The extract itself is in
  `~/Git/labeler-wt/whole-face-246/g2_diag/`.
- Labels are keyed `dc:<label_id>` in all code. The raw extracts stay off git.

## Update 2026-12-20: O0 under way
Jon: "go with the recommendations that you and Neon agree on", i.e. O0 first. Nothing else in DC has run.
- Sheet: `scripts/dc_g2_spotcheck.py` (plan on klone job 44435987, render, sheet), output in
  `~/Git/labeler-wt/whole-face-246/dc_spotcheck/index.html`. Plan: `g2_spotcheck/spotcheck_plan.csv`.
- Strata reproduced exactly (OSM full present 32, none 15, partial 4, unknown 1). Sampled: all of none, partial
  and unknown, and 10 of full present (seed 246). That makes 30 faces; 27 have an interior label (3 have only
  corner-trim labels).
- 39 cards, blind to date and role: 13 are the label's own panorama (2011-2015). Google no longer serves the label's
  panorama for the other 14 faces. 26 are the newest panorama in the location's GSV history (2012-05 to 2026-09,
  mostly 2024-2026).
- Reading: historical no + current yes = built after the pano; no + no = 2023 GIS false present; historical yes =
  label error or wrong face. For the 14 faces without a historical card, only "is there a sidewalk now" is answered.
- Found on the way: Google has turned down `GeoPhotoService.SingleImageSearch`, the lat/lng lookup behind
  streetlevel 0.12.x `find_panorama`; 0.13.0 works. No production path in this repo calls it (by-id lookups and
  tiles still work); the sheet was rendered from a scratch venv with 0.13.0.
- Do not open `dc_spotcheck/cards.csv` (card -> face and role) until the verdicts are exported.

## O0 result, 2026-12-21 (Jon's blind verdicts, scored after export, then sanity-checked)
Verdicts: `g2_spotcheck/verdicts.json` (exported 2026-12-21T14:28Z, items sha 030e998f67069de9); the card key
`g2_spotcheck/cards.csv` was opened only after export. 39 cards, 27 faces, 9 notes, 7 cards "looked around".
A first score (commit db3f317) is withdrawn: its note match missed "abruptly end in" (face 1663), and it took the
verdicts at face value where the sanity check below finds they answer a different question.

### Sanity check (Claude, looking at the 16 cards that are historical, noted or "no sidewalk")
- **The rubric asked about the spot under the ticks; six "sidewalk" verdicts describe the image instead.** On
  `183c5849` (2969), `3f31db85` (18279), `1634127e` (1663), `43da3efe` (941) and `0d82a920` (12684), Jon's note says
  the sidewalk ends about halfway in, and on each card the centre itself is grass, dirt or curb. Read at the spot,
  these are **no sidewalk**: the NoSidewalk label sits exactly where the walk stops, so the label is right and the
  face was partial at capture. `f8c54dea` (13330) has a gravel strip at the curb at the spot (Jon: "might be
  partially gravel"); under the rubric, gravel is not a paved walkway, so this is no sidewalk or can't tell.
- **The cards do not show which side of the street the face is on.** The ticks give a bearing only; for a label
  10-30 m away the centre runs down the street with a kerb on each side. `e549d04d` (3971, 19 m) and `86efcbe5`
  (8911) have a sidewalk on one side and none on the other; `95c3b299` (17625, 31 m) is too far to tell. Those
  verdicts cannot be scored.
- **"Current" is the newest pano in the location's history, which can be old:** for 12684 it is 2012-05, so that
  face says nothing about today.
- `1ad2b3c3` (22484, 2022): the "ends" in Jon's note is at the far right; the spot is grass under a tree, so no
  sidewalk, as rated. `a52e3d68` (5092, 2011): no sidewalk at the spot, as rated. `867f0006` (22420): a clear
  sidewalk at a crosswalk corner, so a label error or a corner projection.

### Re-read at the spot (Claude's reading, not Jon's verdicts; Jon to confirm)
At the label's own pano (13 faces, 2011-2015):

| reading | faces |
|---|---|
| no sidewalk at the spot then, sidewalk now (built or filled in since) | 8: 1878, 22172, 14838, 5092, 941, 2969, 18279, 1663 |
| gravel strip at the spot (not a paved walk) | 1: 13330 |
| side of street ambiguous or too far | 3: 3971, 8911, 17625 |
| clear sidewalk at the spot: label error or projection | 1: 22420 |

Today: 26 faces have a current card (13330 has only its historical card). Of those, 12684's newest pano is 2012,
so 25 faces have a 2018-2026 pano; 24 were rated sidewalk and 22484 (2022) no sidewalk.

### Neon's objections (round dcg2, 2026-12-21), accepted
Neon objected to the re-read above (`g2_spotcheck/neon_dcg2.json`). Claude checked each point against
`cards.csv` and accepts them:
- **The audit was one-sided and unblinded.** Claude looked at 16 of 39 cards, after opening the key, and overrode Jon
  only where that helped H2. The 23 current "sidewalk" cards were never re-read, though they carry the same
  side-of-street flaw. That flaw biases a rater toward "sidewalk", which hides GIS false presents. So the re-read
  table is Claude's unblinded reading, kept apart from Jon's blind verdicts. It is **not** evidence that change since
  the label era dominates.
- **The "today" count was wrong** (corrected above to 24 of 25).
- **Sampling weights were dropped.** Full present was sampled 10 of 32 (weight 3.2) and the other strata in full.
  Every rate must be Horvitz-Thompson weighted.
- **Missing panos are not random.** Google no longer serves 14 of the label panos, all from the oldest years.
- **"Ends at the label" is not proof of construction since.** A full-present face may have up to 10% absent stations,
  so a gap near a corner can be within the class. Read it with the face's built_frac and its current card.
- G1b agreement with OSM does not check DC GIS independently (DC's OSM may be traced from it), so G2 must not be weakened.

### Plan agreed by Claude and Neon (for Jon)
1. **Stage 1, before any engineering: a blind re-rate of today's imagery.** Rate all 25 current cards whose
   pano is 2018 or later, shuffled with about 12-15 current cards from QC-a full-absent and partial faces as decoys
   (about 40 cards, about 15 minutes). Each card is rendered under the new rules: the question in PS terms, the
   side-of-street caption, a small overhead map with the camera and the face, and an "ends here" verdict. QC-b stays
   untouched. The result is the stratum-weighted GIS false-present rate on today's imagery:
   - at most 10%: go to stage 2;
   - 10-15%: look at the failure modes first;
   - over 15-20%: O3, drop DC.
2. **Stage 2: O2-temporal.** This is the station-level G2 from O2 plus the label-era vintages from O1:
   - DC GIS 2010-2023, harmonised;
   - a label is dropped only where its station goes absent then built (unobserved then built is not dropped);
   - a blind current-imagery audit, G2-delta, covers the dropped faces;
   - thresholds: S_mean at least 0.75 and G2-delta at least 0.85;
   - frozen before QC-b and labelled as spending the one revision plus a post-hoc amendment.

   Neon's full rule text is in `g2_spotcheck/neon_dcg2.json` (D2). Freezing it is Jon's decision.
### Rule changes for any later spot-check sheet (Jon agreed 2026-12-21; nothing re-rendered yet)
Jon agreed that a sidewalk ending at the spot is "no sidewalk" at the spot. He had read the question as being about
the image; it was meant to mirror Project Sidewalk, where a NoSidewalk label marks the point where sidewalk is
missing. So the re-read above stands as the rubric's intended reading.
0. Ask the question in PS terms: "Would you place a No Sidewalk label at the dot?"
1. Mark the ground point, not just a bearing: a dot at the label's depression angle (camera height 2.5 m), plus a
   caption saying which side of the street the face is on ("the face is the kerb to the LEFT of the dot").
2. Add a verdict **"ends here"** (the sidewalk starts or stops within about 5 m of the dot), so a boundary is not
   forced into sidewalk or no sidewalk.
3. Label a card "newest available (year)", and drop the current card from the "now" count when its newest pano is
   older than 2018.
4. Score notes with a fixed keyword list reviewed by hand, never a substring match.
5. Build with the `review_sheet` module that has undo (Ctrl+Z). It is on the open PR 233 -> 234 -> 236 -> 243 stack;
   this branch's copy predates it, which is why the O0 sheet had no undo.

## Stage 1 re-rate, built 2026-12-21 (awaiting Jon's verdicts)
- Script `scripts/dc_g2_rerate.py` (plan on klone job 44484029, render on the Mac with streetlevel 0.13, sheet built
  with the PR 243 review-sheet module for undo). Page: `~/Git/labeler-wt/whole-face-246/dc_rerate/index.html`.
- 39 cards, shuffled (seed 249): 25 targets (the O0 full-present faces with a 2018+ current pano; targets reuse the
  pano O0 showed) and 14 decoys (7 full_absent, 7 partial, fresh QC-a M2 faces, seed 248). Skipped: 13330 and 12684
  (newest pano 2011 and 2012) and two decoy draws with no 2018+ pano (`g2_rerate/skipped.json`). M2 sizes reproduce
  (118 / 68 / 52 / 10).
- Each card: crop centred on the face's kerb point (label station, 7 m off the centreline to the face side), dot plus
  a +-5 m bracket along the face, a LEFT/RIGHT caption, and an overhead map. Question: "would you place a No Sidewalk
  label at the red dot?" Verdicts: sidewalk, no sidewalk, ends here, setback, can't tell.
- The card key (`cards.csv`, `sheet_cards.csv`) is not opened until Jon exports. Scoring (Horvitz-Thompson weights:
  O0 osm strata, full present 32/10) is added after export.

## Stage 1 result, 2026-12-21 (Jon's blind verdicts, scored after export)
Export `g2_rerate/verdicts.json` (14:56Z, items sha da29ce6bf814b803, matches the page); key `g2_rerate/sheet_cards.csv`
opened only after export. All 39 rated. Seven ratings came 0.7-0.9 s after the previous one; that is faster than
deliberate but slower than a double click (the PR 243 review's double-click hazard), so they are kept.

| cards | sidewalk | no sidewalk | ends here | can't tell |
|---|---|---|---|---|
| targets (GIS full_present), 25 | 23 | 1 (22484, 2022 pano) | 0 | 1 (10143:left: gravel or paved path?) |
| decoys, GIS full_absent, 7 | 0 | 7 | 0 | 0 |
| decoys, GIS partial, 7 | 0 | 3 | 4 | 0 |

- **The rater is not biased toward "sidewalk":** every decoy agreed with its GIS class, and four of the seven partial
  decoys were rated "ends here".
- **GIS false present on today's imagery, Horvitz-Thompson weighted** (O0 strata; full present 32/10 = 3.2, the
  others 1; weight total 44.8): 1.0/44.8 = **0.022**. Counting the can't-tell face as false present: 4.2/44.8 =
  **0.094**. Unweighted Wilson 95%: 1/25 gives 0.007-0.195, and 2/25 gives 0.022-0.25.
- **Gate (agreed beforehand): at most 10% means stage 2.** Both readings are under 10%. The interval is wide
  (n = 25), and its upper end passes 15%, which is why stage 2 keeps G2-delta, a blind check on current imagery of
  every face that is dropped as built since.
- 22484:left (OSM none, 2022 pano, 6 m) is either a 2023 GIS false present or construction in 2022-23. It goes into
  stage 2's G2-delta audit if dropped there.

**Reading:** the 2023 GIS agrees with today's imagery at the label spots. O0's disagreements on full-present faces
are therefore change since the label era plus label or projection error, not GIS false presents. Next is stage 2
(O2-temporal), whose rule must be frozen by Jon before QC-b is touched.

### Neon on the stage-1 result (round dcg3, `g2_rerate/neon_dcg3.json`)
- **Stage 1 passes**, on one condition: audit the fast ratings first. Neon notes that the unweighted Wilson bounds
  are the wrong interval for this estimator. All sampling variance is in the 9 of 32 OSM full-present faces (weight
  3.2); the other 16 faces are a census. The exact hypergeometric 95% upper bound is about 20-22% with the
  can't-tell face counted as sidewalk, and 29-31% with it counted as false present. The two skipped pre-2018 faces
  are informative non-response: counting both as no sidewalk today gives a worst case of 13-17%. G2-delta is there
  to cover that width.
- **Fast-rating audit (Claude, after Neon):** 6 of the 7 fast ratings repeat the previous card's verdict (all
  "sidewalk"). Three of them are weight 3.2 (20102:left, 10143:right, 3971:right). The seventh (3598:left) followed a
  "no sidewalk", so it is a deliberate change. Under Neon's rule the six get a blind re-rate, shuffled with 5 unused
  decoys (3 full_absent, 2 partial; seed 250): `dc_rerate/check.html`. Stage 1 closes on that result.
- **Stage 2:** keep the five headline criteria of the dcg2 D2 rule, and freeze six operational rules with them.
  1. Vintage anchoring and monotonic absent->built drops; labels with no capture date are never dropped.
  2. A face stays scored while at least one interior label is left; unobserved stations score 0.
  3. G2-delta audits every face with any dropped label, with at least 10 decoys; sidewalk or setback counts 1, and
     no sidewalk or ends here counts 0.
  4. A harmonisation QA gate for each historical vintage (coverage, taxonomy parity, built->absent at most 2-3%),
     run on QC-a only. The frozen code is dry-run on QC-a before QC-b.
  5. Fallback: 2013-2023 if 2010 fails; 2015-2023 under the same rule if both fail, and O3 if that fails. Never a
     lowered bar, and never an M2 restricted to 2015+.
  6. All other gates stay binding.
- **Houston:** the ratified B2 gate is untouched. Neon would keep P0-H sealed until DC's stage-2 rule is frozen;
  it was unsealed on 2026-12-20 with Jon's approval, so this is noted as a deviation from Neon's preference.
- **Tooling:** a 350-500 ms input lockout after each card loads, added to the review sheet before the G2-delta sheet
  is built.
- **Fix:** the "Run of record" label "False present = 118/248" is P(GIS full absent) = 118/248.

### Fast-rating re-rate: stage 1 closed (2026-12-21)
Export `g2_rerate/check_verdicts.json` (items sha e5c0e16a2597e146, matches `check.html`). All 6 re-rated targets
were rated sidewalk again (20102:left, 10143:right and 3971:right at weight 3.2; 22172:right, 826:left and 941:left
at weight 1). All 5 new decoys were rated no sidewalk (3 full_absent, 2 partial). Over the two sheets the decoys
match their GIS class 19 of 19. The stage-1 estimate stands: GIS false present on today's imagery is 0.022
weighted, or 0.094 counting the can't-tell face. The exact stratified 95% upper bound is about 20-22%, which is
what G2-delta covers. **Stage 1 passes.** Stage 2 waits on Jon freezing its rule.

## Stage 2 rule frozen (2026-12-21)
Jon froze it ("Sure"). Text: `G2_stage2_rule.md`, frozen by the commit that adds it, before any QC-b read.
