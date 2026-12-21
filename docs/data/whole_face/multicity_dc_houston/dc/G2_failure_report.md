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
  - **False present = 118/248 = 0.476 → FAIL.** Counting only faces with labels from 2 or more users gives 71/150.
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

## O0 result, 2026-12-21 (Jon's blind verdicts, scored after export)
Verdicts: `g2_spotcheck/verdicts.json` (exported 2026-12-21T14:28Z, items sha 030e998f67069de9); the card key
`g2_spotcheck/cards.csv` was opened only after export. 39 cards, 27 faces, 9 notes, 7 cards "looked around".

**Now (newest pano, one per face):** sidewalk on 26 of 27 faces. The exception, `dc:22484:left` (2022-07, 2.8 m),
has a sidewalk that stops at the label. So a 2023 GIS false present is rare: at most 1/27 here, and that one is a
partial face, not a face with no sidewalk.

**At the label's own pano (13 faces, 2011-2015), using the reading fixed in advance:**

| reading | faces | which |
|---|---|---|
| no sidewalk then, sidewalk now: built after the pano | 4 | 14838:right, 22172:right, 1878:right, 5092:right |
| sidewalk then, and it **ends at the label** (Jon's note): partial then, full now | 3 | 941:left, 2969:left, 18279:right |
| sidewalk then, no end noted: label error or wrong face | 6 | 3971:right, 13330:left, 17625:left (30 m away), 22420:right, 1663:right, 8911:right |

Jon's notes flag a sidewalk that "abruptly ends about halfway into the image" on 7 cards. The card is centred on the
label, so these labels mark the end of a sidewalk, which means a partial face at capture. Where a newer pano exists,
it shows sidewalk with no end, so the gap was presumably filled in since (or the newer camera sees the face from
elsewhere; not separable from the cards). Two other notes are surface material (gravel or asphalt), still rated
sidewalk.

**What this says about H2.** The 2023 GIS is right about today on these faces. The disagreements come from change
since the label era (7 of 13, about half) and label error or wrong-face projection (6 of 13), not from GIS false
presents. With n = 13 the split is rough: Wilson 95% intervals are 0.29–0.77 for change and 0.23–0.71 for label error; for a GIS false present now, 1/27 gives 0.01–0.18.
