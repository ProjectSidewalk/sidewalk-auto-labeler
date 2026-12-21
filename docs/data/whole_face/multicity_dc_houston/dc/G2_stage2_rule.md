# DC G2 stage 2 (O2-temporal): frozen rule (issue 246)

**Frozen by Jon on 2026-12-21** ("Sure", in answer to "freeze the DC stage-2 rule as written"). The freeze is the
commit that adds this file. It was made before QC-b was touched: no QC-b face, label or ray-cast output has been
read. Rule text: Claude and Gemini 4 Neon (`gemini-4-neon-xhigh`), rounds dcg2 (D2) and dcg3 (D2):
`g2_spotcheck/neon_dcg2.json` and `g2_rerate/neon_dcg3.json`. Background: `G2_failure_report.md`.

**What this spends.** This is DC's one allowed revision (plan section 2.4) **plus a post-hoc amendment to G2**, made
after G2 failed on QC-a. It is labelled as such wherever DC's G2 is reported, next to the original QC-a failure,
P(GIS full absent | M2) = 118/248 = 0.476. Any failure on QC-b drops DC (O3: move the slot to Madison or West
Chester). Houston's ratified B2 gate is not affected.

**Why it is justified.** On today's imagery, stage 1 found the 2023 GIS false present at 0.022 weighted (0.094 at
worst; exact upper bound about 20-22%), with 19 of 19 blind decoys matching their class. So the QC-a failure comes
from change since the label era and from point labels scored against whole-face classes, not from a faulty GIS.

## 1. Metric: face-weighted station-level mean, S_mean
1. **Labels.** NoSidewalk labels, not invalidated, keyed `dc:<label_id>`. Each is projected to its station on its
   face (the exact projected station, no tolerance padding).
2. **Interior labels.** Drop corner-trim stations, defined geometrically from the segment endpoints as in G2, so
   unknown faces are treated the same as known ones. Crossing stations are excluded only if derived from explicit
   crosswalk polygons and at most 5% of interior labels; otherwise they score 0.
3. **M2.** Faces with at least 2 interior labels. Report the excluded count; flag if more than 15% of faces are
   excluded as trim-only or crossing-only.
4. **Per face.** s_f = a_f / (a_f + b_f + u_f): a = stations absent in the 2023 GIS, b = built, u = unobserved.
   Unobserved stations stay in the denominator and score 0.
5. **Unknown faces.** GIS class unknown: s_f = 0, and the face **stays** in the denominator.
6. **S_mean.** (1/F) times the sum of s_f over M2 faces after the drops in section 2, each face weighted equally.
   Diagnostics, which do not gate: known-only S_mean, P(unknown | M2), S_mean on faces with at least 2 distinct
   users, the binary majority-pass rate, and the per-face distribution of s_f.

## 2. Temporal alignment: label-era drops
1. **Vintages.** DC Planimetrics 2010, 2013, 2015, 2017, 2019, 2021 and 2023, all evaluated on the same canonical
   station grid. A vintage is used only if it passes the QA gate in section 4.
2. **Anchor.** For a label with a non-null pano capture date, v_anchor is the latest admitted vintage at or before
   pano_year (the earliest admitted vintage if pano_year is earlier). Labels on panos more than 1 year before the
   earliest admitted vintage are excluded and counted. Labels with a null capture date are never dropped.
3. **Drop rule.** A label is dropped iff:
   - its 2023 station is built;
   - its v_anchor station is **absent** (never unobserved);
   - it is not built in any vintage before v_anchor;
   - the transition is monotone (no built -> absent -> built flicker).
   Unobserved -> built is never a drop. This rule also replaces the original 2019-2023 "unchanged" filter for
   absent -> built changes, so those enter G2-delta too. Built -> absent faces (demolition) stay excluded as
   non-stationary.
4. **Faces after drops.** A face stays in S_mean while at least 1 eligible interior label remains. It leaves only
   when all its eligible interior labels are dropped. P(unknown | M2) is evaluated on the post-drop M2.

## 3. G2-delta: blind check of the drops on current imagery
1. **Trigger.** Run G2-delta whenever more than 5% of M2 faces have at least one dropped label. If the trigger is
   met, audit **every** face with at least one dropped label, partially dropped faces included.
2. **Cards.** One card per affected face: the dropped label at the median position along the face, with a 2018-2026
   official Google pano. Cards use the stage-1 format: question in PS terms, dot plus bracket, LEFT/RIGHT caption,
   overhead map, "ends here" verdict. The page is built on the review-sheet module with undo **and** a 350-500 ms
   input lockout after each card loads.
3. **Decoys.** At least 10 decoys (about 35% of the sheet) from QC-b full_absent and partial faces. Calibration
   check: at most 10% of full_absent decoys rated sidewalk or setback, otherwise the sheet is void and re-run.
4. **Scoring.** Sidewalk and setback (a paved setback walk) count 1. No sidewalk and ends here count 0. Where there
   is no 2018+ pano, or the spot is occluded (can't tell), allow one blind check on DC GIS 2023 orthoimagery; still
   can't tell counts 0. Face-weighted.
5. **Re-rate rule.** A target rated within 1 s of the previous card **with the same verdict** gets one blind re-rate
   shuffled with decoys; the re-rate counts.

## 4. Harmonisation QA gate (per historical vintage, on QC-a and non-QC-b streets only)
Admit 2010, 2013, 2015 or 2017 only if all of these hold:
- spatial completeness: citywide coverage, with no missing tiles or wards;
- sidewalk taxonomy parity: the same feature class or FEATURECODE meaning as 2019-2023, checked on the layer's
  domains and on unpaved or park paths (10143:left and 13330:left are the known edge cases);
- continuity of total sidewalk area and length;
- built -> absent reverse transitions at most 3% of stations against the next vintage;
- no single-vintage transition cliff.

Then the frozen code is run on QC-a, as a check that it runs correctly, before QC-b. No threshold is changed on QC-a.

## 5. Pass thresholds (QC-b)
- **S_mean >= 0.75** (unknown faces scored 0) **and P(unknown | M2) <= 0.10**.
- **G2-delta >= 0.85** confirmed sidewalk at the spot, face-weighted, when triggered.
- G1b, the G2 false-absent check and the G2 side check stay binding, unchanged.

## 6. Fallbacks, fixed now
- **2010 fails QA, 2013 passes:** run 2013-2023 under the same thresholds.
- **Both 2010 and 2013 fail:** run 2015-2023 under the same rule.
  - Do not lower 0.75, do not add visual drops for pre-2015 faces, and do not restrict M2 to panos from 2015 on.
  - If it fails on the QC-a dry run, Jon may abort early (O3); if it fails on QC-b, O3.
- **Any frozen gate fails on QC-b:** O3.

## 7. Not changed by this rule
Houston B2 and P0-H; the G1b, G2 false-absent and side-check definitions; QC-a/QC-b membership.
