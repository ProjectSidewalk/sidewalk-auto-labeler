# G4 build plan: GSV coverage for Houston (issue 246), r3 (Neon consensus, awaiting Jon), 2026-12-20

Jon asked for this plan on 2026-12-20, to be settled with Neon before anything runs. Plan sections: §4.1 (G4a, G4b),
§4.2 (historical panos, B2), §2.3 (G3). DC's G4 waits on DC's G2 path (the spot-check sheet is with Jon) and reuses
everything here unchanged.

## Where Houston stands
- B2 is ratified. Route H-L18 (HGAC 2018 alone) is in force in region 10.
- Outside QC: 584 full-absent and 945 full-present eligible, in-scope, city-maintained faces.
- **G3 needs at least 300 GSV-covered full-absent faces outside QC**, then Houston's G5.
- The H-L18 pano window is **2018-01 to 2020-12** (§4.2). So current coverage is necessary but not sufficient:
  in-window retention `r` is measured separately, at B2 on QC-a.

## New fact since the plan (verified 2026-12-20)
Google has turned down `GeoPhotoService.SingleImageSearch`, the lat/lng lookup behind streetlevel 0.12.x
`find_panorama`. The response is HTTP 200 with the body "decommissioned and turned down".

Two other paths still work:
- the lookup by pano id (`find_panorama_by_id`), including each pano's `historical` list, which reaches 2026 entries;
- the coverage-tile enumeration that `main.py --scan-only` uses.

B2's design (§4.2) needs only these two paths: scan, history lists, then re-fetch by id. Any new code that searches by
lat/lng must pin streetlevel ≥ 0.13.0; the repo's pin stays as it is.

## Steps
**T0. Facts, read-only, on the makelab1 catalog host** (live master; one batched session; the one-timeout STOP rule
applies; no collector or scheduler is touched). List for Houston TX, Washington DC and Seattle WA:
- the latest GSV run file name and date (grid runs: one pano per 20 m grid point, current imagery only);
- any `street_walks` row (a drive-network walk; if one exists, its per-edge coverage replaces the grid proxy, §4.1);
- any `history_harvests` row from the #442 capture-history crawl (the tracker's `_gsv_history_` CSV).

Copy the needed files to klone by `cat | ssh` through the Mac, with sha256 recorded and nothing else read.

**T1. G4a calibration on Seattle.**
- Run the §4.1 proxy on Seattle's snapshot over #201's edges and compare it with #201's actual selection
  (`gsv_panos.csv`).
- A face counts as covered if the snapshot holds at least 2 distinct panos that are:
  - within 10 m cross-track;
  - more than 12 m from either end;
  - at least 8 m apart.
- Pass requires all three:
  - agreement ≥ 0.85;
  - |signed bias| ≤ 0.10 overall;
  - the same bound separately for edges under 80 m and for edges of 80 m or more.
- On failure, the proxy only ranks streets, and `cov_h` falls back to 0.70.
- A walk, if T0 finds one, is calibrated the same way.

**T2. G4b and the G3 count on Houston.**
- Apply the proxy, on the PS-edge geometry in EPSG:32615, to every frame face (`p0h/results/p0h_faces.csv.gz`).
- Report:
  - coverage of H-L18 full-absent faces outside QC: **≥ 50%** to pass;
  - coverage of H-L18 full-present faces outside QC: **≥ 60%**;
  - **covered full-absent faces outside QC** for G3 (≥ 300), both raw and scaled by `r` once B2 has measured it;
  - each of these by density tercile and by way type.
- The snapshot is from 2026-10-21. A face covered now may have had no pano in 2018–2020, which is why T3 exists.

**T3. B2 smoke test on Houston QC-a**: the only provider contact before G6, and run only after T2 passes.
- Run `main.py <QC-a G5 polygon> --scan-only` on klone.
- The history extension (§4.2 steps 1–5): history entries, then re-fetch by id, then own position, then the
  mid-block, cross-track and spacing rules.
- Measure in-window retention `r` for the window 2018-01 to 2020-12, among panos nearest mid-2019. That is the centre
  of H-L18's window; the plan's "nearest mid-2022" applies to the 2019–2023 window, which H-L18 does not use.
- These panos are the ones G5's cards will show.
- If T0 finds a #442 history harvest for Houston, `r` is first estimated from it, at no provider cost, and T3 then
  confirms it on QC-a.

**T4. Report to Jon.** It holds T1 to T3, G3's count (`covered × r`) and the recommendation. Nothing downstream
(G5, the freeze, G6, G7) runs before Jon reads it. Inputs are archived to makelab2 with his permission for that write.

## Decisions for Neon
- **D-G4a:** use H-L18's window centre (mid-2019) for in-window pano choice. The plan says "nearest mid-2022",
  which belongs to the 2019–2023 window.
- **D-G4b:** compute G3's count as `covered_now × r`, with `r` from QC-a (or from the #442 harvest, checked on QC-a),
  instead of counting in-window coverage on the whole frame. Counting the whole frame would need history lookups on
  about 1,500 faces outside QC before the freeze.
- **D-G4c:** T3 runs only if T2 passes. If T2 fails G4b, Houston is dropped for GSV under the plan, and the backup
  city takes the slot (D1).
- **D-G4d:** the streetlevel finding changes no gate. Lat/lng search is not on B2's path. Only new code pins ≥ 0.13.

## r2: changes from Neon's review (`p0h_decisions/g4r1.{md,json}`); these override the steps above where they conflict
1. **Target date (D-G4a).**
   - In-window choice targets HGAC 2018's own capture epoch, not the window's midpoint: the date in HGAC 2018's
     metadata (read in T0), else mid-2018. The reason is that sidewalks are built far more often than removed, so
     drifting forward biases toward false absent.
   - Date preference applies only after the window and spatial filters, so it can never lower `r`.
   - A face's panos come from one capture month where possible. The share of faces with mixed dates is logged.
2. **Candidate set (major).** The candidates are `{scanned pano} ∪ its historical list`, with the window
   inclusive at year-month precision and undated entries dropped and counted. Ids are de-duplicated across
   neighbouring panos before any re-fetch or spacing check. Whether `historical` includes the pano itself is
   checked, not assumed.
3. **G3 estimator (D-G4b).**
   - `r` is estimated on **full-absent faces only**, as two ratios:
     - B2 in-window over proxy-covered (the matched ratio);
     - B2 in-window over B2-current (true retention).
   - Each gets a 95% CI clustered by street.
   - The estimate of G3's count is `covered_now × r_absent`, with a CI:
     - lower bound ≥ 300: pass;
     - upper bound < 300: fail;
     - otherwise **undecided**, reported to Jon with the option of direct history lookups on a stratified sample of
       faces outside QC.
   - If T0 finds a #442 harvest that covers region 10 with each pano's own position, in-window coverage is computed
     on all 584 faces from it. It is checked on matched QC-a faces, requiring `|r_B2 − r_442| ≤ 0.10`.
4. **Fail paths (D-G4c).**
   - If T1 (G4a) fails, the proxy cannot drop Houston. Stop after T1 and T2 and ask Jon whether to measure directly
     with T3 or a stratified scan-only sample.
   - If T1 passes and T2 fails G4b, skip T3 and report. The backup city starts only on Jon's sign-off.
   - If full-absent coverage passes G4b but the count sits at 292–299, flag that G3 needs B2 to find more than the
     grid did.
5. **Turndown safeguards (D-G4d).**
   - Before T3, grep every code path T3, G5 and G6 use for `find_panorama(`. Only `scripts/dc_g2_spotcheck.py` has
     it today.
   - In T0, check the last several tracker runs per city (dates, rows, coverage) for a silent collapse after the
     turndown.
   - `find_panorama_by_id` on 0.12.10 was verified working on 2026-12-20, so the repo pin stays. A uniform upgrade to
     0.13 is a separate decision for Jon, and is not made inside this plan.
6. **Snapshot hygiene (major).**
   - T1 and T2 keep official Google driving panos only, using the tracker's whole-string `© Google` rule, and drop
     third-party and photosphere panos.
   - T1 uses the Seattle snapshot closest in date to #201's `gsv_panos.csv`.
   - T0 confirms the same grid step (20 m) and collector parameters for Seattle and Houston.
   - T1 calibrates the same snapshot type (grid or walk) that T2 applies.
7. **Geometry (major).**
   - "Cross-track", "> 12 m from either end" and "≥ 8 m apart" are all along-track or perpendicular distances on
     the UTM polyline, exactly as in #201's implementation (read and cited before coding).
   - Faces on edges under 32 m are reported as their own row, never silently counted as uncovered.
   - T1's unit is the face, as in T2. Houston edges whose drive lines sit more than 10 m from the PS centerline are
     counted.
8. **Strata (major).**
   - T4 reports stratum-level `cov_h`, with `r` folded in or the 0.70 fallback noted.
   - `r` is broken down by class, density tercile and way type, with cell counts.
9. **QC-a geometry (major).**
   - T3's scan polygon is a MultiPolygon of 25 m buffers around the G5 streets of QC-a, never an enclosing hull.
   - Scanned panos are clipped to that buffer before any history lookup.
   - QC-a's spread across region 10 is stated (it was carved by density tercile × way type), and r's
     representativeness is caveated if QC-a clusters.
10. **Operations (minor).**
    - T3 runs as sbatch on a klone compute node. These had outbound HTTPS for the C1 ArcGIS pulls.
    - The selected pano ids, headings and raw metadata for G5 are copied to makelab2 at once.
    - Every transfer carries a sha256 on both ends.
    - City settings (CRS, window, target date, snapshot type) are parameters, so DC reuses the code.

## r3: Neon round 2 (`p0h_decisions/g4r2.{md,json}`), no fatal objections; adopted and overriding r2 where they conflict
- **The G3 estimator is locked to the 2×2 form.** On QC-a full-absent faces, tabulate proxy-covered `P` against
  B2-in-window `B`. Then estimate `Ĝ3 = N_P · p̂(B=1|P=1) + (584 − N_P) · p̂(B=1|P=0)`.
  - True retention is a diagnostic only.
  - Post-stratify to the outside-QC full-absent shares by density tercile × way type when the QC-a shares diverge
    (sparse cells collapse by way type).
  - The CI comes from a street-clustered bootstrap, reported with cluster count K and face count n.
  - #442, if used, must give the same denominators and pass `|r_B2 − r_442| ≤ 0.10` on matched faces, or it falls
    back to B2.
- **The © Google filter applies everywhere.** It covers T1, T2, T3 (scanned and re-fetched historical panos) and any
  #442 rows, and accepts year-stamped `© YYYY Google` (the tracker's whole-string rule). The distinct copyright
  strings and the drop counts are logged first.
- **Short edges:** "uncoverable" means edges of **32 m or less**.
  - T1 (G4a) runs on edges over 32 m, matching #201's eligible set, with short edges reported separately.
  - T2's G4b denominators keep all 584 / 945 faces, with over-32 m rates reported alongside. These denominators are
    fixed before running.
- **Fail-path control flow.**
  - In the 292–299 zone, T3 runs automatically and T4 flags it.
  - A grid-step or collector mismatch between Seattle and Houston, or a walk that only Houston has, goes to the same
    stop-and-ask-Jon path as a T1 failure.
- **makelab2.** r2 item 10 is withdrawn. T3's outputs are staged on durable klone storage (`/gscratch/makelab`) with
  a sha256 manifest, and they go to makelab2 only with Jon's permission for that write.
- **T3 robustness.**
  - A smoke probe comes first (1 tile, 5 panos, as sbatch). It checks Google egress from compute nodes and that
    `historical` entries carry year-month dates.
  - The full run throttles, uses exponential backoff on 429/5xx and checkpoints to durable storage.
  - Failed or None lookups are logged apart from undated and out-of-window panos. **T3 is invalid if unresolved
    lookups exceed 2%.**
- **Scan geometry.**
  - The 25 m MultiPolygon covers **all** eligible QC-a G5 faces, covered by the proxy or not.
  - `main.py --scan-only` is read first, to check it prunes tiles per component (`tiles_intersecting` with the 50 m
    edge buffer). If it doesn't, scan per component and union the results.
- **T0 additions.**
  - List all Seattle GSV runs, with dates, grid step and collector settings.
  - Read the `street_walks` schema.
  - If the latest run collapsed, use the latest healthy one.
  - Read HGAC 2018's metadata from the Houston service on klone, not from the tracker. If it gives a range, use its
    midpoint. Ties go to the earlier month, and a mixed-date fallback minimises the largest distance from the target
    date.
- **Grep before T3:** `find_panorama\b|find_panorama_async|SingleImageSearch`.
- **Offset drive lines:** count the faces uncovered at 10 m cross-track that qualify at 25 m.
- **Strata:** report raw QC-a cell counts beside every stratum `cov_h`.

**Status:** Claude and Neon agree on this plan. **Nothing has run.** T0 (read-only on makelab1) is the first step
once Jon approves.
