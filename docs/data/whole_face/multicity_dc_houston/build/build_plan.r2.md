# Build plan r2: P0-H and the DC truth build (issue 246), 2026-12-18

Implements the APPROVED pre-collection plan (below). Covers: B5 (new scripts/gis_face_truth.py), the QC carve-out
part of B6, gates P0/P0-H, G1, G1b, G2. Out of scope: G4, B2, B4, G5, the rest of B6, any imagery-provider call.
r1 is kept as build_plan.r1.md; Neon r1 (reject, 2 fatal / 5 major / 1 minor) is answered in section R.

## Jon's decisions, 2026-12-18
- Phase A (core, line recipe, G1, filters, QC carve) before P0-H; no provisional P0-H.
- G6 dev floor 250 (cluster-adjusted) accepted.
- Branch segmenter-bench-246 to be pushed as a WIP branch at build start, so klone runs check out exact SHAs.

## Facts checked in the repo
- whole_face.py has no city sampler. nosidewalk_zeroshot.load_streets keeps street_edge_id, status, way_type,
  osm_way_id, osm_ways, region_name. Its #5222 side convention: positive centerline offset = LEFT of the edge's
  digitized direction (label_point.street_side, evolution 375); study.sql uses the same.
- study.sql (the SDOT recipe G1 reproduces) splits SDOT units into built vs unimproved (surftype = 'UIMPRV'),
  takes a 1D range_agg union per (edge, side, unit_class) over the trimmed interior, and classes a face 'none' when
  unimproved_frac >= 0.5 (unimp_thr). Its exact CRS, buffer, gap handling and edge join are read from the SQL in
  step A0 before coding (not assumed here).
- Seattle's PS labels for the SDOT study came from read-only Postgres (sidewalk_seattle: label + label_point,
  NOT deleted, NOT tutorial, street_side, correct IS NOT FALSE). M2 = side-resolved NoSidewalk with ns >= 2 or
  ns_users >= 2 (PROTOCOL.md).
- position_check.py's Overpass fetch refuses 'remark' / missing 'elements'. 9(c) density lives in
  whole_face_followup.py. shapely 2.2 / pyproj 3.8 in the Mac venv; analysis-only, kept out of requirements.txt.
- Repo test policy: tests/ covers only what PS consumes; analysis code uses doctests + an offline selftest.

## Conventions used everywhere
- Ids: face_uid = city:edge:side, edge_uid = city:edge, label_uid = city:label_id; uniqueness asserted after every
  concat; validate= on every merge. Side = #5222 (left of digitized direction).
- CRS: Seattle = the CRS study.sql uses (read in A0); DC EPSG:26985; Houston EPSG:32615 (sources EPSG:2278 US-ft).
  pyproj Transformer(always_xy=True); assert source WKID and unit on every load; refuse 3857 for any threshold.
- Manifest (one schema for every external pull: ArcGIS, PS streets, PS labels, Overpass): url/query, params, fetch
  time, sha256, byte length, feature count; Overpass adds osm3s.timestamp_osm_base. A run manifest records git SHA
  (frozen-gate runs refuse a dirty tree), shapely/pyproj/PROJ versions, argv, seed (20261218 + city salt).
- Every QC-scoped gate reads QC-a only. QC-b is not loaded by any gate code path until a recorded revision.

## Phase A: shared core, filters, QC carve, G1 (Mac, local data; the only network is none)
A0. Read study.sql end to end; write down its CRS, buffer distance, edge universe, gap handling, trim order. These
    fix G1's parity run.
A1. B5 core: CRS/unit handling; faces, trim t = min(10 m, L/4), 1 m stations, +-10 m chord tangent.
    Fetch layer (code only, exercised by selftest on mocked payloads): ArcGIS REST reads service metadata first
    (maxRecordCount, spatialReference, coded domains), returnCountOnly + returnIdsOnly, then OBJECTID-batched POST
    with f=json and explicit inSR/outSR (never f=geojson, which reprojects to 4326), asserts unique fetched OIDs ==
    expected count, converts Esri rings by orientation (outer CW, holes CCW) then shapely.make_valid, and is
    resumable (per-batch files) for ckpt preemption. Overpass: real User-Agent, exponential backoff from 30 s on
    429/502/504/at-capacity, refuses 'remark' or missing 'elements', tiled bbox `way[highway](bbox); out geom;`.
A2. Line recipe: split polylines into segments before the 30 deg parallelism filter and nearest-segment side; clip to
    the face buffer; 1D interval union over [t, L-t], so built_frac is in [0, 1]; gap bridging on the clipped
    interior intervals only (after trim); runs per unit class (built, and unimproved where a layer has one);
    far_curb flag = median lateral offset of the face's matched sidewalk (lines) or curb c (DC rays) > 13 m.
A3. In-scope filter, both cities (plan 2.1): eligibility (open; residential/tertiary/secondary/primary; >= 40 m);
    OSM match on osm_way_id AND osm_ways, direct-hit rate >= 95% asserted before the spatial fallback (<= 5 m,
    <= 15 deg) is counted; bridge/tunnel present and not 'no'; junction=roundabout|circular; dual carriageways
    by geometry: oneway=yes or -1 (direction reversed for -1), any way type, same name, directed local-tangent
    bearing difference > 150 deg, within 40 m, with >= 50% lateral overlap (so end-to-end ways never pair).
    DC's median-polygon rule is per face (that side only) and is added in Phase C.
A4. `whole_face.py city-qc`: input = the filtered frame (eligible + in-scope [+ ownership for Houston]). Sort by
    integer street_edge_id; strata = way_type x density tercile under Seattle's fixed cuts 13.7 / 16.4 (density in
    the city's metric CRS over the full PS street network, as 9(c)); sparse cells (< 2 streets) merge into the
    adjacent tercile and are logged. A seeded permutation per stratum gives each street a rank; QC = rank prefix,
    QC-a / QC-b alternate within that prefix. Growing QC within the cap only extends the prefix, so an inspected
    street can never return to the study pool. Writes qc_holdout.csv (edge_uid, qc_split, stratum, rank) and its
    sha256 immediately. Houston: >= 90 streets per half, capped at 20% of the filtered frame; if the cap binds,
    the cap wins and the shortfall goes in P0-H's report to Jon.
A5. `g1` on Seattle (SDOT lines + streets_seattle.geojson vs sp_face.csv.gz, sha 3768d98a...), two runs:
    (a) parity: the gap setting study.sql uses, built AND unimproved lines, truth via study.sql's own rule;
        gates: 4-class agreement >= 97%; |d built_frac| <= 0.05 on >= 95% overall and separately on curved edges
        (chord/length < 0.97); side agreement on one-sided streets reported.
    (b) the plan's recipe (8 m bridging): must also pass, or every face it moves is listed with its driveway
        deltas and taken to Jon before Phase B.
    Also: B5's side sign checked against study.sql's ps_side on every Seattle face (must be 100%).
A6. `selftest` (offline, seconds; run on the Mac and in klone's env before every sbatch): CRS (EPSG:2278 US-ft
    control point, 3857 refusal, always_xy); id uniqueness; mocked ArcGIS (paging, truncation / OID-count
    mismatch, multi-ring polygons with holes); mocked Overpass (remark, missing elements, backoff schedule); line
    recipe (L-shaped corner wrap, overlapping lines capped at 1.0, curved side, #5222 sign, 0/8/15 m bridging,
    far_curb); in-scope filter (bridge=yes vs no, tunnel, roundabout, oneway=-1 pair, cross-way-type pair,
    end-to-end non-pair, spatial fallback); city-qc (row-order invariance, QC-a/QC-b/study disjoint, prefix-stable
    growth, sparse cells). Phase B and C add their own cases (below).

## Phase B: Houston P0-H (CPU sbatch on klone, /gscratch/scrubbed after a test write)
B0. Klone env: check shapely/pyproj/PROJ (provision a venv in home if missing); run selftest there. Read-only
    metadata peek of the Houston centerline and sidewalk services (fields, WKID, maxRecordCount, ownership /
    maintenance field present?).
B1. Pull Houston PS streets and Overpass ways; apply eligibility + in-scope (A3).
B2. Ownership (plan 2.3, P0-H item 4): if a maintenance/jurisdiction field exists, pull centerline features over
    per-region buffered hulls of the PS frame (not one outer bbox) and keep city-maintained edges (match rule
    logged); if not, drop primary and secondary roads. This frozen frame is the input to everything below.
B3. Pull HPW 2022 (layer 0) and HGAC 2018 (layer 1) over the same per-region hulls.
B4. `city-qc` on the frozen frame.
B5. `p0h`, items 1-6, all on the frozen frame: item 2 per PS region, present = built_frac >= 0.9, both directions,
    a region with < 30 present faces in either layer = fail; item 3 QC sizing; item 6 counts strictly outside QC,
    reported separately for H-L (both-pass regions), H-L18 ((a)-only regions), H-L u H-L18, H-T as an optimistic
    upper bound (all eligible in-scope city-maintained faces under the symmetric 2018<->2022 change rule,
    labelled hypothetical since no trajectories exist), and H-D. Gap-bridging sensitivity 0 m / 15 m run on
    QC-a under the 2.1 rule. Selftest cases: recall/region-fail logic, route assignment, change rule.
B6. Report to Jon: the D1 trigger is stated as ">= 450 eligible, in-scope, city-maintained full-absent faces
    outside QC" under each route, with H-L u H-L18 separated from H-T. Raw pulls archived to makelab2 only after
    Jon gives permission for that write.

## Phase C: DC truth (klone sbatch; never waits on Houston)
C1. DC PS streets + Overpass; eligibility + in-scope (A3); DC per-face median rule (codes 1055/1058/1092 within
    15 m on that side); `city-qc` at 20%.
C2. DC PS labels: read-only on makelab1 production Postgres (makelab-hosts.md read first; read-only transaction),
    mirroring study.sql's label query for the DC schema: NOT deleted, NOT tutorial, label_point.street_side,
    correct IS NOT FALSE for "validated, non-deleted", label_uid = dc:<label_id>, manifest + sha256. Labels get
    their side from PS's own street_side (#5222), never from B5 code, so G2's side check is not circular.
C3. Planimetrics fetch: the three layers (Sidewalks 11, Roads 10, Obstructed 7) x 2019/2021/2023 = 9 layer pulls,
    resumable OID batches; schema parity (layer ids, coded domains) recorded, differences mapped by hand.
C4. Ray-caster (B5): carriageway dissolve per tile (500 m tiles + 50 m overlap, STRtree), codes 1050/1090/1091/1093.
    Station rules: c = exit of the FIRST contiguous carriageway interval along the ray from the station; a station
    outside the surface snaps to the nearest boundary within 4 m: if that boundary is on the target side, c = 0;
    if it is the far boundary, the ray traverses the carriageway and c = that interval's exit. Obstructed areas
    void a station only on positive-length overlap (> 1e-3 m) with [c, d_sw] (or with [c, c+8] when there is no
    sidewalk hit); merely touching d_sw does not. Ties at c between an open driveway and a sidewalk resolve to
    crossing. Station table, face values, unknown rule, vintage change exactly as plan 2.2.
    Selftest adds the 11 G1b(1) scenes, with both snap cases, the driveway tie, obstruction touching the back
    edge, the per-side median, and vintage change.
C5. Raycast QC-a first: 2023 primary + 2019/2021 + sensitivity (+5 m, +12 m windows, stairs in, asymmetric
    canopy) in one pass per station.
C6. `g1b` on QC-a: OSM consistency on faces with a mapped footway=sidewalk within 20 m (class agreement >= 90%,
    plus ray-caster recall of OSM-built faces and side agreement, reported); sensitivity rule = ANY class change
    (full present -> partial/absent/unknown; full absent -> partial/present/unknown), gated per class, each
    <= 10%; unknown dropout by density tercile (high - low <= 10 pp), with per-tercile counts.
C7. `g2` on QC-a: false present = among faces with M2 (>= 2 NoSidewalk or >= 2 NoSidewalk users), P(GIS full absent)
    >= 0.70; false absent = among GIS full-absent faces, share with >= 2 Obstacle/SurfaceProblem and no NoSidewalk
    <= 0.15; side check on S_D-type QC-a streets >= 85%. Denominators: changed faces excluded (plan 2.2); partial
    and unknown faces stay in the false-present denominator; unknown share reported separately.
C8. Only after G1b and G2 pass: raycast the rest of the city (all vintages + sensitivity).
C9. Archive DC raw pulls + outputs to makelab2 inside the 21-day scrub window, after Jon's permission for that
    write. Stop and report to Jon.

## Files
| File | Change |
|---|---|
| scripts/gis_face_truth.py (new, B5) | fetch, streets, osm, filter, lines, g1, p0h, labels, raycast, g1b, g2, selftest |
| scripts/whole_face.py | `city-qc` only |
| scripts/whole_face_followup.py | density extracted into a CRS-parameterized function (callers unchanged) |
| position_check.py | reuse its Overpass payload check (no change) |
| docs/commands.md, CLAUDE.md | one section, one table row |
| docs/data/whole_face/multicity_dc_houston/{g1,p0h,dc}/ | committed reports + qc_holdout.csv + manifests |
| tests/ | no change (repo policy) |

## R. Response to Neon r1 (all accepted)
| # | Finding | Change |
|---|---|---|
| 1 fatal | in-scope/ownership after QC carve and P0-H | A3 moved to Phase A; B1-B2 freeze Houston's filtered, city-maintained frame before B4 city-qc and B5 p0h |
| 2 fatal | no DC label pull; circular side check | C2 label pull mirroring study.sql; labels sided by PS street_side; B5 side sign checked vs study.sql in A5; G2 denominators in C7 |
| 3 major | QC-b leakage; weakened sensitivity rule; G1b(2) omissions; QC resize | QC-a only everywhere; any-class-change per class (C6); recall + side agreement added; prefix-stable city-qc and cap-wins rule (A4) |
| 4 major | G1 fidelity | A0 reads study.sql first; A5 parity run (built + unimproved, SQL's gap) and plan run (8 m); segment split, interval union, trim-then-bridge (A2) |
| 5 major | far_curb, density CRS, Houston sensitivity, P0-H counts | A2 far_curb; A4 density per city CRS, Seattle cuts, sparse rule; B5 0/15 m on QC-a; B5/B6 route-separated counts and trigger |
| 6 major | ArcGIS/Overpass/ray-caster/ops hazards | A1 fetch rules; C4 snap/traverse, first-exit c, positive overlap, tie rule, tiling; C5/C8 QC-a first; B0 env check; makelab2 writes gated on Jon |
| 7 major | tests | selftest moved to A6 and extended; Phase B/C add cases |
| 8 minor | manifests | one manifest schema + run manifest (Conventions) |
