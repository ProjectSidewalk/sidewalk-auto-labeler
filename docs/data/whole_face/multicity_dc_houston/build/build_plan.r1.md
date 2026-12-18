# Build plan: P0-H and the DC truth build (issue 246), draft for review, 2026-12-18

Implements the APPROVED pre-collection plan below (Jon approved D1-D4). This build plan covers only: B5 (new module
scripts/gis_face_truth.py), the QC carve-out part of B6, gates P0/P0-H, G1, G1b and G2. Out of scope: G4 tracker
coverage, B2 historical panos, B4 audit cards, G5, the rest of B6 (strata, splits, power), any provider call.

## Facts checked in the repo before writing this
- scripts/whole_face.py (1,004 lines) has subcommands grid, check, reproduce/dev/power, heldout, diagnose,
  truth-sheet, holdout. No city sampler yet.
- scripts/nosidewalk_zeroshot.py: load_streets() reads PS /v3/api/streets geojson and keeps street_edge_id, status,
  way_type, osm_way_id, osm_ways, region_name (so per-PS-region grouping for P0-H item 2 is available). CITY is a
  module constant 'seattle'. Its osm-tags step queries Overpass by way id and refuses a partial answer, but its retry
  is 10 s linear with a non-descriptive User-Agent.
- position_check.py has an Overpass fetch that refuses a payload with a 'remark' or without 'elements'.
- The SDOT recipe that G1 must reproduce is PostGIS SQL (Planning reference/sidewalk-presence-sdot-study/study.sql);
  its committed output is results/sp_face.csv.gz (sha 3768d98a...); SDOT lines are data/sidewalks.geojson.gz;
  Seattle PS streets exist locally (streets_seattle.geojson). So G1 is a shapely port of SQL, checked on output.
- The 9(c) street-density code (km of PS street per km^2 within 400 m; Seattle tercile cuts 13.7 / 16.4) is in
  scripts/whole_face_followup.py.
- shapely 2.2 and pyproj 3.8 are in the Mac venv; they are analysis-only deps and stay out of requirements.txt
  (repo policy). The klone env still has to be checked.
- Repo test policy: tests/ covers only what Project Sidewalk consumes; analysis code is checked by doctests.

## Ordering finding (changes the handoff)
The handoff called P0-H "read-only, about 1 h" of returnCountOnly/extent queries. But P0-H item 2 (two-way
HGAC/HPW face-level conditional recall per PS region, present = built_frac >= 0.9) needs face-level built_frac from
BOTH Houston line layers, i.e. B5's line recipe, and item 3 (QC sizing) and item 6 (counts outside QC) need Houston's
QC holdout carved. Plan section 2.1 says G1 (line port vs SDOT) passes "before either city is touched". So the order
is: B5 core -> line recipe -> G1 -> QC carve -> P0-H. About a day of build before P0-H reports.
Alternative (not recommended): run P0-H on the un-validated recipe, labelled provisional.

## Files
| File | Change |
|---|---|
| scripts/gis_face_truth.py (new, B5) | subcommands fetch, streets, osm, lines, g1, p0h, raycast, selftest, g1b, g2 |
| scripts/whole_face.py | add only `city-qc` now: truth-independent seeded QC carve on way_type x density tercile, QC-a/QC-b |
| scripts/whole_face_followup.py | reuse its 9(c) density code (no change, or a small extract) |
| position_check.py | reuse its Overpass payload check (no change) |
| docs/commands.md, CLAUDE.md | one section, one table row |
| docs/data/whole_face/multicity_dc_houston/{g1,p0h,dc}/ | small committed reports (md + json, sha256 of every input) |
| tests/ | no change; doctests + a `selftest` subcommand that builds the G1b synthetic scenes |

## Order
### Phase A: shared core and G1 (Mac, local data, no network)
1. B5 core: CRS/unit asserts and projection (EPSG:26985 DC, EPSG:32615 Houston; Houston source EPSG:2278 US-ft);
   faces (face_uid city:edge:side, uniqueness assert, validate= on merges); trim t = min(10 m, L/4); 1 m stations;
   +-10 m chord tangent; paged ArcGIS REST fetch writing a manifest (url, params, date, sha256).
2. Line recipe: side by nearest edge segment, 30 deg parallelism filter, 8 m gap bridging (+0/15 m sensitivity).
3. `g1`: recipe on SDOT lines + Seattle streets vs sp_face.csv.gz: class agreement >= 97%, |d built_frac| <= 0.05 on
   >= 95%, curved edges (chord/length < 0.97) separate. Fail -> fix B5, nothing downstream runs.
### Phase B: P0-H (one small CPU sbatch on klone, /gscratch/scrubbed, after a test write)
4. Houston pulls: PS streets (utm_source=team, real UA), HPW 2022 layer 0 and HGAC 2018 layer 1 clipped to the PS
   frame bbox + buffer, City centerline layer field metadata (item 4).
5. `city-qc` for Houston (>= 90 streets per half).
6. `p0h` items 1-6; a region with < 30 present faces in either layer = fail; report with counts per truth route
   (H-T, H-L, H-L18, H-D).
7. Report to Jon (D1 email trigger: >= 450 eligible full-absent faces). Archive raw pulls to makelab2 via klone.
### Phase C: DC truth (klone sbatch; independent of P0-H)
8. B5 DC: schema parity across 2019/2021/2023 planimetrics; carriageway dissolve (1050, 1090, 1091, 1093);
   ray-caster per the station-class table; obstructed-area rule (symmetric before a sidewalk hit, ignored behind it);
   vintage change (opposite full class, or d built_frac > 0.15); in-scope filter (Overpass tags >= 95% match + spatial
   fallback; bridge/tunnel; roundabout; dual carriageway by geometry; medians within 15 m).
9. `selftest`: the 11 synthetic scenes of plan 2.2 G1b(1), run locally before klone.
10. DC P0: streets pull, Overpass, schema parity, `city-qc` at 20%.
11. `raycast`: three vintages + sensitivity runs (+5 m, +12 m windows; stairs in; asymmetric canopy).
12. `g1b`: OSM consistency (>= 90% class agreement on QC faces with mapped footway=sidewalk), the 2.1 sensitivity
    rule (<= 10% full-class flips on the QC holdout), unknown dropout by density tercile (high - low <= 10 pp).
13. `g2`: two-sided PS-label QC on QC-a.
14. Stop and report to Jon.

## Open decisions for Jon
1. Phase A before P0-H (recommended) or a provisional P0-H now.
2. G6's dev floor lowered 300 -> 250 is not yet explicitly accepted (G6 is later; nothing here depends on it).
3. Keep committing on the local, unpushed branch segmenter-bench-246.
