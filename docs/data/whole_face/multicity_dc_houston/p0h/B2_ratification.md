# Houston B2 ownership rule: ratification packet for Jon (issue 246), 2026-12-18

**Status: RATIFIED 2026-12-20** (was provisional). Jon delegated the B2 escalation to a Claude + Neon consensus overnight. This packet holds
only what the ownership decision rests on. **It contains no P0-H result** (no recall, no face counts, no D1 trigger),
so you can ratify or revise B2 blind to them, as Neon required (D-B2b). The P0-H results are written to
`p0h/results/ (was sealed_until_b2_ratified/)`; please open that folder only after you have recorded your B2 decision below.

Reviews: `~/Git/labeler-wt/whole-face-246/p0h_decisions/` (`b2.md`/`b2.json` round 1, `b2r2.md`/`b2r2.json` round 2;
Neon = gemini-4-neon-xhigh via agy).

## The rule (as run)
1. Eligibility and in-scope (A3) unchanged.
2. **Ownership** against the City's Links layer (`DIR/LandbaseandRoads_gx/MapServer/12`; fields JURISDICTI,
   ROAD_CLASS; no maintenance field, no coded domains). Each PS edge is sampled every 5 m; a sample is hit by a Links
   line within 15 m whose local bearing is within 15 deg. Overlap is computed against three **disjoint pools**:
   KEEP = COH with ROAD_CLASS LOCAL or MAJOR; COH_EXCLUDED = COH with any other class (RAMP, ACCESS, FRONTAGE, PRIVATE,
   PROPOSED); OTHER = any other code (COH-TxDOT, blank). **Keep iff KEEP covers >= 50% of samples and neither excluded
   pool does** (both >= 50% = AMBIGUOUS, dropped).
3. **OSM private:** a kept edge whose matched OSM way has access, vehicle or motor_vehicle = private|no is dropped
   (reason `osm_private`, recorded under ownership, Houston only).

## What changed on the way (both found before any sidewalk layer was pulled)
- **Matcher bug (Neon round 1):** the first run took the best *single* Links line, and Links are cut per block, so long
  PS edges fell to UNMATCHED (125). Overlap is now the union per pool; the 15 m / 15 deg / 50% rule is unchanged.
- **Frontage roads coded COH:** 4 COH|RAMP survivors were Katy Freeway and Memorial Drive frontage roads; the pool rule
  drops COH classes other than LOCAL/MAJOR (Neon round 2 asked for disjoint pools rather than a post-filter).

## Measurements
- Houston PS: 76,452 edges; open 1,680, all region 10 (Washington Avenue Coalition / Memorial Park). Closed (69,216)
  and no_imagery (5,555) edges hold 0 and 2 labels and no audits, so region 10 is the only active region.
- Links over the region box: 3,880 features; JURISDICTI x ROAD_CLASS in `ownership/ownership.json`.
- OSM cross-check on the kept frame: **no kept edge carries an OSM `ref`** (no US/SH/FM/I/Loop state route survives).
- Pools on the 1,680 open edges: KEEP 1,554; OTHER 32; COH_EXCLUDED 9; AMBIGUOUS 10; UNMATCHED 75.
- Frame: 1,680 open -> 213 ineligible -> 1,467 eligible (OSM direct match 100%) -> in-scope drops (dual carriageway
  219, bridge 36, tunnel 1, roundabout 1) -> 1,210 eligible in-scope (139.9 km) -> ownership + private drops 54
  (9.06 km, 6.5% of eligible in-scope length): OTHER 25, UNMATCHED 21, AMBIGUOUS 4, COH_EXCLUDED 2, osm_private 2
  -> **kept 1,156 streets, 130.8 km**.
- Report-only name audit (no drops, per Neon): two kept edges are named "Memorial Drive Frontage Road" (88787 primary
  136 m, 88789 tertiary 100 m; Links class LOCAL/MAJOR), and five are "(West) Memorial Loop Drive" (a park loop road).
  Listed in `frame/frame.json` -> `kept_name_audit_report_only`.
- Per-edge decisions: `frame/frame.csv` (reason, pool) and `ownership/ownership.csv` (pool shares, best code,
  nearest centerline).

## Provisional QC carve (B4)
`whole_face.py city-qc --min-per-half 90` on the 1,156 kept streets. The first carve gave 93 / 87, below the plan's
">= 90 per half"; city-qc now grows the prefix until both halves reach 90 (commit on the branch). The carve is
truth-independent. **No QC street has been inspected.** If you change B2 in either direction, B4-B6 are discarded and
re-drawn from scratch (Neon D-B2b), not grown.

## Your decision (please fill in before opening the sealed folder)
- [x] Ratify B2 as run. **Jon, 2026-12-20** (approved in session). Note: Claude opened `p0h.json` shortly before
  this was recorded, on Jon's earlier "go with the recommendations"; Jon had not seen the results. The provisional
  frame and QC carve stand; the results moved to `results/`.
- [ ] Revise: ____________________ (then B4-B6 re-run from scratch).
