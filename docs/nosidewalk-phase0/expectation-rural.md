# Layer 2 on rural and arterial networks: the FHWA rule against PS NoSidewalk labels (Knox County OH, Mendota IL; dev streets only)

Follow-up 2 of [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220) Phase 0. Code:
`scripts/nosidewalk_expectation_rural.py`. Small outputs: `docs/nosidewalk-phase0/expectation_rural/`. Written by
Claude Opus 5.5 (`claude-opus-5-5`).

RESULTS: PENDING (filled in after scoring; the rule below is fixed first).

## Why these cities

The Laurens pilot ([expectation-pilot.md](expectation-pilot.md)) found nothing for layer 2 to do, because Laurens'
PS network is the town: no motorway, trunk or rural highway. From [census.md](census.md) §2 and the cached
`sidewalkPresence` way types:

- **Knox County, OH (primary).** A county deployment: 9,768 open street sides, with `trunk` (400 sides), `primary`
  (614), `secondary` (668), `tertiary` (1,300) and rural `unclassified` (960) beside `residential` (5,826). 12,621
  NoSidewalk labels, 289 by the two experts, and the best validation record of the large cities (277 correct, 5
  incorrect). Absent share of audited sides 0.58. Its weakness: only 23% of streets are audited, so "no label"
  is read only on audited streets.
- **Mendota, IL (secondary).** Fully audited (99.6%), 920 expert labels, 80% of audited sides absent. Its network
  has US highways (`primary` 104 faces) and rural `unclassified` roads but no trunk or motorway, so it tests the
  rural and arterial rows but not the exclusion rows.
- **Not used:** Rio Linda is held out (#202) and none of its labels are read (the script refuses the city id).
  Laurens is done. Columbus is task 3's truth city.

## Rule as written first

**Written 2026-12-12T14:10Z (UTC), before the Overpass queries, before any building footprint was downloaded, and
before any street was split or scored.** Not edited afterwards; anything learned later goes in "Amendments".

### Units, split, populations

- **Unit:** a PS street edge with `status = open` in `sidewalkPresence`, keyed `<city>:<street_edge_id>`.
- **Split (by street):** the edges are grouped by their main OSM way (`<city>:<osm_way_id>`, so the pieces of one
  road stay together), and a group is **dev** when `int(sha256("<city>:<osm_way_id>:220-expectation-rural"), 16)
  % 2 == 0`, else **test**. The split reads no label. It is written to `expectation_rural/split.csv` and committed
  before scoring. Only dev streets are scored here; test is left unread for a later pre-registered test, as in
  [#216](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/216).
- **Audited:** at least one side with `audit_count > 0`. "No label" claims are made on audited streets only.
- **Labels:** `rawLabels?labelType=NoSidewalk`, keyed `label_uid = <city>:<label_id>` with a uniqueness assert.
  Labels on test streets are dropped as the file is read. Subsets: all; **expert** (Jon or Mikey by `user_id`);
  **validated** (`correct = true`).
- **Absent side:** `sidewalkPresence.presence = absent`.

### Features (no truth is read)

- From the street's main OSM way (by id, so no geometric match): `highway` (PS `way_type` if missing), `foot`,
  `access`, `motorroad`, and the `sidewalk*` tags.
- **in_place:** the street's midpoint lies inside an OSM `boundary=administrative` + `admin_level=8` polygon (city
  or village; fetched with full member geometry this time, unlike the Laurens A1 amendment).
- **D (density stand-in for dwelling units per acre):** Microsoft Global ML Building Footprints with footprint area
  >= 40 m2 (to drop most sheds) whose centroid is within 100 m of the street line, divided by the 100 m buffer's
  area in acres. If those footprints cannot be had on CPU, OSM buildings are used and the fact recorded.
- **landuse:** OSM `landuse` at the midpoint: `commercial`/`retail` = commercial, `industrial` = industrial.
- **school_400:** an `amenity=school|kindergarten` within 400 m of the line.

### P, the FHWA rule (four tiers)

Wording from PEDSAFE Table 1 and FHWA's exceptions, verbatim in
[fhwa-pedsafe-verification.md](fhwa-pedsafe-verification.md). Applied in order; the first match wins.

1. **excluded** (hard zero): `highway` motorway or motorway_link; `foot=no`; trunk or trunk_link with
   `motorroad=yes` or `access=no`; or a `sidewalk` tag of `separate` on both sides (`sidewalk=separate` or
   `sidewalk:both=separate`). FHWA exception 1, plus the issue's `separate` rule; `separate` is counted on its own
   as well, because FHWA would call those streets expected.
2. **Arterials and collectors** (`trunk`, `primary`, `secondary`, `tertiary` and links):
   - in_place, or D > 4: **required** (Major Arterial / Urban Collector and Minor Arterial rows).
   - otherwise D >= 1: **required** (Suburban Highway, 1 to 4 d.u./acre).
   - otherwise (rural, D < 1): `trunk`/`primary` **preferred** (Rural/Suburban Highway, ADT > 2,000: "Sidewalks or
     side paths preferred"); `secondary`/`tertiary` **shoulder** (Rural Highways up to 2,000 ADT: shoulders). There
     is no ADT data here; the class stands in for it.
3. **Local streets** (everything else):
   - landuse commercial: **required** (All Commercial Urban Streets). Landuse industrial: **preferred**.
   - D > 4: **required**. 1 <= D <= 4: **preferred**, raised to **required** if school_400 (the second-side trigger).
   - D < 1: in_place **preferred** (Urban Local Street < 1 d.u./acre); outside a place **shoulder** (rural, and
     FHWA exception 3, sparsity of population).

**Calls.** Main: *not expected* = excluded or shoulder; *expected* = required or preferred. Strict variant:
*expected* = required only.

### Questions, metrics and expected directions (stated now)

On dev streets only, per city, with 95% street-bootstrap CIs (2,000 reps, seed 20261212, resampling dev streets):

- **Q1.** What share of NoSidewalk labels, expert labels and validated labels lie on *not expected* streets? Also
  per side: what share of PS-absent sides lie on not-expected streets (what a post-hoc gate would delete).
  Expected: low for experts if experts follow need (they skip rural roads); I expect Knox's crowd to label rural
  roads anyway (the census shows 92% of Knox labels tagged "street has no sidewalks").
- **Q2.** What share of audited *expected* streets carry no NoSidewalk label at all (neither side absent)? Read
  beside the same share for not-expected streets. Expected: in Mendota (80% absent) most expected streets are
  labelled; in Knox about half.
- **Q3 (gate value).** Label rate (any label, per audited street) on not-expected vs expected streets. A gate is
  useful only if not-expected streets are labelled much less often even though they mostly lack sidewalks.
- Every table is also broken down by tier and by `highway` class.
