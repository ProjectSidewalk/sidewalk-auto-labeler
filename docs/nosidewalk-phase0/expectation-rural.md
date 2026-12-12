# Layer 2 on rural and arterial networks: the FHWA rule against PS NoSidewalk labels (Knox County OH, Mendota IL; dev streets only)

Follow-up 2 of [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220) Phase 0. Code:
`scripts/nosidewalk_expectation_rural.py`. Small outputs: `docs/nosidewalk-phase0/expectation_rural/`. Written by
Claude Opus 5.5 (`claude-opus-5-5`).

> **Key takeaways** (dev streets only; test unread; numbers from `expectation_rural/results.json`)
>
> 1. **The FHWA rule finally has something to cut in Knox County**: it calls 1,261 of 2,515 dev streets "shoulder"
>    (rural, under 1 building per acre outside a village), but only 69 of them are audited. **PS labellers label those
>    rural roads anyway.** 65% of audited not-expected streets carry a NoSidewalk label, against 59% of expected ones,
>    and **73% of Knox's dev NoSidewalk labels [0.59, 0.81] lie on not-expected streets** (crowd labellers place
>    points densely along long rural roads: 85 labels per km there vs 17 on required streets).
> 2. **As a post-hoc gate the rule would delete real PS truth**: 17.5% [0.14, 0.22] of Knox's dev absent sides and
>    2.4% [0.01, 0.04] of Mendota's lie on not-expected streets. In the strict variant (only "required" counts as
>    expected) it is 60% and 38%.
> 3. **The expert and validated numbers cannot answer the question in Knox.** 0 of 158 expert labels and 4 of 149
>    validated labels are on not-expected streets, but no expert audited a single not-expected dev street (13 dev
>    streets in all), and validation is concentrated on the same village streets. **In Mendota experts did audit two
>    rural road segments (North 4350th Road) and labelled both, 361 labels: 55% of Mendota's dev expert labels sit on
>    "not expected" streets.** So experts, too, treat a rural road with no sidewalk as a NoSidewalk.
> 4. **Expected streets without any label** (read as "has its sidewalks"): Knox 41% [0.37, 0.45] of 476 audited, Mendota
>    10% [0.06, 0.14] of 286. That is the presence base rate, not a failure of the rule.
> 5. **The hard zero rules barely fire and disagree with PS where they do.** Knox has 19 limited-access trunk streets,
>    none audited on dev. Mendota's 9 `sidewalk=separate` streets: all 4 audited dev ones have a PS absent side.
> 6. **Mendota repeats Laurens**: the city boundary covers 514 of its 520 streets, so the rule calls almost everything
>    expected (7 of 293 audited dev streets not expected).
> 7. **Verdict for #220:** PS NoSidewalk truth encodes "no sidewalk here", not "a sidewalk is needed here", even on
>    rural roads. The FHWA rule is a reasonable *description* of need, but scored against PS truth it should be a
>    feature or a validator-ranking weight (variant 3), **not a pre-filter or a gate** (variants 1 and 2), unless Jon
>    decides that NoSidewalk on rural roads is out of scope for the AI labels.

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

## Amendments (after the rule was written)

- **A1, 2026-12-12T14:40Z, expert audit coverage (descriptive, after the first scoring run).** Knox's 0 expert labels
  on not-expected streets could mean experts skip rural roads or that they never audited one. The streets API lists
  each street's auditors (`user_ids`), so `expert_audited_by_tier` counts expert-audited dev streets per tier. It
  changes no rule or metric.
- **Data note.** The split and the presence verdicts use the census's `sidewalkPresence` cache (fetched
  2026-12-11T18:22Z); rawLabels were fetched fresh on 2026-12-12 (`rawLabels.csv`; row counts equal the census's,
  12,621 Knox and 12,412 Mendota). OSM base 2026-12-12T14:12Z; one Overpass overload (502) and a 30 s back-off for
  Knox, then a valid 200.

## Data

- **Streets:** Knox 4,884 open, Mendota 520 (`street_features.csv`, every street, no truth). Every street joined to its
  main OSM way by id (4,883 of 4,884 found in Knox).
- **Buildings:** Microsoft Global ML Building Footprints, release 2026-02-03 (dataset-links upload 2026-02-23), 4
  level-9 tiles for Knox and 2 for Mendota, downloaded each into its own directory. Footprints in the bbox: Knox
  55,498 (2,666 under 40 m2 dropped), Mendota 4,473 (300 dropped). So the density term came from footprints, not OSM.
- **Places (admin_level 8):** Knox: Brinkhaven, Centerburg, Chesterville, Danville, Fredericktown, Gambier,
  Martinsburg, Mount Vernon, Sparta, Utica. Mendota: Mendota.
- **Tiers, all streets:** Knox required 1,291, preferred 1,109, shoulder 2,465, excluded 19 (limited-access trunk).
  Mendota required 350, preferred 157, shoulder 4, excluded 9 (`sidewalk=separate`).
- **Dev:** Knox 2,515 streets (545 audited: required 297, preferred 179, shoulder 69), 5,687 NoSidewalk labels on
  dev streets of 12,621. Mendota 295 streets (293 audited: required 194, preferred 92, excluded 4, shoulder 3), 7,323
  of 12,412 labels.

## Results (dev only)

### Q1. Where do the labels and absent sides fall?

Share on *not expected* streets (excluded or shoulder), 95% street-bootstrap CI; the strict column counts preferred
as not expected too.

| City | Population | n | on not expected | strict |
|---|---|---|---|---|
| Knox | all NoSidewalk labels | 5,687 | **0.727** [0.589, 0.813] | 0.881 [0.814, 0.924] |
| Knox | expert labels | 158 | 0.000 (no expert audited a not-expected street) | 0.937 [0.565, 1.0] |
| Knox | validated labels | 149 | 0.027 [0.0, 0.10] | 0.866 [0.527, 0.968] |
| Knox | PS absent sides | 656 | **0.175** [0.136, 0.216] | 0.598 [0.546, 0.647] |
| Mendota | all NoSidewalk labels | 7,323 | 0.059 [0.002, 0.141] | 0.373 [0.264, 0.491] |
| Mendota | expert labels | 652 | **0.554** [0.0, 0.841] (2 street segments) | 0.578 [0.004, 0.879] |
| Mendota | validated labels | 82 | 0.012 [0.0, 0.043] | 0.585 [0.373, 0.772] |
| Mendota | PS absent sides | 497 | 0.024 [0.008, 0.044] | 0.382 [0.323, 0.441] |

Expert audit coverage (amendment A1): Knox experts audited 13 dev streets (7 preferred, all labelled; 6 required, 1
labelled; 0 shoulder). Mendota experts audited 16 (12 required, 7 with an expert label; 2 preferred and 2 shoulder,
all labelled).

### Q2 and Q3. Label rates on audited streets

| City | Tier | audited streets | any NoSidewalk label | any absent side | labels | expert | validated | km |
|---|---|---|---|---|---|---|---|---|
| Knox | required | 297 | 0.47 | 0.47 | 615 | 10 | 9 | 35.5 |
| Knox | preferred | 179 | 0.79 | 0.79 | 862 | 148 | 125 | 33.7 |
| Knox | shoulder | 69 | 0.65 | 0.64 | 3,876 | 0 | 4 | 45.5 |
| Mendota | required | 194 | 0.86 | 0.86 | 4,595 | 275 | 34 | 27.9 |
| Mendota | preferred | 92 | 0.99 | 0.99 | 2,293 | 16 | 47 | 12.3 |
| Mendota | shoulder | 3 | 1.00 | 1.00 | 415 | 361 | 1 | 1.0 |
| Mendota | excluded (`separate`) | 4 | 1.00 | 1.00 | 20 | 0 | 0 | 0.4 |

- **Expected streets with no label:** Knox 195 of 476 (0.41 [0.37, 0.45]); strict 157 of 297 (0.53). Mendota 28 of 286
  (0.10 [0.06, 0.14]); strict 27 of 194 (0.14).
- **Not-expected streets with no label:** Knox 24 of 69 (0.35 [0.23, 0.46]); Mendota 0 of 7.
- So in Knox a not-expected audited street is labelled **more** often than an expected one (0.65 vs 0.59). A gate is
  useful only if the opposite held.

### By road class (Knox, audited dev streets)

| highway | P call | audited streets | any label | labels | expert labels |
|---|---|---|---|---|---|
| residential | expected | 349 | 0.63 | 1,071 | 158 |
| residential | not expected | 23 | 0.65 | 1,044 | 0 |
| secondary | expected | 31 | 0.23 | 14 | 0 |
| secondary | not expected | 31 | 0.71 | 1,712 | 0 |
| tertiary | expected | 42 | 0.69 | 175 | 0 |
| tertiary | not expected | 9 | 0.44 | 306 | 0 |
| unclassified | not expected | 6 | 0.67 | 814 | 0 |
| primary | expected | 31 | 0.52 | 103 | 0 |
| trunk | expected | 11 | 0.36 | 82 | 0 |

Rural secondary roads (Old Delaware Road, New Guilford Road) are the clearest case: in the villages they mostly have
sidewalks (23% labelled), outside them the crowd labels 71% of audited segments with hundreds of points.

**Not expected, but labelled** (most labels; all crowd in Knox):

| Street | Class | Why not expected | Labels (expert) |
|---|---|---|---|
| [`knox-oh:4516`](https://sidewalk-knox.cs.washington.edu/explore?streetEdgeId=4516) Blue Road | residential | rural local, 0.24 bldg/acre | 622 (0) |
| [`knox-oh:9482`](https://sidewalk-knox.cs.washington.edu/explore?streetEdgeId=9482) Dunham Road | unclassified | rural local, 0.21 | 540 (0) |
| [`knox-oh:5027`](https://sidewalk-knox.cs.washington.edu/explore?streetEdgeId=5027) Old Delaware Road | secondary | rural secondary, 0.33 | 283 (0) |
| [`knox-oh:4522`](https://sidewalk-knox.cs.washington.edu/explore?streetEdgeId=4522) Liberty Chapel Road | residential | rural local, 0.27 | 246 (0) |
| [`mendota-il:480`](https://sidewalk-mendota.cs.washington.edu/explore?streetEdgeId=480) North 4350th Road | tertiary | rural tertiary, 0.38 | 230 (212) |
| [`mendota-il:481`](https://sidewalk-mendota.cs.washington.edu/explore?streetEdgeId=481) North 4350th Road | tertiary | rural tertiary, 0.0 | 161 (149) |

**Expected, no label** (longest; Knox): Coshocton Road (`knox-oh:8651`, primary in Mount Vernon), Old Mansfield Road
(`knox-oh:5755`), Mount Vernon Avenue (`knox-oh:6353`); Mendota: 5th, 6th and 12th Avenues. These are village streets
with sidewalks on both sides by PS's verdict. Links open PS Explore (`/explore?streetEdgeId=<id>`), which starts an
audit session for whoever is signed in.

## What this means for layer 2

- **The policy arm works as a description**: it separates villages from open country in Knox, from OSM and footprints
  alone, on CPU, in seconds.
- **But PS truth does not follow it.** Crowd and expert labellers both put NoSidewalk on rural roads with no
  sidewalk. Against PS truth, variant 1 (pre-filter) and variant 2 (post-hoc gate) would cost recall (17.5% of
  Knox's dev absent sides) for no precision gain we can measure here.
- **Use P as a feature or a ranking weight** (variant 3 or 4), and keep only the exclusion rows as a hard rule, since
  those are the only ones FHWA states as "no facility": limited access and `foot=no`. The `sidewalk=separate` zero rule
  should be dropped or made per side: in Mendota it hits streets PS calls absent on one side.
- **The scope question is Jon's:** should Project Sidewalk's AI emit NoSidewalk on a rural road where FHWA would
  recommend a shoulder? The labels say PS users think yes.

## Caveats

- **Audit selection in Knox.** Only 22% of dev streets are audited, and only 69 of 1,261 shoulder streets. Audited
  rural roads are the ones users chose to visit; "labelled when audited" may not hold for the rest.
- **Labels are points, not sides.** Label shares are dominated by long rural roads with dense crowd points; the
  absent-side and street-level rates are the fairer units and are reported beside them.
- **Expert evidence is thin**: 13 expert-audited dev streets in Knox, 16 in Mendota; the Mendota 0.554 is two street
  segments of one road, hence its 0-0.84 CI.
- **The density proxy is buildings, not dwelling units**: barns and outbuildings over 40 m2 count. ADT is proxied by
  class (trunk/primary over 2,000). The "place" test uses OSM admin_level 8; unincorporated suburbs count as rural.
- **"No label" on an audited street is read as "has a sidewalk"**, PS's own convention; a user who skipped a side is
  indistinguishable.
- **Test unread.** Nothing on the 2,369 + 225 test streets was scored; their labels were dropped as the file was read.

## Replication

```bash
V=<venv with numpy pandas shapely requests>
$V scripts/nosidewalk_expectation_rural.py fetch --ms-dir docs/nosidewalk-phase0/expectation_rural/cache/msbuildings
$V scripts/nosidewalk_expectation_rural.py split       # committed before scoring; must reproduce split.csv
$V scripts/nosidewalk_expectation_rural.py features --ms-dir docs/nosidewalk-phase0/expectation_rural/cache/msbuildings
$V scripts/nosidewalk_expectation_rural.py score
```

## Where each number lives

All under `docs/nosidewalk-phase0/expectation_rural/` unless noted.

| Number | File and key |
|---|---|
| Dev/test assignment per street | `split.csv` |
| Per-street features, tier, reason (all streets, no truth) | `street_features.csv` |
| Footprint, place, landuse, school counts; tiers on all streets; OSM base | `features_summary.json` |
| Per-street labels, absent sides, tier (dev only) | `dev_streets.csv` |
| Q1 shares and CIs | `results.json` `<city>.q1` |
| Q2 shares and CIs | `results.json` `<city>.q2` |
| Tier, class and reason tables | `results.json` `<city>.by_tier`, `by_highway`, `by_highway_x_call`, `by_reason` |
| Expert audit coverage (A1) | `results.json` `<city>.expert_audited_by_tier` |
| Examples | `results.json` `<city>.examples_not_expected_labelled`, `examples_expected_unlabelled` |
| Labels read vs kept | `results.json` `labels_read` |
| Raw PS and Overpass responses (git-ignored) | `census_cache/ps/<city>/`, `census_cache/osm_rural/<city>.json*` |
| Footprint tiles with URL and sha256 (git-ignored) | `cache/msbuildings/<city>/qk_<quadkey>/meta.json` |
