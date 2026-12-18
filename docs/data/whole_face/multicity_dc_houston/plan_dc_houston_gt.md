# Pre-collection plan: whole-face NoSidewalk truth from municipal GIS in Washington, DC and Houston, TX (issue 246)

**Status: Final draft for Jon's decisions, 2026-12-18; reviewed by Gemini 4 Neon xhigh, rounds 1–2 (reject →
approve with changes, all applied). Nothing built or run.** Written by Claude Opus 5.5 (`claude-opus-5-5`) for Jon.

- Earlier versions are kept as `plan_dc_houston_gt.r1.md` and `plan_dc_houston_gt.r2.md`.
- Round 1 reviewed r1: reject, with 4 fatal, 4 major and 1 minor finding, and "keep the core architecture"
  (`../combo_review/neon_plan_r1.json`).
- Round 2 reviewed r2: approve with changes, 5 major and 1 bundled minor
  (`../combo_review/neon_plan_r2.json`).
- Section 9 answers both rounds.
- This plan covers collecting *truth and imagery* only. Any model test on these cities gets its own pre-registration
  later (section 6).
- Inputs read:
  - `docs/whole-face.md` (all of it) and `scripts/whole_face.py`;
  - `scripts/nosidewalk_zeroshot.py` (#201's sampler) and `sources/gsv.py`;
  - Planning `reference/sidewalk-presence-sdot-study/` (PROTOCOL.md and study.sql);
  - `city_survey/survey.md` and `survey.json`;
  - the rejected multi-city plan and its Neon review;
  - `docs/segmenter-bench.md` §4.
- Layer facts come from each layer's ArcGIS REST metadata, fetched 2026-12-18.

## 0. What this plan is for, in one paragraph

Seattle's truth came from SDOT, and no one had to rate anything. This plan builds the same kind of truth in two more
cities, from public municipal sidewalk layers, and mirrors SDOT's `built_frac`. The truth is frozen by hash before any
model sees the city.

- **DC** is dense urban and mostly sidewalk, with a citywide planimetric layer. It tests the specificity tail and the
  exact-zero ties (whole-face 9(a)–(c), (e)).
- **Houston** is presumed suburban, with open-ditch streets. It tests recall on absent faces, but only if its layer
  can be made to mean "absent". That is open, and section 2.3 gates it.

**The two cities run as independent pipelines:** separate jobs, gates, sheets and archives. DC never waits on Houston.

In each city:
1. Pull the eligible streets.
2. Carve out a permanent **GIS-QC holdout** of streets, before any truth parameter is tuned.
3. Derive the truth and validate it.
4. Jon checks a few dozen QC-holdout faces, blind.
5. Draw the study sample by street-level strata.
6. Split it by street into **dev / test / sealed (30/40/30)**.
7. Freeze the sample before any provider call.

The Laurens sealed set and Seattle are not touched.

## 1. Answers to the first plan's review (`neon_review_2026-12-18_multicity_plan.json`)

This section is kept from r1, with updates. The round-1 review of *this* plan is answered in section 9.

| # | Neon finding (severity) | How this plan handles it |
|---|---|---|
| 1 | tau_at_spec(0.9958) is an unstable extreme order statistic (fatal) | No threshold is fitted here. The plan supplies several hundred effective present faces per split (Kish-adjusted, §3.4), which is what a tail rule needs. |
| 2 | strip_q75 locked in without a tail win (fatal) | No feature or pooling is fixed. Section 6 reads the specificity tail and the exact-zero mass first, for any candidate. |
| 3 | 3 cities × 40 streets is underpowered (fatal) | GIS truth costs no rating. DC gets ~1,100 streets; Houston gets what its frame allows. Results are claimed per city, plus one "fit on A, read on B" check. Nothing is claimed about cities in general. |
| 4 | The dual-source coverage filter biases the frame (fatal) | Faces are sampled from the full eligible GIS frame, with no imagery filter, as in #201. Unobserved faces count against coverage. GSV only for now (D2). |
| 5 | Crop-rated truth is circular (fatal) | Truth comes from GIS. Jon's check uses full 360° panos, an aerial tile and dates, and shows no model output (§2.4). |
| 6 | City choice rested on assertion; DC was skipped (major) | DC is in. Urban form is measured (§3.5), and coverage is measured along the PS network (§4.1). Houston has a pre-flight and a go/no-go (§2.3). |
| 7 | Eligibility, raw labels, side resolution (major) | The geometric dual-carriageway and roundabout filter is in §2.1. PS labels are used for QC only. The discordant stratum S_D is sampled on purpose. |
| 8 | Single unblinded rater, no codebook (major) | The audit is small, blind and stratified, with a codebook, duplicates and caps (§2.4). There is no second rater; a no-rater fallback is stated. |
| 9 | Pre-registration deferred (major) | Roles, splits, sizes, truth rules and gates are fixed here. |
| 10 | Order of work backwards (major) | The free diagnostics are done (9(a)–(f)). Tracker coverage comes before any provider call, scan-only runs on the frozen sample, and everything runs on klone. |
| 11 | Code hazards (minor) | Build items B1, B2 and B4 (§5.2). B3, for Mapillary, is deferred (D2). |

## 2. Truth derivation per city

### 2.1 Common frame (both cities)

**Units and CRS.** All geometry is handled in a local metric CRS: **EPSG:26985** (NAD83 Maryland, metres) for DC and
**EPSG:32615** (UTM 15N) for Houston. B5 asserts the source CRS and unit on load; Houston's REST layers are in
EPSG:2278, which uses US survey feet. No threshold is ever applied in EPSG:3857.

**Faces.** A face is `(city, street_edge_id, side)`, with side taken against the edge's digitized direction (#5222).
Its id is `face_uid = "<city>:<edge>:<side>"` (`dc:…`, `houston:…`), asserted unique after every concat. Every merge
passes `validate=`.

**Streets.** One `/v3/api/streets?filetype=geojson&utm_source=team` pull per city, run on klone, with its sha256
recorded.

**Eligible** (as in #201): `status = open`; `way_type` residential, tertiary, secondary or primary; length ≥ 40 m.

**In scope.** These rules replace r1's tag rule.
- **OSM tags.** Run one Overpass bbox query per city (through `overpass_retry`) for the ways PS imported.
  - The `osm_way_id` match rate must be ≥ 95%.
  - An unmatched edge falls back to a spatial match: an OSM way within 5 m that runs within 15° of the edge. If that
    fails too, the edge is dropped and logged.
  - Drop an edge whose `bridge` or `tunnel` tag is present and not `no`.
  - Drop an edge tagged `junction=roundabout|circular`.
- **Dual carriageways, found by geometry rather than tags.** Two `oneway=yes` ways of any way type are a pair if they
  share a name, run in opposite directions (bearing difference > 150°) and lie within 40 m of each other. Both are
  dropped.
  - In DC, also drop any face with a median polygon (Roads codes 1055, 1058 or 1092) within 15 m on that side.
  - Undivided one-way streets stay, so DC's downtown grid is kept.
- **Far curb.** A face whose curb (DC) or sidewalk (Houston) lies more than 13 m from the centerline is flagged and
  kept. Section 6 reports it as a subset.

**Trim.** Coverage is measured on the trimmed interior `[t, L − t]`, with `t = min(10 m, L/4)` (SDOT §3.5).

**Classes:**

| class | rule |
|---|---|
| full present | `built_frac ≥ 0.9` |
| full absent | `built_frac < 0.1` and `absent_evidence_frac ≥ 0.5` |
| partial | `0.1 ≤ built_frac < 0.9` |
| unknown | anything else |

`absent_evidence_frac` stands in for SDOT's `unimproved_frac`. Neither new layer records absence, so a face is absent
only where something positively observed it. §2.2 and §2.3 define it for each city.

**Sensitivity rule.** Every listed sensitivity run is compared with the primary run on the QC holdout. If more than 10%
of the QC holdout's full-absent or full-present faces change class, B5 stops, and the changed faces are inspected
before G5. Any change made to the parameters as a result counts as that city's one revision.

**G1, port check, before either city is touched.** B5 is new Python: shapely, run on klone. Its line recipe runs on
SDOT's lines and is compared with the committed `sp_face.csv.gz` (sha `3768d98a…`). On in-scope eligible faces it must
reach:
- whole-face class agreement ≥ 97%;
- `|Δ built_frac| ≤ 0.05` on ≥ 95% of faces, reported separately for curved edges (chord/length < 0.97).

### 2.2 Washington, DC: polygons, by ray-casting

**Layers.** DCGIS `Planimetrics_<year>`:

| layer | name | codes or contents |
|---|---|---|
| 11 | Sidewalks | 1480 sidewalk, 1481 hidden sidewalk, 1482 stairs, 1483 crosswalk |
| 10 | Roads | road, medians and islands, 1060 alley, 1065 paved drive, 1070 parking lot, 1090 intersection, hidden codes |
| 7 | Obstructed Areas | shadow, canopy, building lean |

The data are CC BY 4.0. B5 first checks schema parity: the layer ids and coded domains of the 2019, 2021 and 2023
services must match. Any difference is mapped by hand and recorded.

**Curb line.** Dissolve the Roads features coded road (1050), intersection (1090) and hidden road or intersection
(1091, 1093) into one carriageway surface per vintage. Medians, alleys, drives and parking lots are left out. The
dissolve removes the internal seams between road and intersection polygons.

**Stations and rays.**
- Place stations every 1 m along the trimmed interior.
- A station that falls outside the carriageway surface, because the OSM and DCGIS centerlines are offset, is snapped
  to the nearest carriageway boundary if that is within 4 m. Otherwise the station is unobserved.
- Cast a ray from each station, perpendicular to the local tangent (the ±10 m chord, as in #201), on that side, out to
  30 m.
- The curb line `c` is where the ray leaves the dissolved surface. If it does not leave within 30 m, the station is
  unobserved.

**Station class**, decided by the first feature met past `c`, within `[c, c + 8 m]`:

| first feature past `c` | station class |
|---|---|
| sidewalk (1480/1481) | **built** |
| paved drive, alley or parking lot starting within 1 m of `c` (open at the curb) | **crossing** |
| paved drive, alley or parking lot starting further back, behind open ground | no crossing: the ray continues to its next hit, and with no further hit the station is **absent** |
| another road | **crossing** |
| an Obstructed-Area polygon overlapping `[c, d_sw]`, the stretch from the curb up to and including the sidewalk hit at `d_sw` (an occluded, interpolated sidewalk) | **unobserved** |
| no sidewalk hit, and an Obstructed-Area polygon anywhere in `[c, c + 8 m]` (a sidewalk could be hidden) | **unobserved** |
| nothing | **absent** |

**Obstructed areas (r2 fix).** Shadow, building lean or yard canopy that lies *behind* a visible sidewalk (past
`d_sw`) does not touch the station. Before a sidewalk hit, and on stations with no hit, the rule stays symmetric.
r1's asymmetric rule is kept as a sensitivity run. The obstructed share is reported by class and by density tercile.

Stairs (1482) are excluded in the primary run, because they are often building stoops; a sensitivity run includes
them. The `c + 8 m` window has sensitivity runs at +5 m and at +12 m, the latter for wide public reservations.

**Face values.**
- `built_frac = built / (built + absent)`.
- `absent_evidence_frac = absent / all stations`.
- A face is **unknown** if `(built + absent) / all stations < 0.5` (this also covers 0/0) or if
  `unobserved / all stations > 0.2`.

So a face that is mostly crossings can never become full absent.

**Vintage.** The primary class comes from 2023, and 2019 and 2021 are used only to detect change. A face is
**changed**, dropped from every metric and counted, if either:
- some vintage gives the opposite full class (full absent against full present); or
- its `built_frac` differs by more than 0.15 between any two vintages. This was 0.3 in r2. At 0.15, a 2019 partial
  face (0.65) that is full present by 2023 (0.92) gets flagged.

An unknown in one vintage does not count as change, and neither does jitter near 0.1 or 0.9. This replaces r1's
demand for exact agreement.

**G1b, ray-caster validation.** There is no external polygon truth for DC, so the ray-caster is checked four ways.
1. **Synthetic doctests** in B5, each a constructed scene:
   - a seam between two road polygons;
   - a 1–3 m centerline offset, both toward and away from the target face (a station that starts outside the
     boundary snaps cleanly, giving `c = 0`);
   - a high-rise lean polygon behind a clear sidewalk (must stay built);
   - a driveway open at the curb that crosses a continuous sidewalk;
   - a parking lot behind a lawn;
   - canopy over a sidewalk, and canopy over grass;
   - a stoop;
   - a curved edge;
   - a face that is 95% crossings.
2. **OSM consistency.** Restricted to QC-holdout faces where OSM maps at least one `footway=sidewalk` line within
   20 m. A missing OSM sidewalk does not mean the ground has none, so unmapped faces are not used.
   - Run the line recipe (§2.3) on those OSM lines.
   - Report the ray-caster's recall of the OSM-built faces, and its side agreement with them.
   - Class agreement must be ≥ 90%.

   DC's OSM sidewalks may come partly from the same planimetrics, so this checks the implementation, not the truth.
3. **The §2.1 sensitivity rule**, applied to the +5 m and +12 m windows, the stairs run and the asymmetric-canopy run.
4. **Unknown dropout by density tercile** (§3.5), reported on the QC holdout. If the high tercile's unknown rate is
   more than 10 pp above the low tercile's, the obstructed-area rule is inspected before G5. This check stops the
   rule from emptying downtown DC.

If G1b fails, B5 is fixed, and nothing downstream runs until it passes.

### 2.3 Houston: lines, by the SDOT recipe, and the "not driven" problem

**Layers.** `geogimsms.houstontx.gov/.../Sidewalks/MapServer`:
- **Layer 0, HPW Sidewalks 06/03/2022 – 09/01/2022.** 61,425 polylines, 1,601 mi, collected by DTS vans that drove
  2,342 mi. It has no date or route fields and no driven-extent layer.
- **Layer 1, HGAC 2018 Lidar Sidewalks.** A second source, collected independently.

**Line recipe.** The SDOT §1–3 recipe, with three additions, all validated in G1 on SDOT.
- **Side by local segment.** Side is the cross-product sign against the edge segment nearest each clipped piece's
  midpoint, not against the whole chord. Curves and cul-de-sacs then cannot flip the sign.
- **Parallelism filter.** A clipped piece's bearing must be within 30° of the local edge bearing, so a cross-street
  sidewalk does not project onto the interior.
- **Gap bridging.** Collinear pieces on the same side are joined across gaps ≤ 8 m, to cover driveways. Sensitivity
  runs at 0 m and 15 m fall under the §2.1 sensitivity rule; Houston's wide commercial drives make the 15 m run the
  one to watch.

**The ambiguity, stated plainly.** The vans drove about 2,342 mi, only on "roadways owned and maintained by the City".
So *no line* can mean *no sidewalk* or *not driven*. **Proxy rule 2 is withdrawn as a truth source** (Neon R1-2): it
turns undriven continuations into full absent, and it leaves out whole ditch-street neighbourhoods.

**P0-H, the Houston pre-flight.** Read-only, about 1 h, done before any email. It uses ArcGIS REST `returnCountOnly`
and extent queries plus the PS streets pull, and measures:
1. The share of eligible PS edges with an HPW 2022 line within 20 m on at least one face, overall and per PS region.
   The PS frame is only 208 km.
2. **A two-way, face-level conditional recall check per PS region** (r2 fix; this replaces r2's "share within ±20%"
   test, which was backwards). On eligible faces, with present meaning `built_frac ≥ 0.9` in that layer:
   - (a) `P(HGAC 2018 present | HPW 2022 present) ≥ 0.85`. This shows HGAC finds known sidewalks: it is complete
     there, and canopy misses are rare.
   - (b) `P(HPW 2022 present | HGAC 2018 present) ≥ 0.85`. This shows HPW actually drove the region, which bounds
     how many undriven present faces the change rule could delete.

   Each PS region is labelled **both pass**, **(a) only**, or **fail**.
3. **QC-holdout sizing** (§2.4): the number of eligible streets per QC half, and of S_D-type, full-absent and
   full-present faces in QC-a under each route.
4. Whether the City of Houston street-centerline layer has a maintenance or jurisdiction field.
5. The street-density terciles of 9(c) on the PS frame, so that "suburban" is measured, not assumed.
6. A provisional count of full-absent and full-present faces outside the QC holdout, under each truth route below.

**Truth routes, in order of preference.**
- **H-T, trajectories.** Used if D1 yields the van trajectories.
  - A face is *surveyed* where a trajectory lies within 15 m of the edge along ≥ 80% of the trimmed interior. Between
    50% and 80% the face is unknown.
  - `absent_evidence_frac = surveyed_unbuilt_len / trimmed_len`.
- **H-L, two complete layers.** Used only in PS regions where P0-H item 2 labels **both pass**, and only if
  Houston's G5 passes the stricter bar in §2.4.
  - A face is full absent only if neither HPW 2022 nor HGAC 2018 has a line on it.
  - `absent_evidence_frac = 1 − max(built_frac_2018, built_frac_2022)`.
- **H-L18, HGAC alone.** Used in PS regions where P0-H labels **(a) only**: HGAC is complete there, but HPW did not
  drive it all.
  - Truth comes from HGAC 2018 alone, with `absent_evidence_frac = 1 − built_frac_2018`.
  - HPW is not intersected.
  - Those faces use a 2018-01 to 2020-12 pano window (§4.2).
  - Choosing this window is my call: Neon gave "2018–2020 historical panos" without exact bounds.
- Regions that **fail** item 2 can contribute only through H-T or H-D.
- **H-D, discordant only.** A street with a sidewalk line on one face was driven, so its other face carries absent
  evidence.
  - `absent_evidence_frac = 1 − built_frac`, on S_D streets only.
  - The estimand becomes "faces on streets with sidewalk on exactly one side". That supports side resolution and
    one-sided recall, but not ditch-street recall, and every result must say so.

**Rules for every route.**
- **Ownership.** Faces on roads the City does not maintain are out of scope, judged by P0-H item 4. If there is no
  such field, primary and secondary roads are dropped.
- **Change.** Applies wherever both layers are used (H-T and H-L). A face is *changed* and dropped if its whole-face
  class (full present, full absent or partial) differs between HGAC 2018 and HPW 2022, or if
  `|Δ built_frac| > 0.15`, in either direction.
  - So a face that was partial in 2018 cannot become full absent.
  - P0-H item 2(b) limits this rule to regions HPW actually drove, so it cannot strip out the undriven present faces.

**G3, Houston go/no-go.** Houston enters as a full dev/test/sealed city only if all three hold:
1. H-T, H-L or H-L18 is in force, in regions that together hold the counts below.
2. At least **300 GSV-covered full-absent faces** lie outside the QC holdout, by the §4.1 proxy. That is about 450
   eligible faces at 65% coverage.
3. Houston's G5 passes.

Otherwise Houston falls to H-D if at least 100 covered S_D streets survive, and Houston→DC threshold transfer (§6) is
disabled. If not, Houston is dropped. In either of those cases the absent-heavy slot can move to a backup city,
Madison or West Chester (survey ranks 5 and 4), under its own plan (D1).

### 2.4 GIS-QC holdout, G2 and Jon's audit (G5)

**QC holdout.** Carved first, before any truth is derived:
- Drawn by seeded stratification on way type × density tercile. Truth classes are not used.
- Split into **QC-a**, for the first audit, and **QC-b**, for one re-audit after a revision.
- **Size (r2 fix).**
  - **DC: 20%** of eligible streets, so about 1,000 streets in each of QC-a and QC-b. This costs nothing, because
    about 8,500 DC streets go unsampled anyway.
  - **Houston:** at least **90 streets per QC half**, up to 20% of the frame in total. The 90 is my pick from Neon's
    80–100 range. P0-H item 3 checks that QC-a holds enough faces for G5, and that the remaining frame still clears
    G3's 300 covered absent faces. If QC-a has fewer than 8 S_D-type faces, G5's S_D slot shrinks to what exists, and
    the freed cards go to random full-absent faces.
- QC streets are never in the study sample, and the study population `N_h` excludes them.

Because the holdout is independent of every truth parameter, revising a parameter cannot pull an inspected face into
dev, test or sealed (Neon R1-4).

**G2, automated and two-sided.** Runs on DC's QC holdout, using validated, non-deleted, sided PS labels (96.5% of DC
is audited).

| check | rule |
|---|---|
| false present | among faces with ≥ 2 NoSidewalk labels (M2), `P(GIS full absent) ≥ 0.70` (Seattle's SDOT value: 0.82) |
| false absent | among GIS full-absent faces, the share with ≥ 2 positive labels (Obstacle or SurfaceProblem) and no NoSidewalk ≤ 0.15 |
| side convention | on S_D-type QC streets whose NoSidewalk labels sit on exactly one face, ≥ 85% sit on the GIS-absent face |
| reported, not gated | `P(PS ≥ 1 NoSidewalk \| GIS full absent)` |

In Houston, where only 22.6 km is audited, G2 is reported but does not gate.

**G5, Jon's blind audit.** One sheet per city, run independently: about 40 cards, about 45 min each. The sheet is built
by `truth-sheet` (B4):
- opaque card ids and shuffled order;
- no GIS class, stratum or duplicate flag shown;
- full 360° viewers of the face's mid-block panos, with capture dates. These are the same **in-window historical
  panos** the model will see, selected by B2. B2 runs first on these QC-a streets, which is also its smoke test
  (§4.2).
- an aerial tile with the trimmed interior drawn on it.

The written codebook:
- These count as sidewalk: a sidewalk that runs on behind parked cars, a narrow walkable walkway, and brick.
- Driveways and alleys are crossings. Ditches and shoulders are absent.
- A walk set back more than about 8 m from the curb is recorded as "setback" and not counted as sidewalk, which
  matches the GIS window.
- A card with no usable pano is marked "no imagery". It is scored from the aerial only if that is clear; otherwise it
  is can't tell.
- A separate **temporal_change** checkbox ("imagery shows construction or removal") separates real change from GIS
  error.

**DC allocation.** A two-phase stratified audit: it spends cards where GIS errors are likely, and HT weighting still
gives a population estimate.

| stratum | cards |
|---|---|
| full present, PS-conflicted (≥ 1 NoSidewalk label) | 12 |
| full present, PS-clear | 12 |
| full absent, random | 12 |
| hidden duplicates | 4 |

The false-present rate is estimated by HT, using the sizes of the conflicted and clear strata in QC-a.

**Houston allocation.**

| stratum | cards |
|---|---|
| full absent, random | 16 (the stricter bar applies under H-L) |
| full present, random | 12 |
| S_D-type faces | 8 |
| hidden duplicates | 4 |

**Bars (r2 fix).** A flip is present → none, or absent → whole.

| applies to | measure | bar |
|---|---|---|
| DC full present, PS-clear; DC full absent, random; Houston full present, random | flip + part | ≤ 2 of 12 |
| Houston full absent, random | flip + part | ≤ 2 of 16; ≤ 1 of 16 under H-L or H-L18 |
| DC full present, combined | HT-weighted estimate over PS-conflicted + PS-clear, using QC-a stratum sizes | flip + part ≤ 5% **and** flips alone ≤ 3% |
| DC full present, PS-conflicted | confirmation rate | reported only, **not gated**: the stratum is enriched for suspected errors, so 4 of 12 there can coexist with a citywide rate below 1% |
| Houston S_D-type | — | reported only |
| every audited stratum | can't tell | ≤ 20% |
| every audited stratum | temporal_change | ≤ 20%; vintage drift stops for diagnosis instead of thinning the bar |
| duplicates | test-retest | placed ≥ 15 cards apart; ≥ 3 of 4 exact matches |

Notes:
- Cards marked temporal_change are left out of the flip count, within their cap.
- The "≤ 2 of 16" bar for Houston absent faces outside H-L is my call. Neon did not set one, and it keeps the
  stratum's rate close to the 12-card bar's.
- Requiring both the 5% and the 3% clauses is also my call. Neon offered them as alternatives.

What the audit can and cannot do:
- 40 cards cannot certify a low error rate. With 12 cards, a true 25% error rate is caught only about 61% of the time
  (`P(≤2 | 0.25, 12) ≈ 0.39` is the chance it passes).
- G5 catches gross failure. The tail is protected by the scale of G2.
- Every specificity result in §6 carries the estimated GIS false-present rate and its upper bound, as a floor beneath
  it.

**On failure:** revise the derivation once, using QC-a faces only. Re-run G2, then run G5 on **QC-b**, with fresh
faces. A second failure drops the city.

**No-rater fallback:** G2 alone decides DC, and Houston can be at most H-D.

## 3. Sampling

### 3.1 Street-level strata (mutually exclusive)

Drawn by `whole_face.py city-sample` (B6), seed 20261218, from eligible in-scope streets outside the QC holdout. Every
classed face on a sampled street is included, so a street never spans two splits.

| stratum | street definition | DC target | Houston target |
|---|---|---|---|
| S_D | one face full absent, the other full present | 150 | all |
| S_A | ≥ 1 face full absent, none full present | 300 | all, up to 500 |
| S_P | ≥ 1 face full present, none full absent | 600 | 300 |
| S_R | ≥ 1 partial face, and neither face full absent nor full present (secondary readout) | 60 | 60 |

Expected DC yield:
- about 1,300 full-present faces: about 1,150 from S_P (mostly both sides) plus 150 from S_D;
- about 630 full-absent faces: about 480 from S_A plus 150 from S_D.

**HT weight.** `w_h = N_h / n_h`, where `n_h` counts *sampled* streets, not observed ones. Each face takes its
street's weight. Every split takes the same fraction of each stratum, so `w_h` works within each split unchanged; B6
asserts this.

Changed, unknown and out-of-scope faces are counted in `population.json`. Streets whose classed faces are only
unknown or changed are never sampled. Partial faces are sampled wherever they sit on a sampled street: in S_A, S_P or
S_R.

### 3.2 Splits and roles, fixed now

Splits are by street, within each stratum, seeded: **dev 30% / test 40% / sealed 30%** (D3).

| split | role |
|---|---|
| dev | calibration and selection (tau, candidate choice) in the next pre-registration; never used to train a segmenter (§6 firewall) |
| test | scored once, by that pre-registration |
| sealed | views fetched now (imagery churns) and kept unsegmented in a separate read-only `views_sealed/` tree with its own manifest; spent once, alongside the sealed Laurens set, after a full system is frozen |

The roles are frozen in `population.json` at G6.

### 3.3 Coverage and the estimand

The sample is drawn before any imagery filter. `MIN_OBSERVED_PANOS = 2`: a face with fewer observed views stays in
the sample as unobserved. The estimand:

> the HT-weighted population of eligible, in-scope, vintage-stable full-absent and full-present faces outside the QC
> holdout, as observed by the pipeline with in-window panos (§4.2).

Coverage is reported by stratum and by class. If absent and present coverage differ by more than 15 pp, results are
labelled conditional on observation.

**Draw inflation.** Each stratum's draw is inflated by `1/cov_h`, capped at its population. `cov_h` is the stratum's
G4 proxy coverage if G4a passes. If G4a fails, `cov_h` is set to 0.70. That is deliberately conservative: Seattle
#201's GSV coverage was 0.976, but the in-window rule (§4.2) costs coverage.

Either way, `cov_h` is then multiplied by the **in-window retention** measured before the freeze in the B2 run on
QC-a streets (§4.2):

> `r = P(≥ 2 in-window panos | ≥ 2 current panos)`, measured per city and per stratum type.

This is an r2 fix.

### 3.4 Power, by metric, Kish-adjusted, computed before the freeze

**Paired AUC gain.** The committed numbers give a street-clustered SE for a paired full-face AUC gain of about
`0.25/√streets`: Laurens test GSV, 64 streets → 0.257; Seattle hold-out, 505 → 0.252. That is the SE of a
**within-segmenter** paired difference. A comparison across segmenters, such as a fine-tune against the baseline, may
be noisier, so G8 re-checks it with that comparison's own bootstrap.

**DC test split.** About 440 streets, with about 520 full-present and 250 full-absent faces.
- Full AUC: MDE80 ≈ 2.8 × 0.25/√440 ≈ 0.033.
- Weighted specificity: present faces come from S_P (`w ≈ N_P/600`) and S_D (`w ≈ N_D/150`). With plausible
  `N_P ≈ 8,000` and `N_D ≈ 600`, the face-level Kish `n_eff` ≈ 0.95 × nominal: about 490 in test and about 370 in
  dev.
- **Clustering (r2 fix).** These face-level figures treat a street's two faces as independent, and on S_P streets they
  are not: they share panos. With intra-street correlation ρ, the effective n shrinks by about `1 + 0.92ρ`. At ρ = 0.5
  that is about 340 in test and 250 in dev, and the specificity half-width at 0.98 is about 0.015 in test and 0.017
  in dev.
- G6 therefore takes the half-width and the cluster-adjusted `n_eff` from the street-cluster bootstrap, not from the
  face-level formula.
- In dev, about 250–370 effective present faces put a 0.98-specificity tau near the 5th- to 7th-lowest present score,
  not the 1st or 2nd. The 1st or 2nd is where 9(b) found the instability.

**pAUC (FPR ≤ 0.05) gets no power gate.** The Seattle hold-out's half-width was about 0.22 on 505 streets, which
implies an MDE80 of about 0.35 even at this size. No feasible sample makes pAUC a powered bar, so §6 reports it with
its CI as description. The powered tail readings are weighted specificity at a dev-fixed tau and the exact-zero mass.

**G6, design power at the freeze.** From the actual `population.json` `N_h` and `n_h`, B6 writes `power.json`:
- Kish `n_eff` per split and class, face-level and cluster-adjusted;
- full-AUC MDE80, from the formula and from a street-cluster bootstrap that uses Seattle dev scores as the prior score
  distribution;
- the specificity half-width, from that same street-cluster bootstrap.

| gate | threshold |
|---|---|
| test full-AUC MDE80 | ≤ 0.04 |
| test specificity half-width (cluster bootstrap) | ≤ 0.015 |
| effective present faces in dev (cluster-adjusted) | ≥ 250 |
| DC: covered full-absent faces outside QC (proxy × retention) | ≥ 200 |
| Houston: covered full-absent faces outside QC (G3) | ≥ 300 |

**My calls on these gates.**
- I lowered the dev floor from r2's 300 to **250**. Once clustering is counted, 300 would force S_P well past 600
  streets and add GSV load (§5.3). 250 still puts tau at about the 5th-lowest score.
- **200** for DC's covered-absent floor is the top of Neon's 150–200 range.

If a gate fails, raise S_P or S_A up to the population limit, or report to Jon, before anything is fetched. **G8**
re-runs these on the segmented dev split, with the actual scores and the actual comparison, before any test score.

### 3.5 Urban form, measured

For every sampled face, record the 9(c) street density (km of PS street per km² within 400 m) against Seattle's
tercile cuts of 13.7 and 16.4. Report weighted shares per city. If fewer than 40% of DC's weighted present faces fall
in the high tercile, the dense-urban motivation is weaker than assumed, and the plan says so.

## 4. Imagery

### 4.1 Coverage along the PS network, from streetscape-tracker (before any provider call)

**Data.** The tracker's latest per-city snapshots: GSV 2026-12-14 for DC and 2026-10-21 for Houston. Each holds one
pano per 20 m grid point, current imagery only. They are read on klone:
1. from the tracker's published run-file URLs first;
2. otherwise by one batched read-only pull from makelab1 production, after confirming non-interactive access;
3. never through the Mac, whose catalog is stale (2026-11-17).

The production `street_walks` table is checked first, read-only. If a drive-network walk exists for either city, its
per-edge coverage is used. No collector or scheduler is run.

**Proxy.** A face is covered if the snapshot holds at least 2 distinct panos that are:
- within 10 m cross-track;
- more than 12 m from either end;
- at least 8 m apart.

**G4a, calibration on Seattle.** Run the same proxy on Seattle's snapshot over #201's edges, and compare it with #201's
actual selection (`gsv_panos.csv`). It must reach:
- agreement ≥ 0.85;
- **signed bias** |proxy coverage − actual coverage| ≤ 0.10 overall;
- the same bias bound separately for edges shorter than 80 m and edges of 80 m or more.

If G4a fails, the proxy only ranks streets, and `cov_h` falls back to 0.70.

**G4b, current imagery.** Proxy coverage must be ≥ 50% for eligible full-absent faces and ≥ 60% for full-present
faces. A city that fails is dropped for GSV.

### 4.2 Historical panos: what this repo can actually do

Checked in the code (Neon R1-5):
- `sources/gsv.build_pano_record` already stores each pano's `history` list (`metadata.historical`: pano id and
  month).
- `sources/gsv.fetch_pano_by_id` fetches any pano by id through `fetch_metadata_with_retry`, which returns that pano's
  own position and pose.
- `nosidewalk_zeroshot.gsv-views` today enumerates only current coverage-tile panos, and `select_panos` takes the
  newest first.

So selecting a historical pano is a small extension, build item **B2**:
1. For each mid-block candidate, take its `history` entries.
2. Choose the entry closest to the city's vintage window.
3. Re-fetch that pano's metadata by id.
4. Recompute its `s` and cross-track from its own position.
5. Apply the same mid-block, cross-track and spacing rules.

**Untested:** none of this has been run on historical ids in this repo.

**B2 runs before the freeze, on QC-a (r2 fix).** It runs at G4/G5 on klone, over the 40–50 QC-a streets that hold
G5's cards. Their polygon gets its own `--scan-only` run, which is the only provider contact before G6. That run does
three jobs:
1. It is B2's smoke test.
2. It supplies the exact in-window panos that G5's cards show, which are the panos the model will see.
3. It measures the in-window retention `r` that §3.3 folds into `cov_h`.

QC streets are never in the sample, so this does not touch the study frame.

**Vintage windows**, by pano capture month:
- **DC:** 2019-01 to 2023-12. The class is stable across that span by construction (§2.2).
- **Houston:** **2019-01 to 2023-12**, widened from r2's 24 months.
  - The symmetric 2018↔2022 change rule (§2.3) already certifies stability over 2018–2022.
  - Residential ditch streets are often re-driven only every 3–5 years.
  - Panos are preferred nearest mid-2022.
  - H-L18 faces use 2018-01 to 2020-12 instead (§2.3).

**Pano choice.**
- In-window panos come first: nearest the window's centre for DC, and nearest mid-2022 for Houston.
- A face with fewer than `MIN_OBSERVED_PANOS` in-window panos is unobserved.
- Out-of-window panos are not used in the primary analysis.
- The same window applies at G7, at selection and in the reports. That removes the conflict between r1's three date
  rules.

**Fallback if the B2 smoke test fails.** Use current panos only. Panos newer than the window are allowed and flagged
`post_vintage`, and results are reported with and without post-vintage faces.

### 4.3 Provider contact: scan-only, then fetch, on klone

1. Build each city's polygon: the union of 40 m buffers around the frozen sample's edges.
2. Run `python main.py <poly> --name wf-<city>-scan --scan-only` (GSV) on klone. This is the only enumeration, and its
   `scan.json` is archived.
3. Run `gsv-views`, made city-aware by B1 and seeded from `scan.json` by B2. It fetches metadata for the candidates and
   their history entries before any image download.
4. **G7, the coverage stop gate.** In-window coverage, measured from that metadata, must meet G4b's floors (≥ 50%
   absent, ≥ 60% present). If it does not, the city is dropped for GSV, or re-planned with Jon, before any image
   download. This replaces r1's "report coverage from the scan".
5. Download and render:
   - up to 5 panos per street, ≥ 8 m apart, ≤ 10 m cross-track;
   - two 90° views per pano, pitch −30°;
   - equirects deleted after rendering.

**Jobs.** sbatch CPU jobs, `--account=makelab --partition=ckpt-all`, as one job chain per city.
- Work directory: `/gscratch/scrubbed/$USER/wf-<city>/`, with a test write first.
- Each city is archived to makelab2 well inside the 21-day scrub window.
- DC's chain never waits on Houston's.

### 4.4 Mapillary

Deferred (D2), and B3 is out of the initial build. Mapillary is revisited only if a read-only Mapillary version of G4b
shows ≥ 25% street coverage at ≤ 4 m cross-track, spread over several contributors and over non-arterial streets. It
would then get its own section: a vintage window, a cap per contributor and per sequence, and a tilt filter.

### 4.5 Segmentation

Dev and test views are segmented on klone GPU with the #201 recipe, unchanged, and gridded by `whole_face.py grid`.
Sealed views stay unsegmented. Nothing is segmented before G6.

## 5. Gates, build items, cost, archive

### 5.1 Gates (acyclic; each city runs its own chain)

| Gate | Step | Pass | On fail |
|---|---|---|---|
| G0 | Jon approves this plan and decides D1–D4 | — | stop |
| P0 | Pre-flight: streets pull, Overpass, layer schema parity (DC), P0-H (Houston) | match ≥ 95%; schemas mapped | fix inputs |
| QC | Carve the QC holdout (QC-a, QC-b): DC 20%, Houston ≥ 90 streets per half | truth-independent, seeded; P0-H confirms Houston sizes | resize QC within the 20% cap; shrink the S_D slot |
| G1 | Line port vs SDOT | §2.1 | fix B5 |
| G1b | DC ray-caster: synthetic tests, OSM consistency, sensitivity rule | §2.2 | fix B5 |
| G2 | Two-sided PS-label QC on QC-a (DC; Houston reported only) | §2.4 | one revision, then re-run on QC-b |
| G3 | Houston truth route and absent count | §2.3 | H-D, or drop |
| G4 | Tracker coverage (G4a calibration, G4b floors), then B2 on QC-a: scan-only, historical-pano smoke test, in-window retention `r` | §4.1, §4.2 | `cov_h` fallback; B2 fallback to post-vintage panos; drop GSV |
| G5 | Jon's audit, one sheet per city | §2.4 bars | one revision, re-audit on QC-b, then drop |
| G6 | **Freeze**: truth tables (all vintages), QC lists, `face_sample.csv`, `population.json` with roles, `power.json` with the design gates (cluster bootstrap, absent floors), `r`, codebook, this plan's sha256; committed and archived | §3.4 design gates | resize the strata, or go to Jon |
| G7 | Scan-only plus metadata: in-window coverage stop gate | §4.3 | drop the city for GSV, or re-plan |
| G8 | Dev power re-check on actual scores | §3.4 | back to Jon before any test score |

### 5.2 Build items (each small, each with doctests)

- **B1.** `nosidewalk_zeroshot.py`:
  - `CITY` becomes `--city`;
  - a city prefix in `view_id`;
  - uniqueness asserts after every concat;
  - a `views_sealed/` split.
- **B2.** `gsv-views --scan-json`, plus historical-pano selection inside a vintage window (§4.2).
- **B4.** Whole-face cards in `truth-sheet`:
  - opaque ids, one city per sheet;
  - 360° links, an aerial tile and capture dates;
  - a temporal_change box;
  - hidden duplicates placed ≥ 15 cards apart;
  - the codebook.
- **B5.** `scripts/gis_face_truth.py`, a new module:
  - paged layer fetch with a manifest, CRS and unit asserts, and schema parity;
  - the line recipe (Houston, and the SDOT port), with local-segment side and the parallelism filter;
  - the DC ray-caster;
  - vintage change detection;
  - the in-scope filter (dual-carriageway geometry, roundabouts, bridges and tunnels);
  - the tracker coverage proxy.
- **B6.** `whole_face.py city-sample`:
  - the QC carve-out;
  - street-level strata and `w_h`;
  - splits and roles;
  - the design `power.json`.

B5 and B6 span several files, so they fall under Jon's plan-mode rule. This document is that plan.

### 5.3 Cost and time (estimates)

**GSV calls are the real cost.** Klone is free, but the calls are not. #201 fetched 2,358 panos and 5,757 candidate
metadata records for 504 edges: 4.7 panos and 11.4 candidates per edge.

| | DC | Houston (upper bound) |
|---|---|---|
| sampled streets | ~1,110 | ~1,000 (whole frame: ~208 km / 120 m ≈ 1,700 edges, less eligibility, scope and QC) |
| streets fetched, after `1/cov_h` ≈ 1/0.75 | ~1,480 | ~1,000 |
| candidate metadata calls | ~17,000 | ~11,000 |
| historical metadata calls | ~7,000 | ~5,000 |
| image downloads | ~7,000 | ~4,700 |
| transient storage | ~10 GB | ~7 GB |

That totals about 40,000 metadata calls and 12,000 image downloads, roughly five times #201. The pre-freeze B2 run
on QC-a streets (§4.2) adds about 250 panos per city, which is negligible. Doubling DC's QC holdout costs no calls,
since QC streets are fetched only for G5's cards. The calls run at #201's
concurrency, through the same streetlevel path production runs use, spread over 2–3 days per city. Sealed views are
about 30% of the load; they are fetched now because GSV imagery churns.

**Compute.**
- CPU: about 4–8 h per city on ckpt.
- GPU: segmenting about 9,800 dev+test views for DC and about 6,600 for Houston takes about 0.7 + 0.5 A40-hours,
  scaled from #201's 0.40 h for 5,776 views.

**Money.** None: klone ckpt is free, and there is no Tillicum and no API credit.

**Jon.** About 45 min per city for G5, plus up to 45 min more if a city needs a QC-b re-audit. One email (D1), sent
only if P0-H justifies it.

**Calendar.** DC takes about 1.5–2 weeks of sessions. Houston depends on D1.

### 5.4 Archive

One folder per city, each separate: `/projects/makeabilitylab/sidewalk-auto-labeler/whole-face-cities/<city>/`, with
`SHA256SUMS` and a `MANIFEST.md`. It holds:
- raw GIS pulls for every vintage, with the query URLs and fetch dates;
- the PS streets pull and the Overpass response;
- the tracker snapshot filenames with their sha256, and the proxy output;
- the QC lists, the truth tables, and the sample, population, roles and power files;
- `scan.json`, the metadata cache and the selected-pano lists;
- `views/` (dev and test) and `views_sealed/`, as separate tars;
- the label maps;
- the G5 sheets, exports and keys.

That is about 2–3 GB per city.

makelab2 is campus-only: writing there needs OnNet up and Jon's permission for each write. The dataset does not count
as backed up until IT confirms the folder is covered.

A private Planning issue indexes the archive and holds anything sensitive, such as correspondence with HPW. Public
repos get only paths and hashes.

## 6. Evaluation use (short; the test gets its own pre-registration)

**What the cities are for.**
1. **DC: the dense-urban specificity tail and ties at zero.**
   - Weighted specificity at a dev-fixed tau.
   - The exact-zero present mass.
   - pAUC (FPR ≤ 0.05), as description only.

   All three are read against DC's estimated GIS false-present floor (§2.4).
2. **Houston: recall on absent faces.** Ditch streets are included only under H-T or H-L.
3. **One transfer reading.**
   - A threshold rule fitted on Seattle-dev plus DC-dev, then read on Houston test.
   - The reverse, but only under H-T or H-L.

   Each is reported per city.

**Candidates.** Whatever the next pre-registration names: the baseline, a fine-tuned segmenter, or a tie-robust
threshold rule.

**Readings, per city and split.**
- Weighted full-face AUC.
- Specificity and recall at the dev tau.
- Exact-zero mass by class.
- Coverage.
- Discordant-street AUC.
- pAUC, as description.

Secondary readings:
- the HT-weighted flag rate over **all** sampled partial faces, in S_A, S_P and S_R;
- the far-curb subset;
- post-vintage faces, if B2 falls back.

**Firewall.**
- No score is computed on any face of either city before G6.
- No DC or Houston face, from any split or from QC, trains a segmenter.
- Dev is used for calibration and selection only.
- Sealed views are not segmented until the final freeze.

## 7. Decisions for Jon

Each decision below gives a recommendation. Neon's round-2 judgments approve all four, given the r2 fixes, which are
applied.

- **D1. Houston's surveyed extent.**
  - **First, P0-H.** It is read-only and takes about 1 h. It covers the two-way HGAC/HPW recall check per PS region,
    QC sizing, ownership fields, density terciles and provisional counts.
  - **Then, if P0-H finds ≥ 450 eligible full-absent faces in the PS frame:** send one email to Houston Public Works
    or DTS asking for the 2022 van trajectories (route H-T). Meanwhile, use H-L in the regions where both recall
    checks pass, and H-L18 in the regions that pass check (a) only.
  - **If, 2 weeks after the email, H-T, H-L and H-L18 together still miss G3:** choose (c) Houston as discordant-only
    (H-D), or (d) move the absent-heavy slot to Madison or West Chester under a separate plan.
  - DC proceeds regardless.
  - **Recommendation:**
    - send the email if P0-H is favourable;
    - if it is not (fewer than 450 absent faces, or most regions fail both checks), choose (d), the backup city;
    - choose (c) only if Houston's discordant streets alone are wanted for side resolution.
- **D2. Mapillary.**
  - GSV only for both cities, and B3 is not built.
  - Mapillary is revisited only if a read-only G4b run on Mapillary clears ≥ 25% street coverage across multiple
    contributors.
  - **Recommendation: approve.** Neon agrees.
- **D3. Size and splits.**
  - Street-level strata.
  - QC holdout carved first: 20% in DC, and at least 90 streets per half in Houston.
  - Then dev 30 / test 40 / sealed 30.
  - DC gets about 1,110 streets, giving about 1,300 present and about 630 absent faces. Houston is limited by its frame.
  - Cost: about 40,000 GSV metadata calls and 12,000 image downloads (§5.3). Sealed views are fetched now.
  - **Recommendation: approve.** If the GSV load must be capped, S_P is the lever, subject to G6's cluster-adjusted
    dev floor of ≥ 250.
- **D4. Audit.**
  - One sheet per city: about 40 cards, about 45 min.
  - DC is stratified toward present faces that conflict with PS labels, gated on the HT-weighted combined
    false-present estimate (flip + part ≤ 5% and flips ≤ 3%).
  - The per-stratum bar of ≤ 2 of 12 applies to the unenriched strata only.
  - Caps: can't tell ≤ 20%, temporal_change ≤ 20%, duplicates ≥ 3 of 4.
  - A city that needs a revision costs one QC-b re-audit of the same size.
  - **Recommendation: approve.** Set a stricter bar only if you want G5 to fail earlier. It still cannot certify
    rates below a few percent (§2.4).

**Jon's decisions, 2026-12-18:** D1, D2, D3 and D4 approved as recommended. Jon added that Mapillary and GSV
could be intermixed at the same locations to get truth for both sources. The GIS truth does not depend on the imagery,
so every sampled face is truth for both. The proposed amendment to D2 is a **paired Mapillary subset**: the sampled
faces that also have Mapillary 360 coverage, fetched for both sources, to give within-face source comparisons. It is
sized from a read-only streetscape-tracker coverage count on the frozen sample, and it never filters or reweights the
GSV sample. Open: where the Mapillary token may live (klone), and 9(d)'s off-roadway capture rule.

## 8. Riskiest assumptions

1. **Houston's layer can be made to mean "absent".** Both H-T and H-L are uncertain, and H-D gives a narrower estimand.
2. **DC's ray-caster plus planimetrics reproduce sidewalk presence.** G1b checks the implementation only. G2 and G5
   check the truth, G2 at scale and G5 by hand, but neither can certify a false-present rate below a few percent. That
   floor is carried into every specificity result.
3. **Historical panos can be selected by id.** The code path exists but is untested. It is now tested before the
   freeze, on QC-a (§4.2), and the fallback is post-vintage panos, flagged.
6. **HGAC 2018 and HPW 2022 recall checks are meaningful per PS region.** Regions with few sidewalks have few
   conditioning faces. P0-H reports each region's denominators, and a region with fewer than 30 present faces in
   either layer counts as **fail** (my call).
4. **The 20 m tracker grid estimates street coverage to within 0.10.** G4a tests this. If it fails, `cov_h` falls back
   to 0.70.
5. **Paired SE ≈ 0.25/√streets carries over** to new cities and to comparisons across segmenters. G6 and G8 re-check
   it.

## 9. Response to review round 1 (`../combo_review/neon_plan_r1.json`)

| # | Finding (severity) | Response | What changed, or why not |
|---|---|---|---|
| 1 | Sizes and splits starve the tail; Kish ignored; G8's 0.06 bar impossible for pAUC (fatal) | **Accepted, partly changed** | **Accepted:** dev 30 / test 40 / sealed 30; Kish `n_eff` and metric-specific gates, computed at the freeze (G6) rather than after collection; S_P raised to 600 streets (about 1,300 present faces).<br>**Rejected:** 1,500–2,500 present faces "for free". GSV calls are the cost (§5.3). About 370 effective present faces in dev already move tau away from the extreme order statistic, and doubling the fetch only narrows the test half-width from 0.012 to 0.010.<br>**Rejected:** any pAUC power gate. No feasible size powers it. pAUC is reported as description, and the powered tail readings are specificity and the exact-zero mass. |
| 2 | Houston: rule 2 mislabels and excludes; 150-face floor too low; frame unchecked (fatal) | **Accepted** | Rule 2 is withdrawn. The P0-H pre-flight comes before any email. Truth routes are H-T, H-L and H-D. G3 now requires ≥ 300 covered absent faces (Neon's alternative to 450–500 eligible). Houston→DC transfer is off under H-D. D1 gains a backup-city option. |
| 3 | DC ray-caster unvalidated and buggy; OSM filter wrong (fatal) | **Accepted** | Dissolved carriageway; station snapping; first-hit precedence; parking lots as crossings; a denominator floor and 0/0 handling; stairs excluded; a symmetric canopy rule; vintage change by opposite class or Δ > 0.3, with schema parity checked; G1b validation; geometric dual-carriageway detection; roundabouts dropped; bridge and tunnel tags other than `no` dropped.<br>**Changed:** a drive counts as a crossing only if it opens at the curb (within 1 m). This narrows Neon's "drive at c". |
| 4 | Mixed strata leak across splits; no faces left outside the sample; G2/G5 circular (fatal) | **Accepted** | Mutually exclusive street-level strata, with whole streets sampled; a QC holdout (QC-a and QC-b) carved before truth is derived and independent of it; an acyclic gate order; `w_h` on sampled streets; `MIN_OBSERVED_PANOS = 2` stated. |
| 5 | Pano date rules conflict; historical panos unused; Houston vintage rule asymmetric (major) | **Accepted, after checking the code** | `history` and `fetch_pano_by_id` exist, so B2 selects in-window historical panos, with a smoke test and a stated fallback. One window per city is used everywhere. The Houston change rule is made symmetric. |
| 6 | G5 weak on false-present; part and can't-tell unbounded; interleaving blocks DC; G2 one-sided (major) | **Accepted, within the rater budget** | Separate sheets per city; DC stratified toward PS-conflicted present faces; caps on part, can't tell and duplicates; a temporal_change box; rules for setbacks and cards with no imagery; G2 two-sided.<br>**Rejected:** growing G5 to certify a low error rate. That needs about 100 error-free cards per class, far beyond a single rater's budget. Instead G2 covers scale, and the GIS error floor is carried into the results. |
| 7 | Houston recipe gaps; sensitivity runs without a bar (major) | **Accepted** | `absent_evidence_frac` defined per route; trajectory coverage of ≥ 80% of the interior; local-segment side; a 30° parallelism filter; a 10% class-change sensitivity rule. |
| 8 | Proxy bias, no `cov_h` fallback, scan with no stop gate, B3 premature (major) | **Accepted** | A signed-bias gate, checked by edge length; `cov_h` fallback of 0.70; G7 stops the run before downloads; the budget includes `1/cov_h` inflation; B3 removed.<br>**Not done:** a Mapillary calibration of the proxy, since there is no Mapillary arm. |
| 9 | CRS, Overpass matching, tracker access, sealed isolation, scrubbed coupling, fine-tune vs tau (minor) | **Accepted** | EPSG:26985 and EPSG:32615 with unit asserts; Overpass match ≥ 95% with a spatial fallback; published tracker URLs first; `views_sealed/`; a job chain and archive per city; a firewall against training any segmenter on these cities. |

**Neon's D1–D4 judgments** are adopted in §7, with two differences:
- **D1.** HGAC (H-L) is tried before the backup city. The backup city replaces it only if HGAC fails the wall-to-wall
  test.
- **D3.** S_P is sized to the Kish target, not to 1,500–2,500 faces, because of the GSV load.

## 9b. Response to review round 2 (`../combo_review/neon_plan_r2.json`)

Neon's verdict was approve with changes. It found all four round-1 fatal findings resolved, and accepted all three
r2 rejections (S_P size, no pAUC gate, no larger audit). Every round-2 fix is applied. Where a fix left a value
open, the table says what I chose.

| # | Finding (severity) | Response | What changed (my calls marked) |
|---|---|---|---|
| 1 | P0-H's ±20% wall-to-wall test is backwards; H-L plus the change rule deletes undriven present faces (major) | **Accepted** | • P0-H item 2 is now the two-way, per-region recall check: P(HGAC present given HPW present) ≥ 0.85 and P(HPW present given HGAC present) ≥ 0.85.<br>• H-L applies only in regions that pass both; new route H-L18 (HGAC alone) applies in regions that pass (a) only.<br>• The change rule now fires on a different whole-face class or a built_frac change greater than 0.15.<br>• *My calls:* H-L18's pano window is 2018-01 to 2020-12, and a region with fewer than 30 conditioning faces fails. |
| 2 | The obstructed-area rule voids clear sidewalks when shadow or lean lies behind them (major) | **Accepted** | • An obstructed area now voids a sidewalk hit only if it overlaps the stretch from the curb to the sidewalk; with no hit, the full 8 m window still applies.<br>• G1b reports unknown dropout by density tercile.<br>• New doctests: centerline offsets in both directions, and building lean behind a clear sidewalk.<br>• *My call:* a 10 pp gap in dropout between high and low terciles triggers an inspection. |
| 3 | The ≤ 2-of-12 bar on DC's enriched conflict stratum fails an accurate layer; temporal_change has no cap (major) | **Accepted** | • The per-stratum bar now applies to the unenriched strata only.<br>• DC full present is gated on the HT-weighted combined estimate; the conflict stratum is reported only.<br>• temporal_change is capped at 20%.<br>• *My calls:* both clauses are required (flip + part ≤ 5% **and** flips ≤ 3%), and Houston's absent bar outside H-L is ≤ 2 of 16. |
| 4 | Houston's 24-month window is too narrow; B2's smoke test came after the freeze (major) | **Accepted** | • Houston's window is now 2019-01 to 2023-12, with panos chosen nearest mid-2022.<br>• B2 runs before G6, on QC-a streets through their own `--scan-only` run.<br>• G5 cards show the in-window panos the model will see.<br>• In-window retention r is folded into cov_h. |
| 5 | A 10% QC split in half starves Houston's QC-a and DC's G2 (major) | **Accepted** | • DC's QC holdout is now 20% (about 1,000 streets per half).<br>• Houston gets at least 90 streets per half, capped at 20% of the frame, sized at P0-H; the S_D slot shrinks if QC-a has fewer than 8 such faces.<br>• *My call:* 90, from Neon's 80–100 range. |
| 6 | Clustered specificity, the S_R definition, the OSM denominator, DC's Δ threshold and absent floor (minor) | **Accepted** | • G6 takes its half-width and n_eff from the street-cluster bootstrap.<br>• S_R requires at least one partial face; the partial-face flag rate is reported over all strata.<br>• G1b's OSM check is restricted to faces with OSM sidewalk mapping.<br>• DC's vintage Δ is now 0.15.<br>• DC's covered-absent floor is ≥ 200.<br>• *My calls:* 200 is the top of Neon's 150–200 range. The dev floor drops from 300 to a cluster-adjusted 250: once clustering is counted, 300 would push S_P past 600 streets and add GSV load. |
