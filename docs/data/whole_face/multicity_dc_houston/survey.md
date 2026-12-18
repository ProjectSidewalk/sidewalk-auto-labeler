# Whole-face NoSidewalk truth without a rater: US Project Sidewalk city survey (issue 246)

Desk survey, 2026-12-18. Read-only: no jobs, no provider APIs, no ssh. Raw facts: `survey.json`; PS stats
`ps_overallstats/<city>.json`.

**Sources of each column**
- *PS labels / NoSidewalk / km:* each city's `/v3/api/overallStats` (fetched today, `utm_source=team`). The labels
  column includes AI labels, counted in parentheses. *km explored* is human-audited street length (no overlap), and
  *explorable* is the PS street network. The PS street network is the frame faces would come from.
- *GSV / Mly-360 cov %:* the streetscape-tracker published catalog (copy at
  `../cities/cities.json.gz`, generated 2026-12-17), latest run. It is the share of 20 m grid points over the
  city's search box that have imagery. Non-street land is included, so it compares cities only roughly and is
  not street coverage. Six NJ/PA/IL PS cities are not in the tracker.
- *Form:* approximate 2020 Census population and density from memory (in `survey.json`). Verify before citing.
- *Municipal layer:* WebSearch plus metadata fetches. "?" means the publisher does not say. "Not found" means
  not found in 1–2 searches, not proof that no layer exists.

| City | Excluded | Form | PS labels (AI) | PS NoSidewalk | PS km explored / explorable | GSV cov % | Mly-360 cov % | Municipal layer | Complete? | Sides |
|---|---|---|---|---|---|---|---|---|---|---|
| Washington, DC |  | dense urban | 249,174 (0) | 45,281 | 1714 / 1776 | 74.5 | 12.6 | found | yes | no side attribute; per side derivable geometrically (as SDOT built_frac was) |
| Seattle, WA | existing SDOT truth | dense urban | 263,468 (0) | 51,727 | 2249 / 2254 | 49.3 | 5.6 | found (in use) | yes | yes |
| Columbus, OH | human truth (bakeoff) | suburban | 41,242 (0) | 9,375 | 246 / 287 | 50.4 | 0.0 | found | yes | gaps encoded explicitly (X) |
| Pittsburgh, PA |  | dense urban | 25,827 (0) | 3,509 | 206 / 826 | 71.7 | 0.4 | partial lead | ? | - |
| Newberg, OR |  | small town | 17,453 (0) | 7,039 | 146 / 152 | 46.0 | 0.9 | not found | ? | - |
| Chicago, IL |  | dense urban | 180,862 (0) | 14,987 | 2568 / 14728 | 62.5 | 1.1 | found | yes | both/one/neither per segment; "one" does not say which side |
| Oradell, NJ |  | suburban | 13,613 (0) | 5,696 | 57 / 57 | 68.7 | 0.0 | partial | ? | - |
| Teaneck, NJ |  | suburban | 23,399 (0) | 7,226 | 195 / 196 | 81.2 | 1.3 | partial | ? | - |
| Walla Walla, WA |  | small town | 20,734 (0) | 9,920 | 276 / 415 | 31.9 | 2.3 | not found | ? | - |
| St. Louis, MO |  | dense urban | 109,494 (0) | 21,091 | 1299 / 1766 | 63.3 | 0.7 | partial lead | ? | - |
| Los Angeles, CA |  | dense urban | 1,146 (0) | 1 | 21 / 54 | 68.0 | 4.4 | partial lead | ? | - |
| Mendota, IL |  | small town | 18,259 (0) | 12,412 | 75 / 76 | 18.8 | 0.0 | not searched individually | ? | - |
| Knox County, OH |  | small town / rural | 15,590 (0) | 12,621 | 224 / 1728 | 31.1 | 0.0 | not found | ? | - |
| Cliffside Park, NJ |  | dense urban | 1,051 (0) | 41 | 11 / 40 | not in tracker | not in tracker | partial | ? | - |
| Blackhawk Hills, IL |  | small town / rural | 206 (0) | 37 | 5 / 129 | not in tracker | not in tracker | not searched individually | ? | - |
| Columbia, SC | sealed held-out city | suburban | - | - | - | 33.1 | 0.0 | not searched (sealed) | ? | - |
| West Chester, PA |  | small town (dense core) | 1,241 (0) | 137 | 24 / 61 | not in tracker | not in tracker | found (regional) | yes | no side attribute; gap analysis gives per-segment coverage |
| Danville, IL |  | small town | 14,867 (0) | 5,890 | 127 / 127 | 27.7 | 0.0 | exists, not public | ? | - |
| Detroit, MI |  | dense urban | 2,067 (0) | 23 | 19 / 208 | 74.9 | 25.3 | found (regional) | ? | no side attribute; derivable geometrically |
| Hackensack, NJ |  | dense urban | 425 (0) | 81 | 5 / 5 | not in tracker | not in tracker | partial | ? | - |
| Clifton, NJ |  | suburban | 267 (0) | 72 | 6 / 9 | not in tracker | not in tracker | partial | ? | - |
| Maywood, NJ |  | suburban | 3,892 (0) | 1,524 | 42 / 42 | not in tracker | not in tracker | partial | ? | - |
| Madison, WI |  | suburban | 1,614 (0) | 297 | 26 / 44 | 40.3 | 3.1 | found (access unclear) | yes | road-level both/one/none in MPO data (field names unconfirmed) |
| Niagara Falls, NY |  | small town | 1,601 (0) | 120 | 24 / 346 | 47.0 | 1.0 | not found | ? | - |
| Vancouver, WA |  | suburban | 65,041 (64,814) | 116 | 4 / 1074 | 42.8 | 0.3 | found (unverified detail) | ? | - |
| Tucson, AZ |  | suburban | 6,125 (0) | 1,216 | 40 / 41 | 31.9 | 0.1 | not found | ? | - |
| Paterson, NJ |  | dense urban | 30,652 (0) | 1,576 | 348 / 348 | 82.1 | 0.0 | partial | ? | - |
| Richmond, VA |  | suburban | 13,566 (12,962) | 8 | 5 / 47 | 62.3 | 6.1 | not found (municipal) | ? | - |
| Fort Wayne, IN |  | suburban | 1,115 (0) | 249 | 7 / 89 | 39.5 | 0.3 | not found | ? | - |
| Virden, IL |  | small town | 641 (0) | 400 | 14 / 44 | 33.9 | 0.0 | not searched individually | ? | - |
| Gainesville, FL |  | suburban | 16,894 (0) | 8,311 | 323 / 564 | 26.8 | 0.0 | exists, not public | ? | - |
| Waltham, MA |  | suburban | 4,218 (0) | 353 | 64 / 237 | 66.5 | 4.2 | not found | ? | - |
| Houston, TX |  | suburban | 1,525 (0) | 399 | 23 / 208 | 63.3 | 12.4 | found | ? | no side attribute; derivable geometrically |
| Newport, KY |  | small town (dense core) | 427 (0) | 119 | 2 / 80 | 73.7 | 17.0 | not found | ? | - |
| Laurens, IA | expert-label truth | small town | 6,241 (1,575) | 2,617 | 21 / 21 | 51.6 | 19.8 | not needed (excluded) | ? | - |
| Juneau, AK |  | small town | 4,985 (4,932) | 0 | 0 / 27 | 3.3 | 0.6 | not found | ? | - |
| Evansdale, IA |  | small town | 159 (0) | 159 | 0 / 53 | 39.6 | 9.9 | not searched individually | ? | - |
| Rio Linda, CA |  | suburban / semi-rural | 347 (0) | 297 | 1 / 83 | 45.0 | 11.6 | not found | ? | - |

The layer URLs, formats, licences, dates and caveats are in `survey.json` (`gis` block per city).

## Ranked shortlist (excluded cities omitted)

The key test is whether a missing feature means the sidewalk is absent. Only inventories built to cover the
whole network pass it. Planimetric aerial captures (DC, DVRPC, SEMCOG, Madison polygons) and segment-coded
inventories (CMAP, Madison MPO) pass it. Project or ADA layers (St. Louis) and county-route-only layers
(NJDOT) do not. Only CMAP and the Madison MPO encode absence explicitly. For the others, per-side truth has to
be derived geometrically, as SDOT's `built_frac` was.

1. **Washington, DC (dense urban).** The best match to the SDOT recipe:
   - a citywide planimetric polygon layer, 2023 capture, CC BY 4.0, with dated vintages back to 2005, so the
     truth can be matched to the panorama capture year;
   - GSV 74.5%, Mapillary-360 12.6% (the highest of the large cities);
   - PS has 1,714 km audited and 45k NoSidewalk labels, so stratifying on discordant streets works as it did in
     Seattle;
   - the Neon review faulted the last plan for skipping DC.

   *Risks:*
   - no side field, so we build side assignment and accept its error near corners and medians;
   - tree canopy hides sidewalks in the aerial capture (they are interpolated);
   - alleys and service roads in the PS network need an in-scope filter;
   - absent faces are likely concentrated in a few wards (Anacostia, edge areas).
2. **Chicago (dense urban).** CMAP's 2018 regional inventory codes each road segment as sidewalk on both, one
   or neither side. Absence is explicit, and that is the cleanest "absent" signal found. GSV 62.5%. PS has
   2,568 km audited and 15k NoSidewalk labels.

   *Risks:*
   - "one side" does not say which side, so only both/neither segments give face truth, unless side is
     recovered from the City's 2012 polygons;
   - imagery is from 2018;
   - the licence is unconfirmed (the datahub page did not render);
   - Chicago is nearly all sidewalk, so full-absent faces will be few: industrial edges, viaducts. Power for
     recall is weak, but it is very good for specificity on car-lined dense streets.
3. **Houston (suburban, sprawl).** The city's 2022 mobile-LiDAR/imagery extraction has 61k sidewalk lines and
   1,601 mi, with condition fields, and COHGIS data is public domain. Open-ditch streets with no sidewalk are
   common, so there are plenty of absent faces: the opposite end of the distribution from Chicago and DC.
   GSV 63.3%, Mapillary 12.4%.

   *Risks:*
   - 2,342 mi were driven, against a much larger city network. It is unconfirmed that every street was driven,
     so "no feature" may mean "not driven". Coverage must be checked against the drive extent before use (the
     single largest risk on this list).
   - no side field;
   - the PS frame is small (23 of 208 km audited, launched 2026-07).
4. **West Chester, PA (small town, dense borough).** DVRPC's pedestrian network (sidewalk subtype) was digitized
   from 2017 imagery for the suburban PA counties. Use is unrestricted. A gap analysis gives per-segment
   coverage. It fills the small-town slot with municipal-grade truth.

   *Risks:*
   - **not in streetscape-tracker**, so imagery coverage is unknown and needs a tracker assessment first
     (through that project, not from here);
   - small frame (24 of 61 km audited, 137 NoSidewalk);
   - 2017 capture;
   - no licence text.
5. **Madison, WI (suburban).** The Greater Madison MPO stores sidewalk coverage on road centerlines (both, one
   or none; 39% of urban roads have none), and there are 2023 city sidewalk polygons. GSV 40.3%, Mapillary
   3.1%.

   *Risks:*
   - public download of the MPO coverage attribute is unconfirmed ("shared with partner communities"); it may
     need a request;
   - the PS frame is tiny (26 of 43 km), so faces could come from outside PS's network, which breaks the
     PS-label strata.
6. **Detroit (dense urban, high vacancy).** SEMCOG's 2019 aerial sidewalks layer, updated quarterly. GSV
   74.9%, and Mapillary 25.3%, the highest of any candidate, which helps a Mapillary arm.

   *Risks:*
   - no licence, and completeness is undocumented;
   - sidewalks on vacant blocks may be overgrown, which makes "present" hard to define;
   - PS barely labelled it (19 km, 23 NoSidewalk; the Neon review flagged this).
7. **Vancouver, WA (suburban): conditional.** A city sidewalk view of Clark County GIS data, refreshed weekly.
   PS network is 1,074 km.

   *Risks:*
   - item metadata could not be opened (bot check), so format and completeness are unverified;
   - 99.7% of PS labels are AI, and only 5 km is human-audited, so there is no human-label stratum.

Not shortlisted:
- **Pittsburgh:** only a block-group walkability bundle; the source is unclear.
- **St. Louis:** the layer appears project-scoped.
- **Los Angeles:** GeoHub polygons are not located, and the PS area is tiny.
- **Gainesville and Danville:** the inventories exist but are not public; a request could unlock them.
- **NJ cities:** county routes only, from 2006–07.
- **Tucson, Fort Wayne, Waltham, Newberg, Walla Walla, Niagara Falls NY, Juneau, Rio Linda, Knox, Newport:**
  nothing found.

Suggested mix: DC + Chicago for dense urban, Houston (after its extent check) for suburban, and West Chester
for small town, with Madison as the suburban alternate. That spans the forms without filtering on Mapillary
coverage.

## Notes and surprises

- **Columbus (excluded) already has a municipal layer that encodes gaps explicitly.** It is MORPC/TranSystems,
  with `X = no sidewalk`. It could be a free cross-check of the bakeoff's human truth there. "Not field
  verified."
- Six PS cities are missing from streetscape-tracker: Cliffside Park, West Chester, Hackensack, Clifton,
  Maywood and Blackhawk Hills.
- PS label counts in Vancouver and Richmond are almost all AI (64,814 of 65,041 and 12,962 of 13,566), so they
  are not crowd signal.
- The tracker coverage % is grid-based over a bounding box, so it is not comparable to street coverage. A street
  walk exists for only 6 cities. Street-level imagery coverage for the PS face frame must still be measured,
  read-only from existing data where possible.

## Sources

- PS city list: `../cities/ps_cities.json`. Per-city stats: `https://<city>/v3/api/overallStats?filetype=json&utm_source=team`.
- streetscape-tracker catalog copy: `../cities/cities.json.gz` (2026-12-17).
- Neon review: `docs/data/whole_face/neon_review_2026-12-18_multicity_plan.json`.
- DC: https://maps2.dcgis.dc.gov/DCGIS/rest/services/DCGIS_DATA/Planimetrics_2023/MapServer/11 ; https://catalog.data.gov/dataset/sidewalks-2023
- Chicago: https://datahub.cmap.illinois.gov/dataset/regional-sidewalk-inventory ; https://www.cmap.illinois.gov/documents/10180/1071582/Sidewalk_Inventory_Presentation.pdf/49483302-67fd-7c11-99ed-f1bee9959fd3 ; https://catalog.data.gov/dataset/sidewalks-097b1
- Houston: https://geogimsms.houstontx.gov/arcgis/rest/services/Sidewalks/MapServer/0 ; https://mycity.houstontx.gov/about.html
- West Chester / DVRPC: https://catalog.dvrpc.org/dataset/dvrpc-pedestrian-network ; https://dvrpc.org/Walk/pdf/DVRPCSidewalkInventory_websiteMar2018.pdf ; https://dvrpc.org/webmaps/sidewalk-gaps
- Madison: https://www.cityofmadison.com/node/115091 ; https://geo.btaa.org/catalog/3F00BB18-E716-420E-870A-B1B5CF012AF4
- Detroit / SEMCOG: https://detroitdata.org/dataset/sidewalks-and-crosswalks
- Vancouver WA: https://geo.btaa.org/catalog/6506a0f173bf4329aaa0baac61b61877_0 ; https://gis.clark.wa.gov/arcgisfed2/rest/services/MapCatalog/Transportation/MapServer/layers
- Columbus / MORPC: https://gis.columbus.gov/arcgis/rest/services/Schemas/RegionalLayers/MapServer/3
- St. Louis: https://maps8.stlouis-mo.gov/arcgis/rest/services/BPS/Curb_Ramps_and_Sidewalks/MapServer
- Pittsburgh: https://catalog.data.gov/dataset/sidewalk-to-street-walkability-ratio
- Los Angeles: https://www.lewis.ucla.edu/programs/data/los-angeles-commercial-sidewalks-al-fresco/ ; https://cityclerk.lacity.org/onlinedocs/2021/21-1469-S1_misc_02-10-26.pdf
- Gainesville: https://www.gainesvillefl.gov/files/assets/public/public-work/documents/ada-transition-plan-for-sidewalks-and-curb-ramps.pdf
- Danville: https://www.casestudies.com/company/deepwalk/case-study/danville-prioritizes-sidewalk-access
- NJ: https://www.nj.gov/transportation/refdata/countysidewalks/
- Tucson: https://pagregion.com/wp-content/docs/pag/2020/08/SidewalkInventory2012.pdf
- Richmond: https://maprva.org/projects/sidewalks
- Walla Walla: https://www.wallawallawa.gov/government/technology-services/geographic-information-systems-maps
- Newberg: https://www.newbergoregon.gov/planning/page/inventory-historic-sidewalk-features
