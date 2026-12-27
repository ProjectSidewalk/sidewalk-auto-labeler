# NoSidewalk Phase 0: truth census and OSM sidewalk-tag coverage (#220 items 1 and 2)

Issue: [ProjectSidewalk/sidewalk-auto-labeler#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220), Phase 0 items 1 and 2.
Code: `scripts/nosidewalk_census.py` (`labels`, `osm`, `report`). Data read 2026-12-11 from the public
Project Sidewalk v3 API and from overpass-api.de; nothing from a database or lab host. Written by Claude Opus 5.5
(`claude-opus-5-5`).

> **Key takeaways**
>
> 1. **The most NoSidewalk truth by volume** is in Seattle (51,727 labels; 8,635 sides PS calls absent), DC (45,216;
>    4,613), St. Louis (20,293; 3,716) and Chicago (14,985; 4,604). Knox County OH and Mendota IL follow at about 12.5k
>    each. All 49 public servers together hold 248,079 NoSidewalk labels and 42,261 absent sides.
> 2. **Validated truth is thin and concentrated.** Only 11,752 labels (4.7%) have a validation consensus. Oradell NJ
>    alone has 3,961 of them, then Chicago (1,547), Walla Walla (1,077) and Seattle (1,048). Where validators did vote,
>    the rejection rate ranges from 2-4% (Oradell, Walla Walla, Maywood, Newberg) to 20% (Seattle), 34% (Tucson) and
>    40% (Amsterdam). Only 3,641 absent sides carry a validator-confirmed label.
> 3. **Labels by the two expert auditors** (the #209 definition) number 20,904. The most are in DC (6,941), Newberg
>    (2,559), Oradell (2,287), Laurens (1,944) and Columbus (1,836). The API exposes no researcher role, so this is the
>    only expert/crowd split it supports. 90.7% of all NoSidewalk labels come from users flagged high quality.
> 4. **Tags.** "street has no sidewalks" is on 42% of all labels, "other side has a sidewalk" on 13%, "ends abruptly"
>    on 6%, then "shared pedestrian/car space" (3%) and "gravel/dirt road" (3%). DC's 45k labels carry no tags at all,
>    so DC cannot supply "ends abruptly" or one-sided examples. The best sources of "ends abruptly" are Paterson (20%
>    of its labels), Pittsburgh, SPGG, CDMX, Columbus and Chicago (12-17% each).
> 5. **OSM sidewalk tags are dense in Seattle and DC only.** 82% of Seattle's and 87% of DC's open PS faces get a
>    per-side tag call; adding a parallel `footway=sidewalk` within 20 m raises that to 91% and 90%. Elsewhere tags are
>    nearly absent: Teaneck 5% (11% with footways), Rio Linda 5.5%, Mendota 4%, and Laurens 0% (but 25% of its faces
>    have a mapped parallel sidewalk). Most of the dense cities' tags are `separate`, not `yes`/`no`.
> 6. **Seattle, OSM vs SDOT (the #5222 face truth, 34,528 faces):** on the 91% of faces OSM calls, kappa 0.80,
>    absent precision 0.79 and recall 0.86. OSM finds 54% of all SDOT-absent faces with an explicit call, and 92% if an
>    unmapped side is read as absent (precision 0.78). That is better than PS's own crowd face rule against SDOT
>    (`m1`, kappa 0.70, precision 0.69, recall 0.83). **Caveat, unverified:** Seattle's OSM sidewalks are believed to
>    come largely from an import of city sidewalk data (OpenSidewalks), so this agreement may not be independent.
>    Against PS's own verdict (`sidewalkPresence`), OSM's kappa is 0.56 in Seattle and 0.52 in DC.
> 7. **Laurens, dev split only (64 faces, 32 streets):** OSM never calls a side absent, because no Laurens way carries
>    a sidewalk tag. Read as "a mapped parallel sidewalk means present, otherwise absent", it agrees with the #209
>    expert truth at kappa 0.65 (absent precision 0.90, recall 0.86, against a 0.67 absent base rate). The sample is
>    small. The same "unmapped means absent" reading carries **no** signal in Teaneck (kappa 0.08) or Mendota (0.06).
> 8. **Verdict for #220.** OSM can be a **feature, and weak supervision for layer 1, only in Seattle and DC.** In
>    the suburban and rural cities the expectation layer is aimed at, OSM sidewalk tags are too sparse to be either.
>    There, OSM's road attributes (`highway`, `maxspeed`, `lanes`) remain usable for layer 2 P, but its sidewalk tags
>    do not. Laurens' mapped footways are a small, possibly useful exception to check on more streets.

## 1. Method

**Cities.** Every server that `/v3/api/cities` lists as `public` (49). The 16 private servers were not queried.
Every request carried `utm_source=team` and the User-Agent `sidewalk-auto-labeler-census/1.0`. Requests went one at a
time with a 1.5 s pause, and every response is cached gzipped in `census_cache/` (git-ignored) and is never fetched
again.

**Per city** (`labels`):
- `overallStats`: km explorable and km audited (`km_explored_no_overlap`).
- `rawLabels?labelType=NoSidewalk&filetype=csv`: one row per NoSidewalk label. Each one is keyed `<city_id>:<label_id>`,
  and a per-city uniqueness assert runs on that key. From this:
  - `correct` gives validated correct or incorrect;
  - `user_id` in {Jon, Mikey} marks an expert label;
  - `high_quality_user`, `label_source` (no AI NoSidewalk labels exist), `street_side` and `tags` are counted as they
    come.
- `sidewalkPresence?filetype=csv`: PS's per-side verdict (present / absent / unknown) on open streets, plus street
  counts and the audited share (`audit_count > 0`).

The rawLabels count matches `overallStats` in 48 cities. DC is 65 labels short (45,216 vs 45,281), which is not
explained here.

**OSM** (`osm`), for Seattle, Laurens, Rio Linda and three cities picked from the census:
- **dense: Washington, DC**, 98% audited and 45k labels;
- **suburban: Teaneck, NJ**, 99.6% audited and 7.2k labels;
- **rural small town: Mendota, IL**, 99.6% audited, 12.4k labels, and 80% of audited sides absent.

Steps:
- **PS geometry and the way-to-street link** come from `/v3/api/streets?filetype=geojson`, on open streets only.
- **One Overpass query per city**, on the bbox of the PS streets plus 0.0005 degrees. It returns the tags of every
  `highway` way and the geometry of every `highway=footway` or `footway=sidewalk` way (crossings excluded).
  Requests were sequential with a real User-Agent. 429/502/504 and "at capacity" answers were treated as overload,
  with exponential back-off from 30 s and no mirror. A 200 was cached only if it had `elements` and no `remark`.
  overpass-api.de was at capacity all afternoon, and most cities needed several back-offs. One valid DC answer was
  misread as overload, because its data contained the word "capacity". That check was fixed to read only non-JSON
  bodies, and DC was re-queried after a 15-minute pause. Each city's `osm_base` timestamp
  is in `census_osm_coverage.csv`.
- **Per-side tag call:** the street's main OSM way (`osm_way_id`), with sides swapped when `same_direction` is false
  (#201's rule). `sidewalk:<side>` beats `sidewalk:both`, which beats `sidewalk=*`. The values `yes`, `both` and the
  matching `left`/`right` count as present; `no`, `none` and the opposite side count as absent; `separate` is kept
  apart. Bare `sidewalk=yes` is "unsided" (2 streets in Seattle, none elsewhere).
- **Parallel sidewalk:** sample points every 10 m along the street. A point hits if a `footway=sidewalk` segment lies
  within 20 m of it, at least 2 m off the centreline, within 30 degrees of the street's direction, and on that face's
  side. A face has a parallel sidewalk when at least half its samples hit.
- **The explicit OSM call:** present if the tag is present, separate or unsided, or if there is a parallel sidewalk;
  absent if the tag says no; otherwise no call.
- **The implied call:** the explicit call, with "no call" read as absent. That reading is only sound where mappers map
  sidewalks completely.

**Truths.**
- **Seattle SDOT:** #5222's `sp_face.csv.gz`, Planning `origin/main` `a9a81db`, sha256 `3768d98a…6a259`, the same file
  as #201. `truth2` is `none` vs `present`, over the whole city. No score file was read.
- **PS verdict:** `sidewalkPresence`, absent vs present, with unknown excluded.
- **Laurens:** #209's `docs/data/nosidewalk_laurens/faces.csv`. Only rows with `split == dev` are loaded, and only
  `truth` in absent/present. Test rows are dropped when the file is read.
- **Rio Linda:** coverage only. Its truth is the held-out blind audit (#202), so it is **not scored** against OSM.

## 2. NoSidewalk truth per city (22 cities with at least 1,000 labels)

All 49 public cities are in `census_labels.csv`. "Rejected" is incorrect / (correct + incorrect), shown when at
least 50 labels are validated. "Absent sides" is from `sidewalkPresence`, on open streets. "Validated" there means at
least one validator-confirmed label on the side.

| city | NS labels | validated correct | validated incorrect | rejected | expert | users | absent sides | absent sides, validated | absent share of audited sides | open streets | audited street share | km audited |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Seattle, WA | 51,727 | 839 | 209 | 0.20 | 1,017 | 1,243 | 8,635 | 614 | 0.24 | 18,097 | 1.00 | 2,249 |
| Washington, DC | 45,216 | 1 | 0 | – | 6,941 | 487 | 4,613 | 0 | 0.18 | 13,315 | 0.98 | 1,714 |
| St. Louis, MO | 20,293 | 98 | 10 | 0.09 | 107 | 76 | 3,716 | 82 | 0.20 | 12,620 | 0.72 | 1,254 |
| Chicago, IL | 14,985 | 1,325 | 222 | 0.14 | 215 | 803 | 4,604 | 611 | 0.12 | 97,581 | 0.18 | 2,553 |
| Knox County, OH | 12,621 | 277 | 5 | 0.02 | 289 | 26 | 1,392 | 60 | 0.58 | 4,884 | 0.23 | 224 |
| Mendota, IL | 12,412 | 125 | 38 | 0.23 | 920 | 108 | 832 | 74 | 0.80 | 520 | 1.00 | 75 |
| Columbus, OH | 9,373 | 55 | 10 | 0.15 | 1,836 | 214 | 1,476 | 50 | 0.44 | 1,862 | 0.86 | 246 |
| Walla Walla, WA | 8,955 | 1,046 | 31 | 0.03 | 91 | 63 | 1,705 | 387 | 0.48 | 2,726 | 0.65 | 250 |
| Gainesville, FL | 8,311 | 186 | 1 | 0.01 | 125 | 11 | 2,040 | 175 | 0.43 | 3,963 | 0.59 | 323 |
| San Pedro Garza García, MX | 7,470 | 35 | 20 | 0.36 | 117 | 295 | 2,590 | 28 | 0.29 | 4,449 | 0.99 | 522 |
| Teaneck, NJ | 7,226 | 76 | 11 | 0.13 | 915 | 80 | 1,115 | 49 | 0.37 | 1,526 | 1.00 | 195 |
| Newberg, OR | 7,039 | 79 | 2 | 0.02 | 2,559 | 87 | 826 | 57 | 0.37 | 1,173 | 0.95 | 147 |
| Burnaby, BC | 6,921 | 79 | 3 | 0.04 | 248 | 29 | 726 | 51 | 0.34 | 2,033 | 0.53 | 172 |
| Danville, IL | 5,890 | 8 | 0 | – | 3 | 11 | 875 | 8 | 0.49 | 902 | 0.99 | 127 |
| Mexico City, MX | 5,744 | 569 | 52 | 0.08 | 14 | 251 | 2,097 | 328 | 0.16 | 7,304 | 0.91 | 639 |
| Oradell, NJ | 5,696 | 3,818 | 143 | 0.04 | 2,287 | 95 | 404 | 289 | 0.49 | 411 | 1.00 | 57 |
| Amsterdam, NL | 4,006 | 152 | 100 | 0.40 | 93 | 68 | 843 | 74 | 0.13 | 3,629 | 0.89 | 335 |
| Pittsburgh, PA | 3,509 | 10 | 3 | – | 158 | 197 | 1,116 | 9 | 0.41 | 4,352 | 0.26 | 206 |
| Laurens, IA | 2,207 | 86 | 29 | 0.25 | 1,944 | 6 | 223 | 39 | 0.74 | 163 | 0.83 | 18 |
| Maywood, NJ | 1,524 | 394 | 10 | 0.02 | 35 | 19 | 258 | 61 | 0.36 | 356 | 0.99 | 42 |
| Paterson, NJ | 1,523 | 211 | 58 | 0.22 | 0 | 48 | 550 | 174 | 0.08 | 3,625 | 1.00 | 346 |
| Tucson, AZ | 1,216 | 376 | 191 | 0.34 | 335 | 32 | 156 | 91 | 0.25 | 314 | 0.99 | 40 |
| **All 49 public cities** | **248,079** | **10,471** | **1,281** | 0.11 | **20,904** | | **42,261** | **3,641** | | | | |

Rio Linda, for the record: 297 labels (290 expert), 21 absent sides, and 1.6% of its km audited. It is the #202
blind-audit city, and its truth is mostly still to come. Juneau and Evansdale have no NoSidewalk labels. Labels
without a side are rare: 96% of labels have a `street_side`.

**Absent share of audited sides** is a crude density gradient. It is highest in Mendota (0.80), Laurens (0.74),
Virden (0.62), Vancouver WA (0.59) and Knox (0.58), and lowest in Paterson (0.08), Amsterdam (0.13) and Chicago (0.12).
Combined with full audit coverage, Mendota, Laurens, Teaneck, Newberg, Oradell and Danville are the small towns
where "audited, no NoSidewalk label" is a reasonably safe *present*. That is what the layer-2 L model needs.

## 3. Tags

Share of each city's NoSidewalk labels carrying a tag (`census_tag_shares.csv`; one label can carry several):

| city | NS labels | any tag | street has no sidewalks | other side has a sidewalk | ends abruptly | shared ped/car space | gravel/dirt road |
|---|---|---|---|---|---|---|---|
| Seattle | 51,727 | 0.63 | 0.49 | 0.09 | 0.04 | 0.05 | 0.05 |
| Washington, DC | 45,216 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| St. Louis | 20,293 | 0.98 | 0.51 | 0.43 | 0.11 | 0.02 | 0.00 |
| Chicago | 14,985 | 0.70 | 0.41 | 0.19 | 0.12 | 0.04 | 0.03 |
| Knox County | 12,621 | 0.96 | 0.92 | 0.03 | 0.01 | 0.01 | 0.00 |
| Mendota | 12,412 | 0.25 | 0.21 | 0.02 | 0.03 | 0.01 | 0.00 |
| Columbus | 9,373 | 0.86 | 0.65 | 0.14 | 0.13 | 0.02 | 0.01 |
| Walla Walla | 8,955 | 0.97 | 0.71 | 0.21 | 0.09 | 0.05 | 0.02 |
| Gainesville | 8,311 | 0.98 | 0.80 | 0.17 | 0.02 | 0.00 | 0.02 |
| SPGG | 7,470 | 0.78 | 0.39 | 0.14 | 0.17 | 0.04 | 0.17 |
| Teaneck | 7,226 | 0.33 | 0.23 | 0.06 | 0.06 | 0.04 | 0.00 |
| Newberg | 7,039 | 0.74 | 0.45 | 0.26 | 0.07 | 0.00 | 0.00 |
| Burnaby | 6,921 | 0.92 | 0.57 | 0.31 | 0.10 | 0.16 | 0.09 |
| Danville | 5,890 | 0.96 | 0.79 | 0.14 | 0.06 | 0.00 | 0.01 |
| Mexico City | 5,744 | 0.91 | 0.50 | 0.23 | 0.15 | 0.08 | 0.15 |
| Oradell | 5,696 | 0.45 | 0.40 | 0.02 | 0.02 | 0.01 | 0.01 |
| Amsterdam | 4,006 | 0.88 | 0.58 | 0.21 | 0.04 | 0.07 | 0.01 |
| Pittsburgh | 3,509 | 0.82 | 0.48 | 0.18 | 0.17 | 0.05 | 0.03 |
| Laurens | 2,207 | 0.40 | 0.30 | 0.06 | 0.05 | 0.00 | 0.00 |
| Maywood | 1,524 | 0.68 | 0.51 | 0.14 | 0.07 | 0.00 | 0.00 |
| Paterson | 1,523 | 0.68 | 0.19 | 0.25 | 0.20 | 0.11 | 0.06 |
| Tucson | 1,216 | 0.57 | 0.28 | 0.07 | 0.11 | 0.15 | 0.11 |

Totals over all cities: "street has no sidewalks" 104,113; "other side has a sidewalk" 31,508; "ends abruptly" 15,293;
"shared pedestrian/car space" 7,566; "gravel/dirt road" 7,026; everything else under 120 each.

**Untagged is not "no tag applies".** The expert-heavy cities (Laurens 40% tagged, Oradell 45%, Teaneck 33%,
Mendota 25%) tag far less than crowd cities, because an expert placing a point every ~12 m tags one label per street
at most. So tag shares are not comparable across cities as rates. "Ends abruptly" counts in absolute terms: Chicago
about 1,840, St. Louis 2,170, Seattle 2,280, Columbus 1,170, SPGG 1,270, CDMX 860.

## 4. OSM sidewalk-tag coverage

Over open PS faces (`census_osm_coverage.csv`, `census_osm_by_waytype.csv`, `census_osm_tag_mix.csv`):

| city | type | streets | way found | streets with any `sidewalk*` tag | faces with a tag call | faces with parallel `footway=sidewalk` | faces with explicit OSM call | tag: present / absent / separate |
|---|---|---|---|---|---|---|---|---|
| Seattle | dense | 18,097 | 1.00 | 0.83 | 0.82 | 0.79 | **0.91** | 430 / 4,561 / 24,720 |
| Washington, DC | dense | 13,315 | 1.00 | 0.87 | 0.87 | 0.78 | **0.90** | 226 / 3,967 / 19,029 |
| Teaneck | suburban | 1,526 | 1.00 | 0.05 | 0.05 | 0.09 | 0.11 | 11 / 42 / 97 |
| Rio Linda | semi-rural | 473 | 1.00 | 0.06 | 0.06 | 0.03 | 0.06 | 15 / 12 / 25 |
| Mendota | rural town | 520 | 1.00 | 0.04 | 0.04 | 0.03 | 0.04 | 0 / 12 / 30 |
| Laurens | rural town | 163 | 1.00 | 0.00 | 0.00 | 0.25 | 0.25 | 0 / 0 / 0 |

- **The value mix in the dense cities is dominated by `separate`**: Seattle's most common way tag is
  `sidewalk:both=separate` (10,385 streets), DC's likewise (7,755). Explicit `no` comes next, as `sidewalk=no`,
  `sidewalk:both=no` and the one-sided `sidewalk:left=no + sidewalk:right=separate` (Seattle 1,134 streets, DC 2,106).
  Plain `yes`/`both` is rare (under 2% of faces). So in practice OSM presence means "a sidewalk way is drawn", and
  absence means an explicit `no`.
- **By way type**, coverage is lowest on residential streets everywhere: Seattle 78% of residential faces tagged vs
  91-95% of arterials; DC 80% vs 98%. In the sparse cities the few tags are on arterials (Teaneck primary and secondary
  about 33%, residential 0.7%).
- **In Laurens, someone has drawn 38 `footway=sidewalk` ways but tagged no street.** Those footways cover a quarter of
  faces.

## 5. Agreement with truth

`census_osm_agreement.csv`. A 2x2 table on faces where the truth and the OSM call both exist. "absent found" is OSM-absent
calls over **all** truth-absent faces, so a face OSM does not call counts as a miss.

| city | truth | OSM reading | truth faces (absent) | OSM call coverage | TP / FN / FP / TN | kappa | absent precision | absent recall | absent found |
|---|---|---|---|---|---|---|---|---|---|
| Seattle | SDOT `truth2` | explicit | 34,528 (5,953) | 0.91 | 3,203 / 503 / 872 / 26,989 | **0.80** | 0.79 | 0.86 | 0.54 |
| Seattle | SDOT `truth2` | implied | 34,528 (5,953) | 1.00 | 5,450 / 503 / 1,586 / 26,989 | 0.80 | 0.78 | 0.92 | 0.92 |
| Seattle | SDOT `truth2` | tag only | 34,528 (5,953) | 0.83 | 3,203 / 298 / 872 / 24,270 | 0.82 | 0.79 | 0.92 | 0.54 |
| Seattle | SDOT `truth2` | *reference: PS `m1` crowd rule* | 34,528 (5,953) | 1.00 | 4,913 / 1,040 / 2,182 / 26,393 | 0.70 | 0.69 | 0.83 | 0.83 |
| Seattle | PS `sidewalkPresence` | explicit | 36,088 (8,635) | 0.91 | 3,375 / 2,807 / 1,154 / 25,436 | 0.56 | 0.75 | 0.55 | 0.39 |
| Seattle | PS `sidewalkPresence` | implied | 36,088 (8,635) | 1.00 | 5,828 / 2,807 / 2,017 / 25,436 | 0.62 | 0.74 | 0.68 | 0.67 |
| DC | PS `sidewalkPresence` | explicit | 26,270 (4,613) | 0.90 | 2,299 / 1,504 / 1,610 / 18,357 | 0.52 | 0.59 | 0.60 | 0.50 |
| DC | PS `sidewalkPresence` | implied | 26,270 (4,613) | 1.00 | 3,109 / 1,504 / 3,300 / 18,357 | 0.45 | 0.49 | 0.67 | 0.67 |
| Teaneck | PS `sidewalkPresence` | explicit | 3,040 (1,115) | 0.11 | 26 / 37 / 15 / 256 | 0.41 | 0.63 | 0.41 | 0.02 |
| Teaneck | PS `sidewalkPresence` | implied | 3,040 (1,115) | 1.00 | 1,078 / 37 / 1,669 / 256 | 0.08 | 0.39 | 0.97 | 0.97 |
| Mendota | PS `sidewalkPresence` | explicit | 1,036 (832) | 0.04 | 11 / 17 / 1 / 13 | 0.25 | 0.92 | 0.39 | 0.01 |
| Mendota | PS `sidewalkPresence` | implied | 1,036 (832) | 1.00 | 815 / 17 / 191 / 13 | 0.06 | 0.81 | 0.98 | 0.98 |
| **Laurens** | #209 expert, **dev split** | explicit | 64 (43) | 0.36 | 0 / 6 / 0 / 17 | 0.00 | – | 0.00 | 0.00 |
| **Laurens** | #209 expert, **dev split** | implied | 64 (43) | 1.00 | 37 / 6 / 4 / 17 | **0.65** | 0.90 | 0.86 | 0.86 |

How to read it:
- **Seattle SDOT agreement is high, and probably not independent.** If Seattle's OSM sidewalks came from a city-data
  import (believed, not checked here), then OSM vs SDOT partly measures that import. Half of the SDOT-absent faces OSM calls present
  are `separate`-tagged (252 of 503 FN); most of the rest are called present from a drawn footway alone. For #220 the practical point is that, in Seattle,
  OSM is about as good a silver truth as SDOT, and **better than PS's crowd face rule.**
- **Against PS's own verdict, OSM agrees less than against SDOT** in Seattle (kappa 0.56 vs 0.80). Part of the
  difference is PS-side noise: the PS crowd rule itself reaches only kappa 0.70 against SDOT. In DC, with no SDOT-like
  inventory checked, 0.52 is the only number.
- **"Unmapped means absent" is only meaningful where sidewalks are mapped at all.** In Teaneck and Mendota it
  reproduces the base rate (kappa under 0.1). In Laurens, where the mapper drew the town's sidewalks as footways, it
  works (0.65), but on 64 faces. The other Laurens sides, including the test split, were not used. The 6 Laurens FN
  are absent faces with a drawn footway alongside. Partial sides are the likely cause, the same failure as #209, and
  not checked here.

## 6. What this means for #220

- **Truth for a trained layer-1 detector (arm D):** volume is in Seattle, DC, St. Louis and Chicago, and validated
  labels are in Oradell, Chicago, Walla Walla and Seattle. DC's 45k labels are almost entirely unvalidated (1 validated label)
  and untagged. Expert labels (20.9k) are spread over DC, Newberg, Oradell, Laurens and Columbus. They are the
  cleanest per-12-m point supervision, and their cities are the obvious pano-grouped hold-outs.
- **"Ends abruptly" truth** (the transition profile) is about 15k labels, concentrated in Seattle, St. Louis, Chicago,
  SPGG, Columbus and CDMX. It is enough to evaluate a transition detector, and to train one with care.
- **Layer-2 L (where experts label NoSidewalk):** the fully audited small towns (Mendota, Laurens, Teaneck, Newberg,
  Oradell, Danville) make "audited without a label" a usable present.
- **OSM sidewalk tags:**
  - In Seattle and DC they can serve as a layer-1 feature and as weak supervision, at about 0.75-0.79 absent
    precision.
  - Elsewhere they cannot. Rural expectation (layer 2 P) has to come from OSM road attributes and context, not from
    OSM's sidewalk tags.
  - Mapped footways can stand in for tags where a local mapper drew them (Laurens). That would need a check on more
    streets before anyone relies on it.

## 7. Not done here, and caveats

- **Sidewalk inventories:** which cities publish an inventory, and its format, date and licence (issue item 1's last
  sentence), are not covered here. They are in `literature-and-inventories.md` if that file covers them.
- **The OSM side mapping uses the street's main OSM way only.** A street built from several ways takes the main
  way's tags for its whole length.
- **The parallel-footway test has fixed thresholds** (20 m, 30 degrees, 2 m, half of the samples), chosen before
  looking at any result and not tuned. Untagged `highway=footway` ways are counted only in the separate
  `face_parallel_any_footway_share` column. They add about 2 points of coverage at most.
- **"Expert" means Jon or Mikey by `user_id`,** the #209 rule. Other researchers' labels count as crowd.
- **`sidewalkPresence` is rebuilt nightly.** Counts are as of 2026-12-11 and will drift.

## Where each number lives

| Number(s) | File | Produced by |
|---|---|---|
| Per-city label, validation, expert, absent-side, street and km counts (sections 2 and 6) | `census_labels.csv` | `labels` |
| Tag counts per city, long format | `census_tags.csv` | `labels` |
| Tag shares per city (section 3) | `census_tag_shares.csv` | `report` |
| OSM coverage per city (section 4) | `census_osm_coverage.csv` | `osm` |
| OSM coverage by way type | `census_osm_by_waytype.csv` | `osm` |
| OSM sidewalk tag value mix (top 12 per city) | `census_osm_tag_mix.csv` | `osm` |
| Agreement tables (section 5) | `census_osm_agreement.csv` | `osm` |
| Overpass bbox, element counts and OSM base timestamps | `census_osm_meta.json` | `osm` |
| All the tables above, regenerated as markdown | `census_tables.md` | `report` |
| Per-face OSM and truth table, per city (git-ignored) | `census_cache/faces_<city>.csv.gz` | `osm` |
| Raw API and Overpass responses, with URL, status and sha256 (git-ignored) | `census_cache/ps/`, `census_cache/osm/`, `*.meta.json` | `labels`, `osm` |

Reproduce:

```bash
python scripts/nosidewalk_census.py labels           # 49 public cities; cached after the first run
git -C ../Planning show origin/main:reference/sidewalk-presence-sdot-study/results/sp_face.csv.gz \
    > docs/nosidewalk-phase0/census_cache/sp_face.csv.gz
python scripts/nosidewalk_census.py osm \
    --cities laurens-ia,rio-linda-ca,mendota-il,teaneck-nj,seattle-wa,washington-dc \
    --sp-face docs/nosidewalk-phase0/census_cache/sp_face.csv.gz
python scripts/nosidewalk_census.py report
```
