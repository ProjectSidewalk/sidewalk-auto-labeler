# Layer 2 pilot on Laurens, IA: is a sidewalk expected here? (P policy vs L learned, dev streets only)

Issue [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220), Phase 0 item 3.
Code: `scripts/nosidewalk_expectation.py`. Small data: `docs/nosidewalk-phase0/expectation/`.

Written by Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-11. Nothing from the #209 test split was read.

> **Key takeaways** (Laurens dev streets plus non-study streets; numbers from `expectation/results.json`)
>
> 1. **Group (b) barely exists on dev, and it is not mostly low-expectation roads.** At the Seattle tau only
>    **2** dev faces score "absent" without a sided expert label (`laurens:12:right`, an unknown face, and
>    `laurens:82:left`); **1 of 2** is low-expectation by P. At #209's dev-refit taus the estimate grows to 9
>    faces, **4 of 9 (44%)** low-expectation, against **18 of 43 (42%)** of the dev sides experts *did* label.
>    No sign that experts skip low-expectation sides (`q1_group_a_vs_b_dev`).
> 2. **Experts labelled NoSidewalk on low-expectation streets as readily as on high ones.** On dev, P calls 12
>    streets "not expected"; experts labelled **10** of them. Outside the study, 11 of the 13 streets where an
>    expert placed NoSidewalk labels are P "not expected". Laurens experts label every missing sidewalk in town.
> 3. **P does not explain expert labelling; if anything it runs backwards.** Street AUC (higher P = labelled):
>    **0.45 [0.29, 0.62]** on the 48 training streets, **0.32 [0.05, 0.62]** on the 33 dev streets. Expected
>    streets (Main Street, 3rd Street, near the school) are where Laurens built its sidewalks.
> 4. **L "explains" labelling well, but as a presence prior, not as expectation.** Leave-one-street-out AUC
>    **0.91 [0.81, 0.98]** (48 streets), **0.90 [0.77, 0.99]** on dev; on dev faces (absent vs present) **0.81
>    [0.65, 0.93]**, close to the #201 arm's overall 0.82 to 0.84. It learned "far from the shops and amenities =
>    no sidewalk": the edge of town. That is a layer-1 prior, not a need signal.
> 5. **P as written is crippled by OSM in Laurens**: 45 buildings and no residential landuse are mapped, so 131 of
>    164 streets have zero buildings within 100 m and the density term calls them "not expected" (East Main Street
>    `laurens:18` included). With the density term replaced by the FHWA middle row (P_alt, post hoc), every PS
>    street in Laurens is "expected" (all sit inside the city limits), which matches the expert behaviour in (2).
> 6. **Verdict for Laurens: layer 2 adds nothing here, as P, L or a gate.** Laurens' PS network is the town
>    itself (no motorway, trunk, `foot=no` or `sidewalk=separate`), so the cases a gate is for do not occur. Keep
>    P's zero rule as a cheap pre-filter for cities that have them; treat L as a presence prior for the joint
>    model (variant 4); test the gate where PS streets include rural roads (Rio Linda, or a city with highways).
>
> Coordinator's candidates (dev streets 18, 30, 82, both faces present, several low Mapillary views): see 4.4.
> Only `laurens:82:left` scores absent at the face level (Mapillary 0, GSV 0.29). 30 and 82 are P "expected"
> (built-up tertiaries), 18 is P "not expected" only because OSM maps no buildings there.

## Rule as written first

**Written 2026-12-11T18:15Z (UTC), before the Overpass query was made, before any OSM feature was computed and
before any expectation score was compared with any label or arm score.** Not edited afterwards; anything learned
later goes in "Amendments".

### Features (one row per Project Sidewalk street edge, all 164 Laurens streets; none of them is truth)

The street is joined to OSM through its own `osm_way_id` (from the PS streets GeoJSON), so there is no geometric
matching. One Overpass bbox query for the Laurens street bbox plus about 1.5 km.

- `highway`, `maxspeed_mph` (OSM `maxspeed`, else PS `max_speed`, else missing), `lanes`, `foot`, and the
  sidewalk tags (`sidewalk`, `sidewalk:both|left|right`).
- `bldg_per_acre`: OSM buildings (centre point) within 100 m of the street line, over the area of the 100 m buffer
  in acres. A stand-in for dwelling units per acre (sheds and garages inflate it).
- `d_school_m`: distance from the street line to the nearest `amenity=school|kindergarten|college`.
- `d_shop_m`: to the nearest `shop=*`.
- `d_amenity_m`: to the nearest destination: `amenity` in place_of_worship, library, post_office, townhall,
  community_centre, restaurant, cafe, fast_food, bar, pub, bank, pharmacy, clinic, doctors, dentist, hospital,
  social_facility, fuel, marketplace, theatre, cinema, fire_station, police; or `leisure` in park, playground,
  sports_centre, swimming_pool.
- `built_up`: the street midpoint is inside the `admin_level=8` boundary (city limits) **and** either inside an OSM
  `landuse` polygon in residential, commercial, retail, industrial, institutional, education, or `bldg_per_acre`
  is at least 1. If Overpass returns no city-limits relation, that term is dropped and the fact recorded.

### P, the policy rule

The base levels follow the FHWA table "Recommended Guidelines/Priorities for Sidewalks and Walkways" (also in
ITE practice): arterials and collectors in urban areas get sidewalks on both sides; local residential streets
get both sides above 4 dwelling units per acre, at least one side at 1 to 4, and shoulders below 1; rural
highways get shoulders.

0. **Zero:** `highway` motorway or trunk (or their links), or `foot=no`, or a sidewalk tag of `separate`
   (the sidewalk is mapped as its own way, so no NoSidewalk label belongs on the road).
1. **Base:**
   - `highway` primary, secondary or tertiary (and links): 1.0 if `built_up`, else 0.3.
   - anything else (residential, unclassified, living_street ...): `bldg_per_acre` >= 4 -> 1.0; 1 to 4 -> 0.67;
     above 0 and below 1 -> 0.33; 0 -> 0.1.
2. **Raise:** a destination (shop or destination amenity) within 100 m, or a school within 400 m (a quarter mile,
   Safe Routes to School practice): P = max(P, 0.85). `lanes` >= 4 and `built_up`: P = 1.0.
3. **Lower:** `maxspeed_mph` >= 45 and not `built_up`: P = min(P, 0.3).
4. Step 0 overrides everything.

**Call:** "not expected" when P < 0.5, else "expected".

### L, the learned model (specified with P)

L2-penalised logistic regression (penalty 1.0 on standardised features, intercept unpenalised), features:
is-arterial (primary/secondary/tertiary), log1p(bldg_per_acre), log(d_school_m), log(d_shop_m), log(d_amenity_m)
(distances capped at 3 km), built_up, maxspeed >= 45 mph, lanes >= 3, foot=no, any sidewalk tag. Outcome: the
audited street carries at least one expert NoSidewalk label (Jon or Mikey, by the snapshot cutoff
2026-12-09T04:20Z, sided or sideless). Training streets: the 33 dev study streets plus every non-study street with a
completed audit task by the cutoff (any user). Predictions are leave-one-street-out.

### Questions and expected directions (stated now)

- **Q1 (the issue's question).** On dev, among sides with no sidewalk, are the unlabelled ones (group b, estimated
  as dev faces whose #201 score is at or below the Seattle tau but whose truth is present or unknown) mostly
  low-expectation roads? Expected: yes, if experts skip low-need roads; then P(b) < P(a), AUC(a vs b) > 0.5.
- **Q2.** Does P or L explain whether an audited street carries an expert NoSidewalk label? Expected: weakly at
  best. Within audited streets "labelled" mostly means "has no sidewalk", so a good expectation score may rank
  *opposite* to labelling (expected streets are where sidewalks got built). AUC is reported with "higher P means
  labelled" orientation, so a value below 0.5 is that reversal.
- CIs: 2,000 street bootstrap reps, seed 20261211, central 95%.
- **Test split:** never read. Labels on test-split streets are dropped when the snapshot is loaded, and no test
  row of `face_scores.csv` or of the truth columns of `faces.csv` is used.

## Amendments (after the rule was written)

- **A1, 2026-12-11T18:20Z, city limits.** The one query used `out tags geom`, which drops relation members, so
  the `admin_level=8` relation (Laurens, returned) arrived with its bounds only. Rather than make a second
  query, the bounds box stands in for the city limits. Every one of the 164 streets falls inside it, so
  `built_up` reduces to "residential/commercial landuse or at least 1 building per acre". The rule is otherwise
  applied as written. Landuse relations had the same problem; Laurens' landuse in OSM is 3 ways (retail,
  industrial), so nothing is lost.
- **A2, 2026-12-11T18:25Z, P_alt (exploratory).** After seeing the feature counts (before any AUC): OSM maps 45
  buildings, 1 shop, 1 school and 13 destination amenities in the Laurens bbox, and no residential landuse. Only
  9 of 164 streets come out `built_up`. P_alt replaces the density term with the FHWA middle row (local street
  0.67, arterial inside city limits 1.0) and keeps every other step. It is reported beside P, never instead of it.

## Data and populations

- **Features:** all 164 PS streets (`expectation/street_features.csv`), from one Overpass query at
  2026-12-11T18:16:01Z (HTTP 200 on the first attempt, 295 elements, no `remark`; cached in
  `expectation/overpass_laurens.json.gz` with the query text). Every street joined to its OSM way by id. No
  Laurens way carries `sidewalk*`, `lanes` or `foot`; 6 carry `maxspeed` (35 mph); `highway` matches PS's way type.
- **Labels:** the snapshot's rawLabels CSV at the cutoff, with every label on a test-split street dropped on
  read. Expert NoSidewalk labels on non-study streets: 88 (equals #209's `expert_ns_on_streets_outside_study`);
  crowd NoSidewalk labels there: 197. Label references are `laurens:<label_id>`.
- **L training streets (48):** the 33 dev streets (25 with an expert label) and the 15 non-study streets with a
  completed audit task by anyone (2 with an expert label: `laurens:124`, `laurens:153`). 13 of those 15 were
  completed by non-experts only, so "no expert label" there mostly means no expert looked. A dev-only L is the
  sensitivity.
- **Group (a):** dev faces with truth `absent` (43). **Group (b), estimated:** dev faces with truth `present` or
  `unknown` whose #201 face score (q75) is at or below the Seattle tau, per source and for either source; as a
  sensitivity, at #209's dev-refit taus (Mapillary 0.0725, GSV 0.1179, `metrics.json` `frozen_taus`).

## Results

### 4.1 Q1: group (a) vs group (b) on dev

| Group (b) definition | n (b) | (b) P "not expected" | (a) P "not expected" | AUC P (a vs b) | AUC L (a vs b) |
|---|---|---|---|---|---|
| Mapillary <= Seattle tau | 2 (`laurens:12:right`, `laurens:82:left`) | 1 of 2 | 18 of 43 | 0.32 | 0.84 |
| GSV <= Seattle tau | 1 (`laurens:12:right`) | 1 of 1 | 18 of 43 | 0.62 | 0.76 |
| either source <= Seattle tau | 2 (same as Mapillary) | 1 of 2 | 18 of 43 | 0.32 | 0.84 |
| Mapillary <= dev-refit tau | 4 (+ `46:left`, `109:left`) | 1 of 4 | | | |
| GSV <= dev-refit tau | 7 (`12:right`, `18:left`, `46:left`, `67:left`, `98:right`, `129:right`, `131:right`) | 4 of 7 | | | |
| union of the two refit rows | 9 | 4 of 9 (44%) | 18 of 43 (42%) | | |

With one or two faces in (b), the AUCs and their bootstrap CIs (in `results.json`) are not informative; they are
listed only because the question asked for them. The answer to "what share of no-sidewalk-but-unlabelled dev
sides are low-expectation roads" is **1 of 2 at the Seattle tau, 4 of 9 at the dev-refit taus**, the same share
as among labelled absent sides. And many of these (b) faces may simply have a sidewalk the arm missed
(`laurens:82:left` scores 0 on Mapillary but 0.29 on GSV).

### 4.2 Q2: does P or L explain whether an audited street carries an expert NoSidewalk label?

Street-level AUC, higher score = labelled, 95% street bootstrap CI (2,000 reps, seed 20261211):

| Population | n labelled / unlabelled | P | P_alt | L (LOO) |
|---|---|---|---|---|
| Training streets (dev + non-study completed) | 27 / 21 | 0.45 [0.29, 0.62] | 0.32 [0.17, 0.49] | 0.91 [0.81, 0.98] |
| Dev streets | 25 / 8 | 0.32 [0.05, 0.62] | 0.29 [0.06, 0.57] | 0.90 [0.77, 0.99]; dev-only fit 0.90 [0.76, 1.00] |
| Non-study completed streets | 2 / 13 | 0.35 | 0.65 | 0.81 (n too small) |

Dev faces, absent vs present (43 / 21): P 0.34 [0.14, 0.58], P_alt 0.34 [0.15, 0.55], L 0.81 [0.65, 0.93].

L's full-fit coefficients (standardised): distance to the nearest destination amenity +1.25 and to the shop +1.17
(farther = labelled), distance to the school -1.32, arterial -0.55, everything else near 0. On dev, "carries an
expert label" is the same thing as "has a side with no sidewalk" (experts audited these streets completely), so L
is predicting absence from the town's geography.

### 4.3 Confusion of P against expert labelling

| | expert labelled | not labelled |
|---|---|---|
| **Training streets (48)**: P not expected | 12 | 8 |
| P expected | 15 | 13 |
| **Dev only (33)**: P not expected | 10 | 2 |
| P expected | 15 | 6 |

All 54 non-study streets (descriptive, any audit status):

| | n | expert labelled | any user labelled |
|---|---|---|---|
| P not expected | 34 | 11 | 18 |
| P expected | 20 | 2 | 10 |
| by audit status: expert complete / expert started / non-expert complete / non-expert started / unaudited | 1 / 4 / 14 / 32 / 3 | 1 / 2 / 1 / 9 / 0 | 1 / 2 / 13 / 11 / 1 |

Experts placed NoSidewalk labels on 13 non-study streets, 11 of them P "not expected" (88 labels). Non-experts
completed 14 streets that experts mostly never audited; the crowd labelled 13 of them.

**P "not expected", but experts labelled** (21 streets; selected, all in `results.json`):

| Street | Class | Why P is low | Expert labels | Link |
|---|---|---|---|---|
| `laurens:45` North 1st Street (dev) | residential | 0 OSM buildings | 61 | [explore](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=45) |
| `laurens:7` 440th Street (dev) | tertiary | rural arterial (not built-up) | 42 | [explore](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=7) |
| `laurens:122` East Section Line Road (dev) | tertiary | rural arterial | 21 | [explore](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=122) |
| `laurens:105` Walnut Street (non-study) | tertiary | rural arterial (0.83 bldg/acre) | 20 | [explore](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=105) |
| `laurens:58` South East Street (non-study) | residential | 0 OSM buildings | 18 | [explore](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=58) |
| `laurens:73` Charles Street (dev) | residential | 0 OSM buildings | 15 | [explore](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=73) |
| `laurens:160` East Olive Street (dev) | residential | 0 OSM buildings | 13 | [explore](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=160) |

**P "expected", but no expert label on a completed street** (13 streets):

| Street | Class | Why P is high | Labels | Link |
|---|---|---|---|---|
| `laurens:30`, `laurens:33` West Main Street (dev) | tertiary | built-up arterial | none (sidewalks both sides) | [30](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=30), [33](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=33) |
| `laurens:82` North 3rd, `laurens:89` South 3rd (dev) | tertiary | built-up arterial | none | [82](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=82), [89](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=89) |
| `laurens:129`, `laurens:131` West Section Line Road (dev) | tertiary | destination within 100 m | none | [129](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=129), [131](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=131) |
| `laurens:22`, `laurens:24`, `laurens:25` State Highway 10 (non-study, non-expert complete) | primary | destination within 100 m | crowd 20 / 2 / 0 | [22](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=22) |
| `laurens:83` West Veterans Road (non-study, non-expert complete) | tertiary | destination within 100 m | crowd 40 | [83](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=83) |

On dev these are streets with sidewalks, which is the reversal in 4.2. On the non-study streets the missing expert
label means no expert audited them; the crowd did label several (West Veterans Road 40, Highway 10 20).

Links open Project Sidewalk's Explore view on that street (`/explore?streetEdgeId=<id>`; it starts an audit
session for whoever is signed in).

### 4.4 The coordinator's candidates: dev streets 18, 30 and 82

Both faces of each are `present` by truth, and the rig check (`rig_check/rig_check_views.csv`) found several
Mapillary views at or below the Seattle tau.

| Street | OSM class, context | P (reason) | P_alt | L | Face scores Mapillary / GSV (q75) | Low Mapillary views |
|---|---|---|---|---|---|---|
| `laurens:18` East Main Street | residential; 0 OSM buildings within 100 m; destination 131 m, school 763 m | 0.10 not expected (0 bldg/acre) | 0.67 | 0.77 | left 0.148 / 0.112; right 0.107 / 0.180 | 2 of 5 per face |
| `laurens:30` West Main Street | tertiary; built-up (1.9 bldg/acre), destination 31 m | 1.00 expected | 1.00 | 0.07 | left 0.217 / 0.289; right 0.238 / 0.238 | 1 of 5 per face |
| `laurens:82` North 3rd Street | tertiary; built-up (1.8 bldg/acre), destination 22 m, school 402 m | 1.00 expected | 1.00 | 0.30 | left **0.000** / 0.291; right 0.202 / 0.294 | left 4 of 5, right 2 of 5 |

Only `laurens:82:left` is called absent at the face level, and only on Mapillary; GSV scores the same face 0.29,
well above tau. Read with the rig check, these look like **arm misses on streets that have sidewalks** (views
of the rig or of the road), not group (b). Both P and L agree for 30 and 82: high expectation (P), low chance of
a NoSidewalk label (L). On 18 they split: P is low only because OSM has no buildings on East Main Street, and L
(edge of the commercial core) is high, yet experts saw sidewalks. [18](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=18),
[30](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=30),
[82](https://sidewalk-laurens.cs.washington.edu/explore?streetEdgeId=82).

## What this means for layer 2

- **P (policy):** on a town network, the FHWA rule says sidewalks are expected nearly everywhere (P_alt: all 164
  streets), so it cannot separate labelled from unlabelled sides, and experts in Laurens behave the same way. Its
  zero rule (motorway, trunk, `foot=no`, `sidewalk=separate`) is still the defensible pre-filter, but it fires on
  no Laurens street. Its density term needs building footprints from outside OSM (for example, Microsoft or
  Overture footprints) in small US towns.
- **L (learned):** strong against our truth, but what it learns is where sidewalks are *absent*. Use it as a prior
  in the joint model (variant 4) against the layer-1 score, judged at matched false alarms; do not call it
  expectation.
- **Hybrid gate (variants 1 and 2):** untestable on Laurens. It needs a city whose PS streets include roads where
  nobody expects a sidewalk and experts left them unlabelled.

## Caveats

- **Small n.** 33 dev streets, 48 training streets, 2 group-(b) faces at the Seattle tau. Every CI is wide, and
  the Q1 AUCs are not interpretable.
- **Dev only.** Nothing was read from the 77 test streets. The non-study streets are not a random sample; they
  are the ones experts had not completed by the cutoff, and 13 of the 15 completed ones were audited by
  non-experts.
- **Group (b) is estimated** from an arm whose dev specificity is near 1, so it is small by construction, and some
  of its members are arm errors on sidewalked streets (4.4).
- **Labelling = absence inside the study.** On expert-complete streets "unlabelled" means "present", so any
  street-level AUC against labelling measures presence, not labelling norms. The only place the two differ is
  group (b) and the non-study streets.
- **OSM in Laurens is sparse** (A2), and the city-limits test is a bounding box (A1). P as written is a test of
  OSM coverage as much as of the rule.
- **The PS network is the town.** No Laurens street is a motorway, trunk or footway-excluded road; findings do not
  transfer to cities whose PS network reaches rural roads.
- L's LOO AUC is from a 10-feature model on 48 streets with a fixed penalty (not tuned).

## Replication

```bash
python scripts/nosidewalk_expectation.py fetch-osm   # refuses to re-query while the cache exists
python scripts/nosidewalk_expectation.py features
python scripts/nosidewalk_expectation.py score
```

Python 3.12 with numpy and scipy (optimiser), shapely; `requests` for the one query. Deterministic given the
cache (LOO, seeded bootstrap).

## Where each number lives

All under `docs/nosidewalk-phase0/expectation/`.

| Number | File and key |
|---|---|
| Overpass answer, query text, fetch time | `overpass_laurens.json.gz` (`_query`) |
| OSM counts (buildings, schools, tags), P counts on all streets | `features_summary.json` |
| Per-street features, P, P_alt (all 164 streets, no truth) | `street_features.csv` |
| Per-street P, L, labels (dev and non-study streets only) | `streets_dev_and_nonstudy.csv` |
| Per-face scores, P, L (dev faces only) | `dev_faces.csv` |
| Q1 group (b) counts, faces, shares, AUCs | `results.json` `q1_group_a_vs_b_dev` |
| Q2 street AUCs with CIs | `results.json` `q2_street_labelled` |
| Dev face AUCs (absent vs present) | `results.json` `dev_face_auc_absent_vs_present` |
| P confusion | `results.json` `confusion_P_vs_expert_label_train`, `_dev` |
| Non-study descriptive | `results.json` `non_study_descriptive` |
| Examples (both directions) | `results.json` `examples_P_not_expected_but_expert_labelled`, `examples_P_expected_but_unlabelled_completed` |
| Streets 18, 30, 82 | `results.json` `rig_check_candidates` |
| L coefficients | `results.json` `L_coef_full_fit` |
