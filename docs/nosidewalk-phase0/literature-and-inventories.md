# Where a sidewalk is expected has a citable rule; whether one is present has no shared benchmark

Phase 0 item 4, plus the inventory half of item 1, of [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220). Web research done 2026-12-11; nothing was downloaded beyond metadata and summary statistics, and no account was used.

> **Key takeaways**
>
> 1. **The best defensible definition of "a sidewalk is expected here" is FHWA's PEDSAFE Table 1**, "Recommended Guidelines for New Sidewalk/Walkway Installation": a lookup on roadway class, land use, dwelling units per acre and ADT ([PEDSAFE](https://mail.walkinginfo.org/pedsafe/moreinfo_sidewalks/) [F]). Checked verbatim on 2026-12-12 ([fhwa-pedsafe-verification.md](fhwa-pedsafe-verification.md)); note that it is written for **new** installation. Sidewalks are **required on both sides** of all commercial urban streets, urban arterials and collectors in residential areas, suburban highways at 1-4 du/acre and local streets above 4 du/acre. **Shoulders, not sidewalks, are the recommendation** on rural highways under 2,000 ADT. On top of that table sit the three exceptions in FHWA's 2000 policy: pedestrians **prohibited by law**, cost **excessively disproportionate** to need, and **sparsity of population** ([FHWA](https://www.fhwa.dot.gov/environment/bicycle_pedestrian/guidance/design.cfm) [F]). Freeways are the canonical exception ([Smart Growth America](https://www.smartgrowthamerica.org/complete-streets-element-4/) [F]).
> 2. **PROWAG (the 2023 final rule) does not say where sidewalks must exist.** It governs how a pedestrian facility is built "where provided" (R203.1) and when it is newly built or altered (R201.1, R202) ([Access Board](https://www.access-board.gov/prowag/scoping.html) [F]). Citing PROWAG for expectation would be wrong.
> 3. **Layer 2's policy arm (P) can be a lookup, not invented weights.** The table's two tiers ("required" and "preferred") and its rural rows give three citable levels: expected, preferred, and shoulder-only. Prohibited-by-law gives a fourth: excluded. Inputs: OSM `highway`, `foot`, an ADT or lane proxy, and building or address density as a stand-in for du/acre.
> 4. **No published system scores per-block-face presence with partial sides.** Prior street-view work is per image ([Hamim 2024](https://ideas.repec.org/a/sae/envirb/v51y2024i4p823-838.html) [S]) or per street side by majority vote ([Kang 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8126193/) [F]). Aerial work scores polygons and networks ([Tile2Net](https://www.evl.uic.edu/documents/ceus_mappingthewalk_miranda.pdf) [P]). Our along-side profile with ends ("ends abruptly") is a new unit, and no public benchmark exists for it.
> 5. **OSM silence is not absence.** Where OSM shows a sidewalk it is almost always right: PPV 99.2%. It finds only 30.2% of real sidewalks, though ([Nichols 2026, Maryland](https://www.cdc.gov/pcd/issues/2026/26_0255.htm) [F]), and most of 54 US cities tag under 20% of roads ([Omar 2022](https://ar5iv.labs.arxiv.org/html/2210.02350) [F]). Explicit `sidewalk=no` is the single most common `sidewalk=*` value worldwide, at 1,946,787 ways ([taginfo](https://taginfo.openstreetmap.org/keys/sidewalk#values) [P]). So only explicit tags can serve as weak supervision.
> 6. **Only three public inventories found encode absence explicitly.** These are Seattle SDOT, with `SURFTYPE=UIMPRV` on 23.8% of side-lines and a partial-side flag; Central Ohio/Columbus, with `STATUS=X` "None", `WP` "Worn Path" and `TYPE=Missing Sidewalk`, released CC0; and CMAP northeastern Illinois, with a per-segment 0/1/2 sides code. DC, NYC, Portland, Denver, Bellevue and Newberg are presence-only geometry, so absence has to be inferred from the lack of a nearby feature (all [P], table D).
> 7. **No public sidewalk inventory was found for Rio Linda (Sacramento County), Laurens IA or Oradell NJ.** Held-out truth there has to be our own audits, as [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220) already plans.

**Evidence tags used throughout.** **[P]** was read on the primary source: paper text, a taxonomy or schema file, a live REST endpoint, or a hub API on 2026-12-11. **[F]** was read through a fetch tool that returns a small-model summary, so table values were reported rather than seen; paper values whose note does not say how they were read are also tagged [F], to be conservative. **[T]** is a third-party summary. **[S]** is a search-result snippet, with the page never opened. Spot-check anything not tagged [P] before it goes in a paper.

**Scope of these negatives.** General web search in English, ArcGIS Online's search API (Feature and Map Services only), the OSM wiki and taginfo, data.gov, WPRDC's CKAN API and Chicago's Socrata API. Google Scholar, Semantic Scholar, TRB's TRID, ACM DL and IEEE Xplore were not searched directly. This was not a systematic review, and a county portal outside ArcGIS Online could hold an inventory missed here.

## A. Sidewalk-presence inference: published systems

The task units differ, so **no two numbers below are comparable**, and none is comparable to [#201](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/201)'s per-side AUC.

| Work | Input | Unit scored | Reported, as stated | Partial sides? | Evidence |
|---|---|---|---|---|---|
| [Kang, Lee & Zou 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8126193/), *Sensors* 21(9):3300 | GSV, left and right views at street azimuth ±90° | Image segment, then image, then **street side** (side = sidewalk if ≥ half its images are) | Image: 87% accuracy (7% FN, 6% FP). Street side: 95-99%, depending on length and assumed error. No P/R | Implicit only: samples every 30 ft "because most streets have curb cuts or partial sidewalks", then a majority vote | [F] |
| [Hamim, Kancharla & Ukkusuri 2024](https://ideas.repec.org/a/sae/envirb/v51y2024i4p823-838.html), *EPB* 51(4) | GSV, Dhaka; HRNet+OCR fine-tuned on ~2,500 local images | Image-level presence, then neighbourhood maps | Beats EfficientNet at image level; numbers not obtained | Not described | [S] |
| [Ning et al. 2022](https://ideas.repec.org/a/sae/envirb/v49y2022i1p7-22.html), *EPB* 49(1) | Aerial segmentation, with GSV used to restore occluded runs | Sidewalk network | P and R about 0.9 over four US counties. GSV links 20% of dangles | No | [S] |
| [Tile2Net (Hosseini et al. 2023)](https://www.evl.uic.edu/documents/ceus_mappingthewalk_miranda.pdf), *CEUS* 101:101950 | Orthorectified aerial imagery, 4-class segmentation | Pixel, polygon, network centerline | Test set: sidewalk IoU 82.67, P 0.90, R 0.92. Polygons detected: Cambridge 98.92%, Boston 98.72%, DC 84.40%, NYC 98.25%. Network, sidewalk centroids within 4 m: Cambridge 94.56%, Boston 90.78%; DC vs OSM 76.90% | No. The authors warn that automatic gap-filling under trees risks "creating pedestrian segments where they are not visible" | [P] (PDF text) |
| Tile2Net in this repo, [#104](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/104) | Paterson and Bend aerials | Ramps vs polygons | NEGATIVE as a filter; polygons fit where they exist ([docs/aerial-sidewalk-study.md](../aerial-sidewalk-study.md)) | n/a | internal |
| [Hosseini et al. 2022, Crowd+AI](https://ar5iv.labs.arxiv.org/html/2206.13677), CVPR AVA workshop | Aerial network plus street-level attributes | Network segments | DC: 83.1% matched against OSM, because DC publishes no sidewalk topology | No | [S] |
| [MassDOT mobile LiDAR 2019](https://rosap.ntl.bts.gov/view/dot/61618) | Mobile LiDAR, State Route 9, 85+ miles | Sidewalk and curb-ramp inventory | 7.0 min/mile for sidewalks; no accuracy figure found | Not described | [S] |
| [Jang & Kim 2024](https://vtechworks.lib.vt.edu/items/bb66089d-2443-4fa5-884b-37a562e2452d), *Prof. Geographer* | ChatGPT and Gemini on street-view images | Built-environment audit items | "Strongly agree" with a DeepLabv3+ audit; sidewalk-specific numbers not obtained | Unknown | [S] |
| [Project Sidewalk, PacTrans 2021](https://rosap.ntl.bts.gov/view/dot/60317) | GSV, crowd | Point labels, NoSidewalk among them | Crowd found 92% of accessibility problems overall; nothing separate for NoSidewalk | Tag "ends abruptly" | [F] |

**Is anyone doing per-block-face presence with partial sides?** Not in the searches run. The closest are Kang 2021, which aggregates per side and handles partial coverage only by majority vote, and two inventories that store partiality as data: SDOT's `SWINCOMPLETEYN` (920 of 46,436 side-lines flagged incomplete) and Central Ohio's `TYPE=Sidewalk Gap` (34 lines) (table D, [P]). **No public benchmark** for sidewalk presence or absence from street-level imagery was found; each paper uses its own city and unit.

What this means for layer 1. The defensible novelty wording is "a per-side presence profile along each block face, including where a sidewalk ends", citing Kang 2021 for per-side aggregation. Seattle SDOT is the only large truth source found with both a per-side absent code and a partial flag, which confirms [#201](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/201)'s choice of it.

## B. Where sidewalks should be: expectation and need

### B1. What the rules actually say

| Source | What it says about **whether** a sidewalk belongs | Attributes it keys on | Evidence |
|---|---|---|---|
| **PROWAG final rule**, 88 FR 53604, 2023-08-08 ([FR](https://www.govinfo.gov/content/pkg/FR-2023-08-08/html/2023-16149.htm)) | Scope is "all newly constructed pedestrian facilities and altered portions" (R201.1). R203.1 applies "**where provided**". It never requires that a sidewalk exist. USDOT adopted it for transit stops only ([49 CFR 37, Dec 2024](https://www.govinfo.gov/content/pkg/FR-2024-12-18/html/2024-29990.htm)) | None | Scoping [F]; adoption [S] |
| **FHWA policy statement (2000)**, "Accommodating Bicycle and Pedestrian Travel: A Recommended Approach" ([FHWA](https://www.fhwa.dot.gov/environment/bicycle_pedestrian/guidance/design.cfm)) | Walkways "shall be established in new construction and reconstruction projects in all urbanized areas" unless pedestrians are "prohibited by law", cost is "excessively disproportionate to the need or probable use", or "sparsity of population or other factors indicate an absence of need". The 20% test is in FHWA's own text: "Excessively disproportionate is defined as exceeding twenty percent of the cost of the larger transportation project" (the policy as a whole is guidance). The exceptions qualify a rule for new construction and reconstruction in urbanized areas. Rural roads above 1,000 vehicles/day get paved shoulders. Verbatim in [fhwa-pedsafe-verification.md](fhwa-pedsafe-verification.md) | Urbanized area, legal access, population density, volume | [F] |
| **FHWA PEDSAFE Table 1** ([walkinginfo](https://mail.walkinginfo.org/pedsafe/moreinfo_sidewalks/)) | The lookup reproduced below | Functional class, land use, du/acre, ADT; schools and bus stops trigger a second side | [F] |
| **FHWA HRT-05-101** (2006), Lesson 9 ([FHWA](https://www.fhwa.dot.gov/publications/research/safety/pedbike/05085/chapt9.cfm)) | "Sidewalks are recommended on both sides of all urban arterial, collector, and most local roadways." Rural: wide paved shoulders "an appropriate substitute in some cases". Gap priority near schools (within 0.25 mi), transit, parks, shops, hospitals. It notes the Green Book "does not fully address the issue of sidewalk placement" | Urban/rural, class, generators | [F] |
| **AASHTO Green Book**, as excerpted | Sidewalks "are rarely provided in rural areas" and are justified "at points of development that generate pedestrian concentrations". "As a general practice", they belong along any street "not provided with shoulders". The 2021 AASHTO pedestrian guide was not read (paywalled) | Urban/rural, development, shoulders | [S] via [search](https://www.fhwa.dot.gov/publications/research/safety/pedbike/05085/chapt9.cfm) |
| **Smart Growth America, Complete Streets element 4** ([SGA](https://www.smartgrowthamerica.org/complete-streets-element-4/)) | Accepted exceptions: corridors where users are "prohibited, such as interstate freeways"; cost "excessively disproportionate"; "a documented absence of current and future need"; plus emergency repair, routine maintenance and a parallel programmed project | Legal access, documented need | [F] |
| **OSM US access defaults** ([wiki](https://wiki.openstreetmap.org/wiki/OSM_tags_for_routing/Access_restrictions)) | `highway=motorway` defaults to `foot=no` in the US; `trunk` and everything below default to `foot=yes` | `highway`, `foot` | [F] |

**PEDSAFE Table 1, restated** [F]. Checked against the page on 2026-12-12; the verbatim table, with URLs, access date and page hashes, is in [fhwa-pedsafe-verification.md](fhwa-pedsafe-verification.md). Quote from there, not from this summary. The table is titled "Recommended Guidelines for **New** Sidewalk/Walkway Installation": reading it as where a sidewalk belongs on an existing street is our use, not FHWA's (retrofits are prioritised separately on the same page).

| Roadway class / land use | Sidewalk recommendation | Future phasing |
|---|---|---|
| Rural highway, < 400 ADT | Shoulders preferred, min 3 ft | Preserve ROW |
| Rural highway, 400-2,000 ADT | 5 ft shoulders preferred, min 4 ft required | Preserve ROW |
| Rural/suburban highway, > 2,000 ADT, < 1 du/acre | Sidewalks or side paths preferred; min 6 ft shoulders required | Preserve ROW |
| Suburban highway, 1-4 du/acre | **Both sides required** | none |
| Major arterial (residential) | **Both sides required** | none |
| Urban collector and minor arterial (residential) | **Both sides required** | none |
| Urban local (residential), < 1 du/acre | Both sides preferred; min 5 ft shoulders required | Preserve ROW |
| Urban local (residential), 1-4 du/acre | Both sides preferred | Second side required if > 4 du/acre (printed "4 d.u. / 4 ha", a typo for 0.4 ha), or if schools, bus stops, etc. are added |
| Local (residential), > 4 du/acre | **Both sides required** | none |
| All commercial urban streets | **Both sides required** | none |
| All streets in industrial areas | Both sides preferred; min 5 ft shoulders required | none |

The table's origin was not traced. An archived ["Guidelines for Installing Sidewalks"](https://library.unt.edu/gpo/ota/walk/guidelines.htm) is a **different** table, credited to ITE's *Design and Safety of Pedestrian Facilities* (1998): it has separate columns for new and existing streets, and for existing local streets it asks less (at 1-4 du/acre, 4 ft shoulders). PEDSAFE's bibliography cites ITE (2001), so ITE is the probable origin.

**The defensible rule, therefore.** "No sidewalk is expected" is citable in exactly three situations:

1. **Pedestrians are legally excluded.** That covers OSM `highway=motorway` and `motorway_link`, any `foot=no`, and limited-access `trunk` tagged `motorroad=yes` or `foot=no`. Sources: FHWA exception 1 and SGA.
2. **Rural roads where shoulders are the recommended facility.** That is PEDSAFE's rural rows at ≤ 2,000 ADT, backed by the Green Book's "rarely provided in rural areas".
3. **"Sparsity of population or other factors indicate an absence of need."** This is FHWA exception 3, and it is the vague one. PEDSAFE's < 1 du/acre rows make it concrete.

Everything else in an urbanized area is "expected", required or preferred. `sidewalk=separate` is **not** a no-expectation signal: it means the sidewalk exists as its own way (section C).

What this means for P. A Laurens residential street at > 4 du/acre is "required" even though it is rural Iowa, because the table keys on density and land use, not on the Census urban flag. That may explain why experts *do* label some rural streets. Industrial streets are "preferred" only. Note that PEDSAFE's density is **dwelling units per acre**; building or address-point density is a proxy whose calibration is untested.

### B2. Prioritisation methods (need, not expectation)

These rank gaps for funding. They presume a sidewalk is already expected, so they inform weighting variant 3 in [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220), not the zero/non-zero cut.

| Method | Unit | Formula or weights, where published | Evidence |
|---|---|---|---|
| **Fresno ATP Appendix F** ([PDF](https://www.fresno.gov/wp-content/uploads/2026/02/Appendix-F_Planned-Sidewalk-Network-Prioritization-Methodology-10w1308.pdf)) | Proposed sidewalk segment | Sum of three criteria. (1) CalEnviroScreen percentile of the block group: < 75 → 0, 75-85 → 5, 85-95 → 10, > 95 → 15. (2) Land use within **¼ mile**: schools and colleges 20; commercial and mixed-use centres and hospitals 15; community commercial and parks 10; offices and public facilities 5; all other land uses 0. (3) Pedestrian injury collisions 2018-2023 per block group: > 20 → 15, 11-20 → 10, < 10 → 5, 0 → 0. Tiers: > 30 high, 16-30 medium, 1-15 low. Result: 75 / 281 / 280 miles | [P] (PDF text) |
| **PEDSAFE retrofit priority** ([walkinginfo](https://mail.walkinginfo.org/pedsafe/moreinfo_sidewalks/)) | Corridor | Pick ≥ 3 of: speed; class (arterials first); pedestrian crashes; school walking zones; transit routes; low car ownership, children, elderly or disabled residents; urban centres; other generators (hospitals, libraries); missing links; neighbourhood requests. Combine by map overlay or a weighted-points method; no weights given | [F] |
| **PedPDX** (Portland, 2019) ([blog](https://www.portland.gov/transportation/news/2019/4/23/news-blog-how-does-pedpdx-decide-where-we-build-sidewalks-and-mark)) | Street segment | Unweighted sum of equity (top need 9-10), safety (crashes; ≥ 3 lanes; > 30 mph) and demand (4 classes: Pedestrian Districts > Major City Walkways > City Walkways > Neighborhood Walkways). Five tiers. Point values not published in the post | [F] |
| **Seattle** PMP 2017 → STP Pedestrian Element 2024 ([PMP](https://seattle.gov/documents/Departments/SDOT/About/DocumentLibrary/SeattlePedestrianMasterPlan.pdf)) | Block face, walksheds | Priority Investment Network from walksheds, equity, safety and demand; weights not retrieved. "26% of blockfaces" lack sidewalks | [S] |
| **Kansas City 2024** ([KCMO](https://kcmo.gov/city-hall/departments/public-works/sidewalks/sidewalk-prioritization-plan)) | Segment | Pedestrian demand model fitted to 2019 and 2022 counts | [S] |
| **Las Cruces ADA transition plan** ([Appendix F](https://lascruces.gov/wp-content/uploads/2024/06/Las_Cruces_ADA_Transition_Plan_Appendix_F_Sidewalk_Curb_Ramp_Initial_Prioritization_Summary.pdf)) | Segment and ramp | Functional-class multiplier; pedestrian focus area × 2 | [S] |
| **PPI / PDI framework** ([npj Urban Sustain.](https://www.nature.com/articles/s42949-023-00114-z.pdf)) | Block | Pedestrian Potential Index (demand) × Pedestrian Deficiency Index (infrastructure and safety); used in Atlanta's 1,352-mile study | [S] |
| **Latent Demand Score** (Landis, [FHWA](https://www.fhwa.dot.gov/publications/research/safety/pedbike/98166/sec2.13.cfm)) | Segment | Gravity-weighted sum of trip generators. Built for bicycles; no pedestrian version with published weights found | [S] |

The recurring attributes are functional class, speed, lanes, crash history, schools (¼ mile is the usual radius), transit stops, commercial land use, parks, hospitals, equity indices and land use. **ADT and density are the only inputs that recur in the expectation rule** (B1). Everything else in the table is a priority input.

## C. OSM sidewalk tagging

**Conventions** ([Key:sidewalk](https://wiki.openstreetmap.org/wiki/Key:sidewalk) [F]):

- **On the street way:** `sidewalk=both|left|right|no`, plus `separate` for a sidewalk mapped as its own way, `lane` and `yes`, which is discouraged as unspecific. `none` is deprecated in favour of `no`. Left and right follow the way's drawing direction.
- **Per side:** `sidewalk:left`, `sidewalk:right` and `sidewalk:both` override `sidewalk=*`, and take attribute suffixes such as `sidewalk:both:surface=*`.
- **Separately mapped:** `highway=footway` + `footway=sidewalk`, with `sidewalk:<side>=separate` on the street.

**Worldwide usage on 2026-12-11**, from the [taginfo API](https://taginfo.openstreetmap.org/keys/sidewalk#values) [P], counted in ways:

| Key | Top values |
|---|---|
| `sidewalk` | `no` 1,946,787; `both` 1,480,455; `right` 639,549; `separate` 359,395; `left` 351,949; `yes` 9,580; `none` 3,453 |
| `sidewalk:both` | `separate` 712,420; `no` 269,928; `yes` 145,278 |
| `sidewalk:left` | `no` 821,387; `separate` 263,336; `yes` 81,593 |
| `sidewalk:right` | `separate` 858,254; `no` 228,006; `yes` 109,054 |
| `footway` | `sidewalk` 8,817,299; `crossing` 6,295,176 |

Explicit absence is common, which matters: it is the only part of OSM that could be weak supervision for "absent". The US share of these counts was not measured; Phase 0 item 2 should do that per city.

**Completeness and accuracy studies:**

- **[Nichols, Groth & Quinn 2026](https://www.cdc.gov/pcd/issues/2026/26_0255.htm), *Prev. Chronic Dis.* 23:260255** [F]. Maryland: 141 tracts, 6,103 points coded against GSV by two reviewers. Overall agreement was 57.8%. Sensitivity was **30.2%**, specificity 99.6%, **PPV 99.2%** and NPV 48.6%. Completeness was worst in low-density tracts and tracts with larger minority populations. The paper does not name the OSM tags it used, and it is internally inconsistent on false positives (11 vs 9).
- **[Omar et al. 2022](https://ar5iv.labs.arxiv.org/html/2210.02350), arXiv** [F]. 54 US cities. Sidewalk info means `sidewalk=both|left|right|yes` or `footway=sidewalk`, so `sidewalk=no` is **not** counted. Most cities tag under 20% of roads, and 80% of cities tag under 5%. Seattle: 19.56% of 44,013 roads, a sidewalk-to-road ratio of 0.40, and only Seattle and Detroit are above 0.4. No validation against official data.
- **Tile2Net** used OSM as DC's reference because DC publishes no sidewalk centerlines, and called OSM there incomplete ([paper](https://www.evl.uic.edu/documents/ceus_mappingthewalk_miranda.pdf) [P]).

**OpenSidewalks (UW TCAT).** Schema v0.3 (2026-01-27) defines Nodes, Edges and Zones. A Sidewalk is a Footway Edge (`highway=footway` + `footway=sidewalk`, the centerline) ([schema repo](https://github.com/OpenSidewalks/OpenSidewalks-Schema) [F]). **The schema has no way to say "no sidewalk on this side"**: absence can only be read from a missing edge. Coverage: Washington State's OS-CONNECT dataset through TDEI, funded by USDOT ITS4US ([OpenSidewalks](https://sidewalks.washington.edu/opensidewalks) [F]; [data.gov](https://catalog.data.gov/dataset/its4us-demonstration-region-data-on-the-tdei) [S]). The geographic extent and licence were not read.

What this means. OSM presence (`both`/`left`/`right`/`separate` or a nearby `footway=sidewalk`) is high-precision and can veto a false "absent". OSM explicit `no` might be weak supervision for absence, but its accuracy is unmeasured anywhere found. Untagged means unknown.

## D. Municipal sidewalk inventories

All REST facts below were read live on 2026-12-11 through the ArcGIS REST API: geometry, count, fields, value counts and item licence text. "Absence explicit" means a feature or code that asserts no sidewalk, rather than a gap in the geometry.

| Area | Dataset and URL | Format / access | Date (last edit) | Licence | Absence explicit? | Geometry | Ev. |
|---|---|---|---|---|---|---|---|
| **Seattle** | SDOT [Sidewalks (`Sidewalks_CDL`)](https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/Sidewalks_CDL/FeatureServer/0); also [Sidewalk Observation](https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/Sidewalk_Observation/FeatureServer) | FeatureServer; hub exports | 2026-12-10 (daily refresh) | Disclaimer only on the item; no licence named | **Yes.** `SURFTYPE=UIMPRV` (unimproved) on 11,060 of 46,436 lines (23.8%). **Partial flag** `SWINCOMPLETEYN=Y` on 920. `CURRENT_STATUS` includes REMOVED and PLANNED | **Line per side** (`SIDE` = N/S/E/W/NE...), keyed to street segment (`SEGKEY`) | [P] |
| **Columbus / Central Ohio** | [Central Ohio Sidewalks](https://maps2.columbus.gov/arcgis/rest/services/Schemas/RegionalLayers/MapServer/3) | MapServer | Item 2019-04-29; layer has `LASTUPDATE` | **CC0** (item text) | **Yes.** `STATUS`: S 141,679; **X = None 50,121**; **WP = Worn Path 238**; UC/MC crosswalks; MUP. `TYPE`: **Missing Sidewalk 20,385**, Sidewalk Gap 34, No Sidewalk 13 | Lines keyed to the LBRS centerline (`LBRSCL_SEG_ID`); drawn per side (checked 2026-12-12 in PS Columbus's area, [columbus-inventory.md](columbus-inventory.md)). 225,585 lines, about 25 jurisdictions | [P] |
| **NE Illinois (Chicago region)** | CMAP [Regional Sidewalk Inventory 2018](https://services5.arcgis.com/LcMXE3TFhi1BSaCY/arcgis/rest/services/Regional_Sidewalk_Inventory_WFL1/FeatureServer/0) ([about](https://www.cmap.illinois.gov/updates/all/-/asset_publisher/UIMfSLnFfMB6/content/dive-into-new-cmap-sidewalk-inventory-data)) | FeatureServer | 2018 data; edited 2024-07-26 | "None." stated | **Yes, per segment.** `STATUS` 0 / 1 / 2 on 40,405 / 17,987 / 55,356 streets; read as sides with sidewalk (**inferred** from the value set; metadata not read). `BUFFER` flag | **Street centerline**, side count with no left/right. Built from IRIS and Nearmap aerials; about 30,000 road miles | [P] / [F] |
| **City of Chicago** | [Sidewalks shapefile](https://catalog.data.gov/dataset/sidewalks-097b1) (Socrata `77cn-6x4c`) | Zipped SHP | 2011-12-01 | Not stated | No | Not read | [P] date / [S] |
| **DC** | OCTO [Sidewalks 2023](https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Planimetrics_2023/MapServer/11); rolling [Sidewalks](https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Transportation_WebMercator/MapServer/83); vintages 1999-2021 on [data.gov](https://catalog.data.gov/dataset/sidewalks-2023) | MapServer; SHP, GeoJSON, CSV | Item 2026-02-20 | **CC BY 4.0** | No. `FEATURECODE` = sidewalk, hidden sidewalk, stairs, crosswalk; `CAPTUREACTION` A/D/E/U gives change between vintages | **Polygons** (planimetric), 56,693 | [P] |
| **NYC** | [Planimetric Sidewalk](https://data.cityofnewyork.us/d/52n9-sdep) ([capture rules](https://github.com/CityOfNewYork/nyc-planimetrics/blob/master/Capture_Rules.md)); [Sidewalk_2022](https://services6.arcgis.com/yG5s3afENB5iO9fj/ArcGIS/rest/services/Sidewalk_2022/FeatureServer/layers) | Socrata: GeoJSON, CSV, KML | 2025-12-10 | NYC Open Data terms; none on data.gov | No | **Polygons**; plus a `SIDEWALK_LINE` layer | [F] |
| **Portland** | PBOT [Sidewalks](https://www.portlandmaps.com/od/rest/services/COP_OpenData_Transportation/MapServer/77); gaps in [PedPDX Line](https://www.portlandmaps.com/od/rest/services/COP_OpenData_Transportation/MapServer/1399) | MapServer | 2026-12-11 | None on the item | No in the asset layer (`SidewalkType` covers surface, ramps, driveways). PedPDX Line describes network deficiencies, fields not read | **Polygons**, 51,507 | [P] |
| **Denver** | DOTI [Sidewalks - Current](https://services1.arcgis.com/zdB7qR0BtYrg0Xpl/arcgis/rest/services/ODC_TRANS_SIDEWALKS_L/FeatureServer/143); [Sidewalks Asset](https://services1.arcgis.com/zdB7qR0BtYrg0Xpl/arcgis/rest/services/ODC_TRANS_SIDEWALKASSET_L/FeatureServer/416) (condition) | FeatureServer | 2026-04-19 | Use-constraints disclaimer | No. `SIDEWALKTYPE`: Sidewalk 141,061, Other Path, Crosswalk. `SIDEWALKSTATUS` and `STREETSIDE` exist but are **null on all 190,234** | Lines (centerline of each walk), with `DETACHED` and buffer width | [P] |
| **Bellevue WA** | [Sidewalks](https://services1.arcgis.com/EYzEZbDhXZjURPbP/arcgis/rest/services/Sidewalks/FeatureServer/7) | FeatureServer; CSV, SHP, GeoJSON export | 2026-12-10 | Disclaimer | No (`TYPE` mostly SIDEWALK; `MATERIAL` includes "Interim Walkway") | Lines, 16,067, keyed to street segment | [P] |
| **Newberg OR** | [Newberg Existing Sidewalks](https://services.arcgis.com/LJLnwUl0uTPWJE9B/arcgis/rest/services/Newberg_Existing_Sidewalks/FeatureServer/22) | FeatureServer | 2026-12-08 | None on the item | No. `present` = YES on all 9,581; `substandard` and `CriticalRte` fields | Lines | [P] |
| **Pittsburgh** | WPRDC [Sidewalk to Street Ratio](https://data.wprdc.org/dataset/sidewalk-to-street-walkability-ratio), with "Sidewalks and Steps" SHP | CKAN SHP and CSV | Metadata 2026-07-16; ratio 2021-12-01 | **CC BY** | No; a block-group ratio | Lines | [P] |
| **Sacramento County (Rio Linda)** | No GIS layer found. The [2007 Pedestrian Master Plan](https://sacdot.saccounty.gov/Documents/A%20to%20Z%20Folder/Pedestrian%20Master%20Plan/SAC_PED_PLAN_FINAL__042807_Small.pdf) has Rio Linda-Elverta project maps (Figs 7 and 33), superseded by the [2022 ATP](https://sacdot.saccounty.net/Documents/A%20to%20Z%20Folder/Active%20Transportation/Sacramento%20County%20Active%20Transportation%20Plan_071422%20-%20ADA%20Accessible%20Version.pdf). Nearby, Elk Grove publishes [Missing Sidewalk](https://webmaps.elkgrove.gov/arcgis/rest/services/OPEN_DATA_PORTAL/Missing_Sidewalk/MapServer/0) | PDF maps only | 2007 / 2022 | n/a | Elk Grove: **yes**, 478 bare "missing" lines with no attributes | n/a | [S]; Elk Grove [P] |
| **Oradell NJ** | None found. NJDOT's [2008 county-road sidewalk inventory for Bergen](https://nj.gov/transportation/refdata/countysidewalks/pdf/bergen.pdf) covers county roads only | PDF | 2008 | n/a | Possibly (a sidewalk-along-road table); not read | n/a | [S] |
| **Iowa (Laurens)** | None found for Laurens or Pocahontas County. Iowa DOT open data is public domain ([terms](https://iowadot.gov/policies_and_statements/terms-of-use)); a 2024 city inventory exists for [Bondurant](https://iisc.uiowa.edu/sites/iisc.uiowa.edu/files/2024-06/Final%20Report%20-%20Sidewalk%20Inventory_1.pdf) | n/a | n/a | n/a | n/a | n/a | [S] |

**Patterns:**

- **Encoding absence.** Inventories built as an asset register of what the city maintains (DC, NYC, Portland, Denver, Bellevue, Newberg) record only what exists. The three that encode absence, Seattle, Central Ohio and CMAP, were built to plan gap closure. For the presence-only sets, absence would come from a buffer join against street sides, which brings back the geometry risks [#201](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/201) met (setback, "general location").
- **Need evidence.** Central Ohio's **Worn Path** code is the only official record found of the imagery need signal that [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220) proposes (dirt paths). It holds 238 lines.
- **Columbus as held-out truth.** CC0, about 50k explicit "None" lines and a mature PS deployment make Central Ohio the strongest candidate for a second truth city after Seattle, if PS Columbus coverage overlaps. Checked 2026-12-12 ([columbus-inventory.md](columbus-inventory.md)): side-specific, kappa 0.75 against expert truth; its survey date is still unknown.

## Conflicts and open items

- **PROWAG's effective date** reads 2023-09-07 in one source and 2023-10-07 in another ([search summary](https://www.access-board.gov/prowag/preamble.html) [S]). This is irrelevant to the expectation rule, but resolve it before citing a date.
- **The PEDSAFE table's wording** was checked on the page on 2026-12-12 ([fhwa-pedsafe-verification.md](fhwa-pedsafe-verification.md)). Its original source (probably ITE) is still not traced.
- **The AASHTO 2021 Pedestrian Guide and Green Book** were seen only in excerpts; both are paywalled.
- **CMAP `STATUS` semantics** (0/1/2 = number of sides) are inferred; read the [metadata](https://datahub.cmap.illinois.gov/maps/853015db3d974e9c8b883b02f2f5fa0b/about).
- **Nichols 2026** gives 11 false positives in the Results and 9 in the Discussion.
- Not obtained: Hamim 2024's numbers, Seattle STP weights, and PedPDX point values.
