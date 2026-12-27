# NoSidewalk Phase 0 (#220): what we learned, and what it changes

Issue: [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220). CPU only, no spend, no lab hosts,
no test split of any study read. Run 2026-12-11 by Claude Opus 5.5 (`claude-opus-5-5`): the parent session and three
delegated agents. Follow-ups 1-3 on 2026-12-12, same model. Each part has its own write-up below, with caveats and a "where each number lives" table.

| Part | Write-up | Code |
|---|---|---|
| 1-2. Truth census (49 public PS servers) and OSM sidewalk-tag coverage | [census.md](census.md) | `scripts/nosidewalk_census.py` |
| 3. Expectation layer pilot, Laurens dev | [expectation-pilot.md](expectation-pilot.md) | `scripts/nosidewalk_expectation.py` |
| 4. Literature, policy and public inventories | [literature-and-inventories.md](literature-and-inventories.md) | none |
| Follow-up 1. PEDSAFE Table 1 and FHWA's three exceptions, verbatim (2026-12-12) | [fhwa-pedsafe-verification.md](fhwa-pedsafe-verification.md) | none |
| Follow-up 2. FHWA expectation rule on rural and arterial networks, Knox County OH and Mendota IL, dev only (2026-12-12) | [expectation-rural.md](expectation-rural.md) | `scripts/nosidewalk_expectation_rural.py` |
| Follow-up 3. Central Ohio sidewalk inventory vs PS Columbus, per side (2026-12-12) | [columbus-inventory.md](columbus-inventory.md) | `scripts/nosidewalk_columbus_inventory.py` |
| Extra: are low-walkway "present" views a rig/sequence artifact? (Laurens dev) | `rig_check/rig_check.json` | `scripts/nosidewalk_rig_check.py` |
| Extra: blind sheet for Jon, "is there a sidewalk on this side?" (58 cards) | `review_sheet/selection.csv` (page and crops gitignored: Mapillary imagery) | `scripts/nosidewalk_review_sheet.py` |

## Key takeaways

1. **Truth exists at scale, but validated truth is thin.** 248k NoSidewalk labels and 42k absent sides across 49 public
   servers; most volume is in Seattle, DC, St. Louis and Chicago. Only 4.7% have a validation consensus (Oradell leads).
   DC's 45k labels have no tags, so it cannot teach one-sided or "ends abruptly" cases. (census.md)
2. **OSM sidewalk tags are a feature only in Seattle and DC** (82% and 87% of sides tagged). Elsewhere 0-6%, and reading
   an untagged side as absent carries no signal (kappa 0.06-0.08). OSM is good at confirming that a sidewalk is present,
   not that one is absent. Seattle's OSM may come from a city import, so its 0.80 kappa with SDOT may not be independent. (census.md, literature §C)
3. **The policy rule for "should there be a sidewalk" should be FHWA's**: the PEDSAFE table (road class, land use,
   dwelling units per acre, traffic) plus FHWA's three exceptions (walking prohibited, excessive cost, sparse
   population). PROWAG cannot be cited for where a sidewalk belongs. The table and the exceptions were checked verbatim
   on the FHWA pages on 2026-12-12: the summary was right in substance, but the table is written for **new**
   installation, the 20% cost test is FHWA's own, and the archived "same" table is a different one (ITE 1998).
   (literature §B, fhwa-pedsafe-verification.md)
4. **On Laurens the expectation layer adds nothing**, as rule, learned model or gate. The town has no motorway, trunk or
   pedestrian-prohibited street, experts labelled 10 of the 12 dev streets the rule called "not expected", and the
   learned model learned presence (edge of town), not need. Test it where the network includes rural and arterial roads
   (Rio Linda, Mendota, Knox County). (expectation-pilot.md)
4b. **Where the network does include rural roads (Knox County), PS truth does not follow the FHWA rule.** The rule
   calls half of Knox's dev streets "shoulder" (rural, under 1 building per acre), and audited ones are labelled
   NoSidewalk *more* often than expected streets (0.65 vs 0.59). 73% of Knox's dev NoSidewalk labels and 17.5% of its
   absent sides lie on not-expected streets, so a gate would delete real truth. Mendota's experts labelled both rural
   road segments they audited (361 labels). Mendota itself is all town, like Laurens. (expectation-rural.md)
5. **The Mapillary min2 specificity loss (#216) is not a rig or sequence artifact**: the 20 low views of present faces
   spread over 9 of 13 sequences at the base rate and cluster by street (18, 30, 82). The expectation pilot reads those
   streets as built-up tertiaries where sidewalks are expected. Jon's blind sheet found the low tail mostly model error
   (tilt, storefronts, gravel), with up to 5 views where the face truth may miss a real gap.
   (rig_check/, expectation-pilot.md, review_sheet/RESULTS.md)
6. **Second truth city: Columbus / Central Ohio, confirmed on the data.** Its public CC0 inventory codes absence
   explicitly ("None", "Missing Sidewalk", "Worn Path"). Joined per side to PS Columbus, it agrees with expert truth
   at kappa 0.75 on 975 sides (residential 0.72, arterials 0.45) and with PS's own verdict at 0.68 (absent precision
   0.96, recall 0.69; the gap is partial sides PS marks absent from one label). Use it at the inventory-segment level,
   headline on residential streets. Nothing public covers Laurens or Rio Linda. (columbus-inventory.md, literature §D)
7. **No published benchmark scores sidewalk presence per side with partial sides**; the closest is a per-side majority
   vote over GSV images. The along-side profile of #212 would be a new unit. (literature §A)

## What this changes in #220's plan

- Layer 2 policy arm = FHWA PEDSAFE + exceptions, with building footprints from Microsoft (done for Knox and Mendota,
  CPU only), since OSM buildings are too sparse (45 mapped in Laurens). Scored against PS truth it is a **feature or
  ranking weight (variant 3/4), not a pre-filter or gate (variants 1/2)**: PS labellers put NoSidewalk on rural roads.
- Layer 2 learned arm becomes one input to the joint model (variant 4), not a separate expectation score.
- The hard zero rule keeps only limited access and `foot=no` (the rows FHWA states as no facility). `sidewalk=separate`
  should go or become per side: on Mendota's 4 audited `separate` streets PS has an absent side every time.
- OSM: presence can veto a false "absent"; explicit `sidewalk=no` is weak supervision only where measured (Seattle, DC).
- Truth cities for Phase 1: Seattle (SDOT), Columbus (inventory segments per side; expert labels and PS verdict as
  cross-checks), Laurens (expert), Oradell (validated), Rio Linda held out (#202).
- Knox County and Mendota have committed dev/test street splits (`expectation_rural/split.csv`); test is unread.

## Decisions for Jon (from the follow-ups)

- **Scope:** should the AI emit NoSidewalk on rural roads where FHWA would recommend a shoulder? PS labels say users
  think yes; if Jon says no, the rule becomes a gate and PS truth has to be filtered the same way.
- **Worn paths:** is a side with a worn dirt path a NoSidewalk? Columbus's inventory codes `WP` separately, PS calls
  those sides absent, experts often left them unlabelled.
- **Columbus inventory:** confirm the licence on the item page and ask MORPC for a survey date before using it as truth.
