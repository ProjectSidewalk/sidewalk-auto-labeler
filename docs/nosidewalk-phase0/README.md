# NoSidewalk Phase 0 (#220): what we learned, and what it changes

Issue: [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220). CPU only, no spend, no lab hosts,
no test split of any study read. Run 2026-12-11 by Claude Opus 5.5 (`claude-opus-5-5`): the parent session and three
delegated agents. Each part has its own write-up below, with caveats and a "where each number lives" table.

| Part | Write-up | Code |
|---|---|---|
| 1-2. Truth census (49 public PS servers) and OSM sidewalk-tag coverage | [census.md](census.md) | `scripts/nosidewalk_census.py` |
| 3. Expectation layer pilot, Laurens dev | [expectation-pilot.md](expectation-pilot.md) | `scripts/nosidewalk_expectation.py` |
| 4. Literature, policy and public inventories | [literature-and-inventories.md](literature-and-inventories.md) | none |
| Follow-up 1. PEDSAFE Table 1 and FHWA's three exceptions, verbatim (2026-12-12) | [fhwa-pedsafe-verification.md](fhwa-pedsafe-verification.md) | none |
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
5. **The Mapillary min2 specificity loss (#216) is not a rig or sequence artifact**: the 20 low views of present faces
   spread over 9 of 13 sequences at the base rate and cluster by street (18, 30, 82). The expectation pilot reads those
   streets as built-up tertiaries where sidewalks are expected, so they are most likely model misses; Jon's blind sheet
   settles it. (rig_check/, expectation-pilot.md)
6. **Second truth city: Columbus / Central Ohio.** Its public CC0 inventory codes absence explicitly ("None",
   "Missing Sidewalk", and 238 "Worn Path"). With Seattle SDOT, it is one of the two absence-coding inventories
   confirmed. PS also has 1,836 expert labels there. Nothing public covers Laurens or Rio Linda. (literature §D, census.md)
7. **No published benchmark scores sidewalk presence per side with partial sides**; the closest is a per-side majority
   vote over GSV images. The along-side profile of #212 would be a new unit. (literature §A)

## What this changes in #220's plan

- Layer 2 policy arm = FHWA PEDSAFE + exceptions, with building footprints from Microsoft or Overture, since OSM
  buildings are too sparse (45 mapped in Laurens).
- Layer 2 learned arm becomes one input to the joint model (variant 4), not a separate expectation score.
- The hard zero rule (motorway, `foot=no`, `sidewalk=separate`) stays as a cheap pre-filter.
- OSM: presence can veto a false "absent"; explicit `sidewalk=no` is weak supervision only where measured (Seattle, DC).
- Truth cities for Phase 1: Seattle (SDOT), Columbus (inventory + expert labels), Laurens (expert), Oradell (validated),
  Rio Linda held out (#202).
