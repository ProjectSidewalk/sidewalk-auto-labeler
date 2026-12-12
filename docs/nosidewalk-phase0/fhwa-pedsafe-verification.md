# FHWA PEDSAFE Table 1 and the three FHWA exceptions, checked on the pages

Follow-up 1 of [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220) Phase 0. The literature
review ([literature-and-inventories.md](literature-and-inventories.md) §B1) restated the PEDSAFE table from a fetch
tool's summary. This file records the wording as it appears on the primary pages, read as raw HTML on
**2026-12-12** (the HTML was fetched with `curl`, tags stripped locally, and read line by line; no summariser was in
the loop). Written by Claude Opus 5.5 (`claude-opus-5-5`).

> **Key takeaways**
>
> 1. **The restated table was right in substance.** Every row, recommendation and phasing note matches the page. The
>    fixes are small: the 400-2,000 ADT row's 4 ft minimum is "required", the "> 4 du/acre" trigger is printed on the
>    page as "4 d.u. / 4 ha (4 d.u. / acre)" (a typo for 0.4 ha), and ADT appears only in the three highway rows.
> 2. **The table is for new construction.** Its title is "Recommended Guidelines for New Sidewalk/Walkway
>    Installation", and the page sets retrofit priorities separately (pick three or more criteria). Using it to say
>    whether an *existing* street should have a sidewalk is our reading, not FHWA's. The write-ups now say so.
> 3. **The 20% cost test is in FHWA's own text**, not only in the TxDOT summary: "Excessively disproportionate is
>    defined as exceeding twenty percent of the cost of the larger transportation project." The three exceptions
>    qualify a rule for "new construction and reconstruction projects in all urbanized areas".
> 4. **The archived "Guidelines for Installing Sidewalks" table is a different table**, not the same columns: it is
>    ITE's 1998 *Design and Safety of Pedestrian Facilities*, with separate columns for new and existing streets, and
>    it is weaker for existing local streets (shoulders at 1-4 du/acre). PEDSAFE's own bibliography cites ITE (2001),
>    so ITE is the probable origin of Table 1; this was not traced further.
> 5. **For layer 2 P nothing changes in the rule.** The levels used in the pilots (required, preferred, shoulders,
>    excluded) are on the page as written.

## Sources read

| Source | URL | Accessed | sha256 of the HTML as served |
|---|---|---|---|
| FHWA PEDSAFE, "Recommended Guidelines/Priorities for Sidewalks and Walkways" (page title "PEDSAFE : recommended guidelines/priorities for sidewalks and walkways"; hosted by PBIC under the PEDSAFE banner, FHWA-SA-04-003 era) | https://www.walkinginfo.org/pedsafe/moreinfo_sidewalks/ (byte-identical at `mail.walkinginfo.org`) | 2026-12-12 | `28bb6ba1…3f3ad0` |
| FHWA, "Accommodating Bicycle and Pedestrian Travel: A Recommended Approach" (US DOT policy statement, 2000; page "Updated: 9/25/2017") | https://www.fhwa.dot.gov/environment/bicycle_pedestrian/guidance/design.cfm | 2026-12-12 | `9797650f…382b06` |
| "Guidelines for Installing Sidewalks" (UNT CyberCemetery archive; table credited "Ref: Design and Safety of Pedestrian Facilities, ITE, March 1998") | https://library.unt.edu/gpo/ota/walk/guidelines.htm | 2026-12-12 | `77055131…993634` |

The current PEDSAFE site (pedbikesafe.org) failed TLS from this machine (`SEC_E_WRONG_PRINCIPAL`) and its guessed
paths returned 404, so the PBIC copy above is the one read. Pages change; the hashes say which copy was read.

## PEDSAFE Table 1, verbatim

Page text before the table: "All new construction must include places for people to walk, on both sides of a street
or roadway. New construction in urban and suburban areas should provide sidewalks. Recommended guidelines for new
sidewalk and walkway installation are given in Table 1 below."

**Table 1. Recommended Guidelines for New Sidewalk/Walkway Installation.** (Metric first, as printed. The page's
footnote: "1 acre=0.4 hectares (ha)".)

| Roadway Classification and Land Use | Sidewalk/Walkway | Future Phasing Requirements |
|---|---|---|
| Rural Highways (< 400 ADT) | Shoulders preferred, with minimum of 0.9 m (3 ft). | Secure/preserve right-of-way (ROW) for future sidewalks. |
| Rural Highways (400 to 2,000 ADT) | 1.5-m (5-ft) shoulders preferred, minimum of 1.2 m (4 ft) required. | Secure/preserve ROW for future sidewalks. |
| Rural/Suburban Highway (ADT > 2,000 and less than 1 dwelling unit (d.u.) / .4 hectares (ha) [1 d.u. / acre]) | Sidewalks or side paths preferred. Minimum of 1.8-m (6-ft) shoulders required. | Secure/preserve ROW for future sidewalks. |
| Suburban Highway (1 to 4 d.u. / .4 ha [1 to 4 d.u. / acre]) | Sidewalks on both sides required. | |
| Major Arterial (residential) | Sidewalks on both sides required. | |
| Urban Collector and Minor Arterial (residential) | Sidewalks on both sides required. | |
| Urban Local Street (residential — less than 1 d.u. / .4 ha [1 d.u. / acre]) | Sidewalks on both sides preferred. Minimum of 1.5-m (5-ft) shoulders required. | Secure/preserve ROW for future sidewalks. |
| Urban Local Street (residential — 1 to 4 d.u. / .4 ha [1 to 4 d.u. / acre]) | Both sides preferred. | Second side required if density becomes greater than 4 d.u. / 4 ha (4 d.u. / acre) or if schools, bus stops, etc. are added. |
| Local Street (residential — more than 4 d.u. / .4 ha [4 d.u. / acre]) | Sidewalks on both sides required. | |
| All Commerical Urban Streets [sic] | Sidewalks on both sides required. | |
| All Streets in Industrial Areas | Sidewalks on both sides preferred. Minimum of 1.5-m (5-ft) shoulders required. | |

Other sentences on the same page that bear on expectation, verbatim:

- **Triggers in rural settings:** "sidewalks might be required on residential streets once an area has a density of
  more than four dwelling units per acre and on arterial streets once they are within a school walking zone or have
  transit service."
- **Short cul-de-sacs:** "Sidewalks may not be needed on short residential cul-de-sacs (61 m [200 ft] or less), if
  there is a system of trails behind the houses and driveway aprons are properly constructed for pedestrians with
  disabilities. However, it is not a good practice to have an entire neighborhood without sidewalks."
- **Rural character:** "Even in rural areas, people do want to walk and such facilities should be provided."
- **Shoulders:** "Wide shoulders on both sides of a road are the minimum requirement for providing at least a possible
  place for people to walk."
- **Retrofitting** is a separate procedure: "Establishing priorities for installing sidewalks involves three steps",
  with suggested criteria (speed, street classification, crash data, school walking zones, transit routes, low vehicle
  ownership, urban centres, ...): "Select three or more of them".
- Bibliography: AASHTO Green Book (1984); Axelson et al., *Designing Sidewalks and Trails for Access*, FHWA 1999; ITE,
  *Design of Pedestrian Facilities—Recommended Practices*, 2001.

## The three FHWA exceptions, verbatim

From the policy statement, item 1:

> 1. Bicycle and pedestrian ways shall be established in new construction and reconstruction projects in all
>    urbanized areas unless one or more of three conditions are met:
>    - bicyclists and pedestrians are prohibited by law from using the roadway. In this instance, a greater effort may
>      be necessary to accommodate bicyclists and pedestrians elsewhere within the right of way or within the same
>      transportation corridor.
>    - the cost of establishing bikeways or walkways would be excessively disproportionate to the need or probable
>      use. Excessively disproportionate is defined as exceeding twenty percent of the cost of the larger
>      transportation project.
>    - where sparsity of population or other factors indicate an absence of need. For example, the Portland Pedestrian
>      Guide requires "all construction of new public streets" to include sidewalk improvements on both sides, unless
>      the street is a cul-de-sac with four or fewer dwellings or the street has severe topographic or natural
>      resource constraints.

Item 2: "In rural areas, paved shoulders should be included in all new construction and reconstruction projects on
roadways used by more than 1,000 vehicles per day, as in States such as Wisconsin."

Also on the page: "Collector and arterial streets shall typically have a minimum of a five foot sidewalk on both sides
of the street", and "Rural arterials shall typically have a minimum of a four foot paved shoulder, however wider
shoulders (or marked bike lanes) and accessible sidewalks and crosswalks are necessary within rural communities and
where traffic volumes and speeds increase." The interim guidance it quotes names "controlled access highways" as an
exceptional circumstance.

## What was wrong or loose in literature-and-inventories.md (fixed there)

| Claim before | On the page | Fix |
|---|---|---|
| Table restated from a summary, "check the page" | Matches in substance | Replaced by a pointer to the verbatim table here |
| Rural 400-2,000 ADT: "5 ft shoulders preferred, min 4 ft" | "... minimum of 1.2 m (4 ft) **required**" | Added "required" |
| Second-side trigger "> 4 du/acre" | Printed "4 d.u. / 4 ha (4 d.u. / acre)" | Noted the page's typo |
| "20%-of-project-cost benchmark is advisory (TxDOT summary)" | The 20% definition is in FHWA's own text | Cited the primary text; the policy as a whole is guidance |
| The archived UNT table "has the same columns" | Different table (ITE 1998), new vs existing columns, weaker for existing local streets | Corrected; ITE named as the probable origin |
| Table read as where a sidewalk belongs on any street | Title and lead-in: **new** installation; retrofits are prioritised separately | Caveat added |
| Exceptions stated without scope | They qualify "new construction and reconstruction projects in all urbanized areas" | Scope added |

## Caveats

- The PBIC-hosted PEDSAFE page is the 2004-era content; whether the current pedbikesafe.org edition changed Table 1
  was not checked (TLS failure here).
- The 2000 policy statement is guidance, and USDOT issued a later policy statement (2010) that was not read here.
- ITE's 1998 and 2001 documents were not obtained, so Table 1's origin is probable, not traced.

## Where each number lives

| Item | Where |
|---|---|
| Table 1 wording, footnote, triggers, cul-de-sac sentence | PEDSAFE page above, "New Construction" section; quoted in full in this file |
| Three exceptions, the 20% definition, the 1,000 vehicles/day shoulder rule | FHWA policy statement, "Policy Statement" items 1 and 2 |
| ITE 1998 table | UNT archive page above |
| Page hashes and access date | "Sources read" table above |
