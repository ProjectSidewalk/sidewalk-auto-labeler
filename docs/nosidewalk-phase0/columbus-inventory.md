# Columbus truth check: the Central Ohio sidewalk inventory against Project Sidewalk, per side

Follow-up 3 of [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220) Phase 0: can Columbus be
Phase 1's second truth city? Code: `scripts/nosidewalk_columbus_inventory.py`. Small outputs:
`docs/nosidewalk-phase0/columbus/`. Data read 2026-12-12. Written by Claude Opus 5.5 (`claude-opus-5-5`).

> **Key takeaways**
>
> 1. **Yes, with conditions.** On the 975 sides where expert truth and an inventory call both exist, the inventory
>    agrees with the experts at **kappa 0.75** (agreement 0.88; absent precision 0.85, recall 0.86). The inventory
>    calls 92% of PS Columbus's sides (3,440 of 3,724), and it is side-specific: 8% of fully called streets differ
>    left to right.
> 2. **Against PS's own per-side verdict the inventory is conservative about absence**: kappa 0.68, absent precision
>    **0.96** but recall 0.69. Of the 425 sides PS calls absent and the inventory calls present, 271 rest on one or two
>    crowd labels and 180 have some absent inventory segment along them: these are **partial sides**, where PS marks
>    a whole side absent from one label. 279 sides have both present and absent inventory segments (20-80% mix).
> 3. **Arterials agree least.** Expert truth: residential kappa 0.72 (719 sides), arterials (primary, secondary,
>    tertiary) 0.45 (248 sides, only 15 expert-absent). Against PS: residential 0.67, arterials 0.45, with PS absent
>    recall 0.39 on primary and 0.19 on secondary streets (PS calls partial arterial sides absent). Unclassified and
>    service streets get almost no inventory call (11% and 0%).
> 4. **The expert-truth "present" class is noisy**: of 61 sides experts left unlabelled but the inventory calls absent,
>    59 are PS-absent from crowd labels. The street's `user_ids` list an expert, but the expert did not necessarily
>    audit that side end to end. Of the 55 opposite cases, 22 rest on a single expert label (partial sides).
> 5. **Worn Path is too rare to use here**: 27 PS sides touch a `WP` segment (23 PS-absent, 3 present). The 238
>    region-wide `WP` lines are mostly outside PS Columbus's area.
> 6. **What makes Columbus usable**: score at the **side level with the inventory's own segmentation** (the
>    inventory resolves partial sides that PS cannot), restrict to residential streets for a clean headline, and treat
>    PS's verdict as a second, noisier truth. The inventory is "not field verified" (its own description) and its
>    capture date is not recorded per feature, so imagery age against inventory age is unknown.

## Data

- **Inventory:** "Sidewalks" layer 3 of `Schemas/RegionalLayers` on maps2.columbus.gov
  (https://maps2.columbus.gov/arcgis/rest/services/Schemas/RegionalLayers/MapServer/3). Credits: Mid-Ohio Regional
  Planning Commission; TranSystems. Its description: about 221,000 features "representing existing sidewalks, existing
  crosswalks (marked/unmarked), and sidewalk gaps", matching the LBRS centerlines of Franklin, Delaware, Fairfield and
  Licking Counties; "intended for planning purposes only"; "None of the sidewalk or crosswalk segments have been field
  verified." Licence CC0 per the ArcGIS item text recorded in [literature-and-inventories.md](literature-and-inventories.md)
  table D (not re-checked here).
  - Queried 2026-12-12T14:14Z by the bbox of PS Columbus's open streets plus 0.005 degrees (WGS84 envelope
    `-83.03902,39.94812,-82.94737,40.05575`): 34,587 features in 18 pages, each saved in its own file with its sha256
    in `columbus/cache/inventory/fetch_meta.json` (git-ignored).
  - In that box: `S` Sidewalk 27,823; `X` None 6,147 (5,623 typed "Missing Sidewalk", 9 "No Sidewalk"); `UC`/`MC`
    crosswalks 480; `WP` Worn Path 102; `MUP` 32; unknown 4.
  - Dates: `CREATED` is null on 29,795 of the 34,104 sidewalk/gap features (2020-2023 on most of the rest);
    `LASTUPDATE` is 2025-2026 on all of them, which looks like a bulk touch, not a survey date.
- **Project Sidewalk Columbus** (public v3 API, census cache): 1,862 open streets (3,724 sides) in North, South and
  East Linden, Downtown and the Ohio State University area; `sidewalkPresence` (fetched 2026-12-11); 9,376 NoSidewalk
  labels (168 without a side), keyed `columbus-oh:<label_id>` with a uniqueness assert; the streets API's `user_ids`
  (fetched 2026-12-12) gives each street's auditors. 544 streets list an expert.

## Method (thresholds fixed before any agreement was computed)

- **Join, per side:** sample each PS street every 10 m. At each sample, take the nearest inventory line within 25 m
  that runs within 30 degrees of the street and lies at least 2 m to that side (crosswalks and unknown lines
  ignored). This is the census's parallel-footway test with a 25 m radius instead of 20 m, because the inventory
  draws gap lines where a sidewalk would be, which on arterials can be more than 20 m from the centreline.
- **Inventory call:** a side is called when at least half its samples hit. It is *absent* when `X`/`WP` samples are
  the majority of its hits, else *present* (`S`/`MUP`).
- **Truths:**
  - `ps_presence`: PS's per-side verdict, absent vs present (unknown dropped).
  - `expert`: on streets whose `user_ids` include Jon or Mikey, absent if the side has an expert NoSidewalk label,
    else present.
  - `validated`: absent if the side has a validated-correct NoSidewalk label; present if audited with no NoSidewalk
    label at all.
- Nothing here trains or tunes a model, so there is no split; reading Columbus's truth now does not spend a test set
  for any arm. Any Phase 1 model scored on Columbus should still get a pre-registered split.

## Results

| Truth | sides with truth (absent) | inventory call coverage | TP / FN / FP / TN | kappa | agreement | absent precision | absent recall |
|---|---|---|---|---|---|---|---|
| **Expert** | 1,088 (401) | 0.90 | 333 / 55 / 61 / 526 | **0.752** | 0.881 | 0.845 | 0.858 |
| Expert, absent needs 2+ expert labels (sensitivity) | | | 218 / 33 / 61 / 526 | 0.741 | | | |
| PS verdict | 3,321 (1,476) | 0.92 | 947 / 425 / 44 / 1,645 | 0.682 | 0.847 | 0.956 | 0.690 |
| Validated labels | 1,995 (50) | 0.91 | 32 / 14 / 67 / 1,711 | 0.421 | 0.956 | 0.323 | 0.696 |

TP = both absent. The validated row has only 50 absent sides, and its "present" class is "audited without any
NoSidewalk label", so its low precision mostly says that few absent sides were ever validated.

### By road class

| Truth | Class | sides scored | TP / FN / FP / TN | kappa | absent precision | absent recall |
|---|---|---|---|---|---|---|
| Expert | residential | 719 | 325 / 48 / 51 / 295 | 0.724 | 0.864 | 0.871 |
| Expert | arterials (primary, secondary, tertiary) | 248 | 8 / 7 / 10 / 223 | 0.448 | 0.444 | 0.533 |
| Expert | primary | 58 | 0 / 1 / 0 / 57 | 0.0 | – | 0.0 |
| Expert | secondary | 66 | 3 / 2 / 0 / 61 | 0.735 | 1.0 | 0.6 |
| Expert | tertiary | 124 | 5 / 4 / 10 / 105 | 0.358 | 0.333 | 0.556 |
| PS | residential | 2,137 | 891 / 319 / 38 / 889 | 0.672 | 0.959 | 0.736 |
| PS | arterials | 916 | 56 / 106 / 6 / 748 | 0.446 | 0.903 | 0.346 |
| PS | primary | 260 | 17 / 26 / 1 / 216 | 0.51 | 0.944 | 0.395 |
| PS | secondary | 199 | 6 / 25 / 0 / 168 | 0.288 | 1.0 | 0.194 |
| PS | tertiary | 457 | 33 / 55 / 5 / 364 | 0.461 | 0.868 | 0.375 |
| both | unclassified / service | 8 / 0 | inventory calls 11% / 0% of these sides | | | |

### Where they disagree

- **Inventory present, PS absent (425 sides):** 132 rest on a single crowd label and 271 on at most two; 180 have at
  least one absent inventory segment along the side. PS's verdict turns a whole side absent from one label, so these
  are mostly partial sides, the failure #209 found in Laurens.
- **Inventory absent, expert present (61):** 59 are PS-absent and 53 carry crowd NoSidewalk labels. Here the expert
  truth is the likely error (the expert audited part of the street, or not that side).
- **Inventory present, expert absent (55):** 22 rest on one expert label, 33 have a 20%+ absent inventory share:
  partial sides again. Example: [`columbus-oh:17478`](https://sidewalk-columbus.cs.washington.edu/explore?streetEdgeId=17478)
  (East Linden, 546 m), both sides with about half `S` and half `X` segments, one expert label per side and 113-121
  crowd labels.
- **Worn Path:** the longest expert disagreements around the Ohio State campus
  ([`columbus-oh:26849`](https://sidewalk-columbus.cs.washington.edu/explore?streetEdgeId=26849),
  [`36580`](https://sidewalk-columbus.cs.washington.edu/explore?streetEdgeId=36580),
  [`35056`](https://sidewalk-columbus.cs.washington.edu/explore?streetEdgeId=35056)) are sides the inventory codes
  as `WP`; PS calls them absent and experts left them unlabelled. Whether a worn path is a NoSidewalk is a labelling
  rule question.

Links open PS Explore (`/explore?streetEdgeId=<id>`), which starts an audit session for whoever is signed in.

## Verdict for Phase 1

Columbus can be the second truth city, on these terms:

1. **Truth unit = inventory segment per side**, not PS's whole-side verdict. The inventory resolves where along a side
   a sidewalk ends, which is #212's profile unit and what PS cannot provide.
2. **Headline on residential streets** (kappa 0.72 against experts); report arterials separately and flag them.
3. **PS verdict and expert labels as cross-checks**, not as the truth, in Columbus.
4. **Before relying on it:** confirm the licence on the item page, and find a survey date (ask MORPC), because the
   imagery PS and the arms see is 2022 onwards and the inventory's date is unknown.

## Caveats

- One area: Linden, Downtown and the OSU campus. Columbus's PS deployment does not reach the suburbs the inventory also
  covers.
- The join's thresholds (25 m, 30 degrees, 2 m, half the samples) were fixed before scoring and not tuned. A side with
  no inventory line within 25 m gets no call (8%).
- "Expert-audited" comes from the street's `user_ids`; it does not prove the expert walked both sides end to end.
- The inventory is not field verified; it was digitised, so it shares imagery-era blind spots with any aerial or
  street-view truth.

## Replication

```bash
V=<venv with numpy pandas requests>
$V scripts/nosidewalk_columbus_inventory.py fetch --inv-dir docs/nosidewalk-phase0/columbus/cache/inventory
$V scripts/nosidewalk_columbus_inventory.py join --inv-dir docs/nosidewalk-phase0/columbus/cache/inventory
```

## Where each number lives

All under `docs/nosidewalk-phase0/columbus/`.

| Number | File and key |
|---|---|
| Per-side inventory hits, call, PS verdict, label counts, truths | `faces.csv` |
| Inventory STATUS x TYPE counts in the bbox | `results.json` `inventory_status_type_counts_in_bbox` |
| Coverage, call counts, worn-path sides, expert-audited streets | `results.json` `inv_call_counts`, `sides_with_worn_path`, `expert_audited_streets` |
| Agreement tables, overall and by class | `results.json` `ps_presence`, `expert_truth`, `validated_truth` (`all`, `by_way_type`) |
| Mixed (partial) sides | `results.json` `mixed_sides` |
| Disagreement counts and examples | `results.json` `expert_disagreements_by_way_type`, `expert_disagreement_examples` |
| Arterial pooling, the 2+ label sensitivity, the 425 / 61 / 55 breakdowns, side asymmetry, date counts | computed from `faces.csv` and the cached pages (one-off, recorded here) |
| Raw inventory pages with sha256 (git-ignored) | `cache/inventory/page_*.json`, `cache/inventory/fetch_meta.json` |
