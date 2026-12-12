# Massachusetts pilot: the Cambridge GSV pano list (#220)

Part of [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220), the shared
Massachusetts pilot with the crosswalk track. Jon approved the pilot on 2026-12-12; Cambridge is the
calibration town and Worcester the volume town. This step builds a **pano list only**: no imagery was
downloaded, no paid API was called and no lab host was used.

Script: `scripts/ma_pilot_panolist.py`. Data: `docs/data/ma_pilot/cambridge/`.

## Sources

| Input | Where | Read |
|---|---|---|
| streetscape-tracker GSV snapshot, Cambridge, run 2026-10-15 | [`cities.json.gz`](https://makeabilitylab.cs.washington.edu/public/streetscape-tracker/data/cities.json.gz) (index), then `cambridge--massachusetts--united-states_width_7940_height_5760_step_20_2026-10-15.csv.gz` from the same `data/` directory | 2026-12-12 |
| MassDOT Road Inventory sidewalk events | [Roads/Sidewalks MapServer layer 4](https://gis.massdot.state.ma.us/arcgis/rest/services/Roads/Sidewalks/MapServer/4): `To_Date IS NULL`, envelope = the snapshot's bounds; 4,178 rows in 5 pages | 2026-12-12 15:51 UTC |
| MassDOT Road Inventory (classification) | [Roads/RoadInventory MapServer layer 0](https://gis.massdot.state.ma.us/arcgis/rest/services/Roads/RoadInventory/MapServer/0): `City=49` (Cambridge); 3,293 rows in 4 pages | 2026-12-12 15:51 UTC |
| DownloadRunner `-c` contract | sidewalk-panorama-tools `docs/downloader.md` ("Pre-fetching a city that has no server yet", Options) and `DownloadRunner.fetch_pano_ids_csv` | 2026-12-12 |

sha256 of the inputs as downloaded:

- `cities.json.gz`: `33b5acc52c6d4c102561d815b7ad47468e28d278b5a0d289196b4db4b9fd8b4b`. The index changes daily, and the run
  file below is the stable input.
- Snapshot csv.gz (5,299,775 bytes): `1284e53b4ac743a159903a66f773742088b8619bd28ec87b8186a5190b24d783`.

The MassDOT responses are cached as GeoJSON (WGS84) under `docs/data/ma_pilot/cambridge/cache/`,
which is gitignored. `cambridge_counts.json` records each query's URL, where clause, page count and
time. Every request sent the User-Agent `sidewalk-auto-labeler/ma-pilot`, ArcGIS pages were 1,000 rows,
1.5 s apart, and no key was used.

## Method

1. **Google's own panos only.** The snapshot holds one Street View metadata answer per 20 m grid
   point (columns: streetscape-tracker `docs/architecture.md`). Rows with status `OK` and
   `copyright_info` exactly `© Google` are kept. That is the tracker's own rule
   (`analysis.is_google_copyright`): an exact match, never a substring. They are then deduplicated on
   `pano_id`. The snapshot is a **grid sample** (the newest pano near each point), not every pano
   Google holds, so older captures at the same spot are mostly absent. That suits "newest capture".
2. **Segments.** The unit is a **Road Inventory row in Cambridge**: the inventory is cut at town lines
   and at every attribute change, and each row carries its functional class, facility, access control
   and jurisdiction. Each row gets the current layer-4 event on the same `route_id` with the largest
   measure overlap. Its `Lt_Sidewlk`/`Rt_Sidewlk` are the widths used.
   - Joining the other way round, each layer-4 event to its best Cambridge row, is wrong. A long event
     that only touches the town would bring its whole length in (I-93 events did, at first).
   - The segment id is `route_id:from-to` (measures in miles). The layer-4 OBJECTID is kept beside it,
     because layer-4 `Event_ID` is not unique (below) and OBJECTIDs change on a republish.
3. **Match.** Each pano goes to its nearest Cambridge segment within 25 m (EPSG:26986, metres).
4. **Thin.** Newest capture first, a pano is kept only if no kept pano on the same segment lies within
   12 m along it.
5. **Road class** (`road_class`), in this order:

   | Class | Rule |
   |---|---|
   | `ped_bike_path` | Route_System `B` or Facility 12 |
   | `limited_or_ramp` | FFC 1–2, full access control, a ramp facility, or Route_System `R` |
   | `arterial` | FFC 3–4 |
   | `collector` | FFC 5–6 |
   | `local_private` | local, jurisdiction `0` (unaccepted by the city) or `H` (private) |
   | `local_public` | every other local |

   **Coding** is `both_0`, `one_0`, `both_present`, or `not_coded`. A segment is `not_coded` when it
   has no layer-4 event or a null width.

## Counts

| Step | Panos |
|---|---|
| Snapshot rows (grid points) | 115,022 |
| Rows with status OK | 101,930 |
| Unique panos | 62,029 |
| Unique official-Google panos | 56,083 |
| Within 25 m of a Cambridge Road Inventory segment | 19,747 |
| **After 12 m thinning (the list)** | **11,599** |

The 25 m match drops most panos because the snapshot's grid is a rectangle (45.7 km²), which covers
parts of Boston, Somerville, Watertown and Arlington.

The Cambridge network is 3,292 Road Inventory rows, 323.5 km. 3,094 of them have a layer-4 match, and
3,081 of those overlap it at 99% or more. Where both sources have widths, they agree on 3,021 of
3,042 rows.

| Road class | Segments | km | Panos |
|---|---|---|---|
| arterial | 851 | 87.0 | 3,479 |
| collector | 365 | 27.8 | 1,221 |
| local_public | 1,297 | 119.4 | 5,205 |
| local_private | 568 | 42.0 | 857 |
| limited_or_ramp | 45 | 4.5 | 162 |
| ped_bike_path | 164 | 42.9 | 675 |
| (no class; 0 km) | 2 | 0.0 | 0 |

By FFC, the panos are: Local 6,079; Principal Arterial 2,284; Minor Arterial 1,221; Major Collector
1,221; Freeway/Expressway 130; Interstate 6. The other 658 panos are on segments with no FFC (mostly paths).

| Coding | Segments | km | Panos |
|---|---|---|---|
| both_present | 2,088 | 193.1 | 8,287 |
| one_0 | 267 | 29.5 | 1,096 |
| both_0 | 688 | 69.5 | 1,597 |
| not_coded | 249 | 31.4 | 619 |

Panos by class × coding:

| | both_0 | one_0 | both_present | not_coded |
|---|---|---|---|---|
| arterial | 272 | 882 | 2,156 | 169 |
| collector | 3 | 0 | 1,211 | 7 |
| local_public | 170 | 145 | 4,758 | 132 |
| local_private | 557 | 60 | 151 | 89 |
| limited_or_ramp | 140 | 9 | 11 | 2 |
| ped_bike_path | 455 | 0 | 0 | 220 |

The kept panos are recent: 8,007 (69%) were captured in 2024–2026, 7,705 of them in 2026, and 583
were captured in 2015 or earlier.

## What MassDOT's zero means: the coding is not uniform

- **The earlier "41% both zero" counted the wrong set.** Over the 4,178 layer-4 events in the
  snapshot's bounding box, 1,722 (41%) are both 0. Many of those lie outside Cambridge. Within
  Cambridge it is 688 of 3,292 rows (21%, 69.5 km).
- **Zero follows jurisdiction, not the street.** It is set on 509 of 623 coded segments the city has
  not accepted (jurisdiction `0`, 82%). On city-accepted streets (jurisdiction `2`) it is 70 of 2,120
  (3.3%).
- **Zero on unnamed ways means "not collected".** 243 unnamed segments (32.5 km) are both 0, one has a
  width, and 112 have none. Those are driveways, lot aisles and private ways. Treat their 0 as "not
  collected", not as "no sidewalk".
- **Zero on limited access is "not applicable".** On Route 2 (Concord Turnpike), the Leverett
  Connector and the Tobin Bridge ramps, 0 is right, and the street needs no sidewalk.
  `limited_or_ramp` is 37 of 45 both-0 segments.
- **DCR parkways mix the two.** Greenough Boulevard (17 segments, 2.2 km), Memorial Drive, Edwin H Land
  Boulevard and Alewife Brook Parkway carry both-0 stretches. They are DCR roads (jurisdiction `3`),
  some of them next to riverside paths. Whether 0 there means "no sidewalk" or "a path, not a
  sidewalk" is what the calibration must tell.
- **Some zeros look wrong.** City-accepted streets coded both 0 include stretches of Cambridge Street
  (570 m), CambridgePark Drive, New Street and Acorn Park. These are the `local_public` and `arterial`
  both-0 cells in the sample.
- **Facility codes outside the published domain.** The domain lists 1–14, but 15, 17 and 18 occur
  anyway:
  - 15: 22 segments, all ramps or connectors, all with Route_System `R`;
  - 17: 1 unnamed segment;
  - 18: 10 segments, the Tobin Bridge ramps, with Route_System `US`.

  The script does not rely on those codes. The 15 and 18 segments land in `limited_or_ramp` through
  Route_System `R` or their FFC and access control.
- **The pedestrian fields are empty.** `PedestrianFac` is null on every Cambridge segment and
  `Pd_Fc_Type` is set on 4. Only the widths carry information.
- **Layer-4 `Event_ID` is not unique.** 14 events in the box share 7 ids across different routes, so
  it cannot be a key.
- **Side convention (an assumption, to verify).** `Lt`/`Rt` are taken as left/right in the direction
  of increasing measure. The M values rise along the drawn vertex order on all 3,292 Cambridge rows, so
  that direction is the drawn one. The calibration's `present_on_one_0` cell tests the assumption
  directly: if Lt/Rt were swapped, those sides would rate absent.

## Storage estimate

The list holds 11,599 panos. At about 10 MB per 16384×8192 GSV pano (panorama-tools `docs/ops.md`:
"One 16384×8192 pano is 512 tile requests and ~10 MB"), that is **about 116 GB (108 GiB)**. It is an
upper estimate, because some pre-2016 captures (583 panos are 2015 or older) are served at a lower
resolution. Depth artifacts are small next to that. Dropping the `ped_bike_path` and `not_coded` panos
(1,074 distinct) would save about 11 GB.

## The command for the scraper host (not run)

From a checkout of sidewalk-panorama-tools on the AWS scraper host, with the list copied over. The host
argument is a placeholder: with `-c`, `/adminapi/panos` is never requested.

```bash
# Images only, in 2-hour pieces; each piece resumes from the ledger, so re-run until nothing is left.
python3 DownloadRunner.py unused.invalid <store>/cambridge-ma \
    -c cambridge_panos_dl.csv --skip-depth --max-runtime 120

# Images plus GSV depth: drop --skip-depth and reserve the last 20 minutes of each piece for depth
# (--min-depth-runtime must stay below --max-runtime, or no images download).
python3 DownloadRunner.py unused.invalid <store>/cambridge-ma \
    -c cambridge_panos_dl.csv --max-runtime 120 --min-depth-runtime 20
```

Notes from the downloader docs:

- **No `has_labels` column:** every row downloads, with or without `--all-panos`.
- **No `width`/`height`:** the snapshot does not carry them, so each pano's frame comes from photometa
  (one extra request), and the run prints the documented `WARNING` about records without dimensions.
- **The folder name must equal the deployment's `city_id`** if Cambridge is deployed later. Rename it
  then if needed; the ledgers hold pano ids, not paths.
- `--max-depth-requests N` caps the depth phase's metadata requests if depth needs throttling.

## Calibration sample (written, sheet not built)

`cambridge_calibration_sample.csv` holds 150 side views, one per segment. Only panos within 12 m of
their segment are eligible, and the draw is seeded (`--seed 220`). Each row carries:

- `side` (L/R);
- `side_heading_deg`, the compass heading to look at, which is the segment bearing in measure
  direction, −90° for L and +90° for R;
- the side's coded width and its stratum.

The sheet needs the imagery, so it is not built yet. It will use `scripts/review_sheet.py` with
verdicts like `sidewalk`, `no_sidewalk`, `path_not_sidewalk` and `cant_tell`.

98 of the 150 views are on a side coded 0, because the question is whether 0 means "no sidewalk".
Present sides are the control, and `present_on_one_0` also tests the Lt/Rt convention.

| Road class | zero, both_0 | zero, one_0 | present, one_0 | present, both | Total |
|---|---|---|---|---|---|
| arterial | 15 | 16 | 11 | 6 | 48 |
| collector | 1 | 0 | 0 | 10 | 11 |
| local_public | 15 | 12 | 6 | 8 | 41 |
| local_private | 15 | 10 | 5 | 4 | 34 |
| limited_or_ramp | 12 | 2 | 0 | 2 | 16 |
| **Total** | 58 | 40 | 22 | 30 | **150** |

- **Planned vs drawn.** The plan (`SAMPLE_PLAN` in the script) gave collectors 1 view in each one-0
  cell and `limited_or_ramp` 2 in present-one-0. Cambridge has 1 collector one-0 segment and none near
  enough, and has too few limited-access present sides. Those 4 views moved to arterials in the same
  coding (`refill_for` names the class they stand in for).
- **What is not sampled.** Paths (`ped_bike_path`) are left out, because a path is not a street.
  `not_coded` segments are left out too.
- **Reading the result.** Absence precision of a 0 code, per class, with Wilson intervals. With 25–31
  zero sides per main class, an interval is about ±0.15, which is enough to tell "0 means none" from
  "0 often means not collected". It is not enough for a fine estimate.

## Files

| File | sha256 (this run) | What |
|---|---|---|
| `cambridge_panos_dl.csv` | `ca4ff9eca29c66604ca9d2b8627c9bb1e46667209df17faf935c32e6369d55ab` | DownloadRunner `-c` list: `pano_id,source,lat,lng` (11,599 rows) |
| `cambridge_panos_sidecar.csv` | `62e0c9cb5545206d3b5cda1c3bd6eb73c314c8b663dab3368241866a9e815f2b` | Per pano: lat, lon, capture date, segment, widths, coding, class, FFC, distance, bearing |
| `cambridge_segments.csv` | `83dd3d593703f7621c2b6cccd42c8c0c9f2e0d027188401c65b955a774cb06b3` | Per Road Inventory row: layer-4 and Road Inventory widths, class, jurisdiction, length |
| `cambridge_calibration_sample.csv` | `ac436a87edd0eff18c2720161d1d62143544d09ba43e2711ba6c7c0ca298e8ef` | The 150 side views |
| `cambridge_counts.json` | | Every count above, query provenance, input sha256s |

To reproduce, use a scratch venv with `geopandas pandas requests`, not the repo's `.venv`:

```bash
python scripts/ma_pilot_panolist.py --town cambridge --city-code 49 \
    --snapshot-city-id cambridge--massachusetts--united-states --run-date 2026-10-15
```

A re-run reads the cache. `--refresh` re-queries MassDOT, whose current rows can change.

## Next

1. Scrape the list (command above).
2. Build the calibration sheet from the sample, and rate it.
3. If 0 holds up on named, city-accepted streets, use MassDOT as auto-labels there. Treat unaccepted
   or unnamed ways and limited access as not collected or not applicable.
4. Repeat for Worcester (Road Inventory City code to look up).

## Crosswalk coverage fill (for the shared pilot)

The crosswalk track asked that every MassDOT crosswalk polygon in the town have at least one listed pano within 15 m of its centroid. `scripts/ma_pilot_crosswalk_cover.py` checks this against MassDOT `Assets/Crosswalk_Poly` (`TOWN='CAMBRIDGE'`, queried 2026-12-12). Where a centroid falls short, it adds the nearest official-Google pano from the same tracker snapshot, provided that pano is within 15 m.

| | Count |
|---|---|
| Polygons | 2,709 |
| Covered by the thinned list | 2,527 |
| Short | 182 (98 Intersection, 74 "Internal, etc.", 6 Midblock, 3 Driveway, 1 TBD) |
| Filled from the snapshot | 122, adding 118 panos (list now 11,717) |
| Uncovered: no snapshot pano within 15 m | 60 (29 "Internal, etc.", i.e. parking lots and campuses; 24 Intersection; 4 Midblock; 2 Driveway; 1 TBD) |

The 60 uncovered centroids are listed in `cambridge_crosswalk_shortfall.csv` (`filled = False`). The snapshot is a 20 m grid sample, so some may have a Google pano that the snapshot did not keep. The added panos are in `cambridge_panos_crosswalk_fill.csv` and have also been appended to `cambridge_panos_dl.csv`. Re-running the script adds nothing new, but it overwrites the fill file with an empty list, so keep the committed one.
