# Massachusetts pilot: the Cambridge GSV pano list (#220)

Part of [#220](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220), the shared
Massachusetts pilot with the crosswalk track. Jon approved the pilot on 2026-12-12; Cambridge is the
calibration town and Worcester the volume town. This step builds a **pano list only**: no imagery was
downloaded and no paid API was called.

Scripts: `scripts/ma_pilot_panolist.py` and `scripts/ma_pilot_crosswalk_cover.py` (fetch and write),
`scripts/ma_pilot_core.py` (the pure steps; tests in `tests/test_ma_pilot.py`). Data:
`docs/data/ma_pilot/cambridge/`.

## Status: nothing here is truth yet

- **No photo has been compared with a MassDOT width.** What a 0 means, and whether a width means a
  sidewalk, is unknown until the 150 calibration views are rated. Until then, use none of this as labels,
  ground truth or a test set.
- **The left/right convention is unverified.** `Lt`/`Rt` are assumed to be left/right in the direction of
  increasing measure ("Side convention" below).
- **The crosswalk layer is a model's output, not a survey** ("Crosswalk coverage fill" below).
- **Do not call Cambridge unseen.** Whether models trained on Project Sidewalk labels have met its streets
  or labels has not been checked.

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
   measure overlap, if that event covers at least half of the row (`MIN_OVERLAP = 0.5`). Its
   `Lt_Sidewlk`/`Rt_Sidewlk` are the widths used; without such an event the row is `not_coded`.
   - Why one half: the best overlaps fall in two groups, 13 rows at 0.000 to 0.001 and 3,081 rows at 0.991
     or more. Any threshold between them gives the same join.
   - Joining the other way round, each layer-4 event to its best Cambridge row, is wrong. A long event
     that only touches the town would bring its whole length in (I-93 events did, at first).
   - The segment id is `route_id:from-to` (measures in miles). The layer-4 OBJECTID is kept beside it,
     because layer-4 `Event_ID` is not unique (below) and OBJECTIDs change on a republish.
3. **Match.** Each pano goes to its nearest Cambridge segment within 25 m (EPSG:26986, metres).
4. **Thin.** Newest capture first, a pano is kept only if no kept pano on the same segment lies within
   12 m along it. This holds per segment only: across segments, 917 pairs of listed panos are within 12 m
   of each other, and 7 within 6 m.
5. **Road class** (`road_class`), in this order:

   | Class | Rule |
   |---|---|
   | `ped_bike_path` | Route_System `B` or Facility 12 |
   | `unknown` | no FFC (2 ramp stubs, 2.3 m in all, no pano) |
   | `limited_or_ramp` | FFC 1–2, full access control, a ramp facility, or Route_System `R` |
   | `arterial` | FFC 3–4 |
   | `collector` | FFC 5–6 |
   | `local_private` | local, jurisdiction `0` (unaccepted by the city) or `H` (private), or facility 14 (no such row here) |
   | `local_public` | every other local, including 50 rows with no jurisdiction on file (32 panos, 27 of them `not_coded`; none in the sample) |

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
| **After 12 m thinning** | **11,599** |
| Added for crosswalks (last section) | 118 |
| **The list** | **11,717** |

The 25 m match drops most panos because the snapshot's grid is a rectangle (45.7 km²), which covers
parts of Boston, Somerville, Watertown and Arlington.

The Cambridge network is 3,292 Road Inventory rows, 323.5 km. 3,081 of them have a layer-4 match, each
covering 99% or more of the row. Where both sources have both widths, they agree on 3,021 of 3,030 rows.
The tables below count the 11,599 thinned panos; the 118 added ones have no segment, date or class.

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
| both_present | 2,081 | 192.2 | 8,250 |
| one_0 | 266 | 29.5 | 1,096 |
| both_0 | 683 | 69.3 | 1,590 |
| not_coded | 262 | 32.5 | 663 |

Panos by class × coding:

| | both_0 | one_0 | both_present | not_coded |
|---|---|---|---|---|
| arterial | 272 | 882 | 2,152 | 173 |
| collector | 3 | 0 | 1,211 | 7 |
| local_public | 170 | 145 | 4,725 | 165 |
| local_private | 556 | 60 | 151 | 90 |
| limited_or_ramp | 134 | 9 | 11 | 8 |
| ped_bike_path | 455 | 0 | 0 | 220 |

The kept panos are recent: 8,007 (69%) were captured in 2024–2026, 7,104 of them in 2026, and 583
were captured in 2015 or earlier.

### Correction of 2026-12-27

The first version gave a row the widths of any event that touched it, however little. 13 rows (7 of them
over 30 m, the longest 584 m; 44 listed panos) had taken the widths of an event covering 0.1% of the row or
less. None has a width of its own in the Road Inventory. They are now `not_coded`, in the segments file
and in the sidecar.

- The change was derived from the committed `l4_overlap_frac` column alone. MassDOT was not queried again.
- `cambridge_overlap_correction.json` lists the 13 rows with their former values.
- Counts that follow from the two files were recomputed. The snapshot and MassDOT counts are as first written.
- No calibration view is on any of the 13 rows, and the 150 views are unchanged.
- The 118 crosswalk-fill coordinates were rounded to 7 decimals, like the rest of the list.

## What MassDOT's zero may mean: the coding is not uniform

These are readings of the coding, not checked against photos.

- **The earlier "41% both zero" counted the wrong set.** Over the 4,178 layer-4 events in the
  snapshot's bounding box, 1,722 (41%) are both 0. Many of those lie outside Cambridge. Within
  Cambridge it is 683 of 3,292 rows (21%, 69.3 km).
- **Zero follows jurisdiction, not the street.** It is set on 507 of 621 coded segments the city has
  not accepted (jurisdiction `0`, 82%). On city-accepted streets (jurisdiction `2`) it is 69 of 2,115 coded
  (3.3%).
- **Zero on unnamed ways probably means "not collected".** 243 unnamed segments (32.5 km) are both 0,
  one has a width, and 112 have none. Those are driveways, lot aisles and private ways. Treat their 0 as "not
  collected", not as "no sidewalk".
- **Zero on limited access is probably "not applicable".** On Route 2 (Concord Turnpike), the Leverett
  Connector and the Tobin Bridge ramps, 0 is plausible, and the street needs no sidewalk.
  `limited_or_ramp` is 36 of 45 both-0 segments.
- **DCR parkways mix the two.** Greenough Boulevard (17 segments, 2.2 km), Memorial Drive, Edwin H Land
  Boulevard and Alewife Brook Parkway carry both-0 stretches. They are DCR roads (jurisdiction `3`),
  some of them next to riverside paths. Whether 0 there means "no sidewalk" or "a path, not a
  sidewalk" is what the calibration must tell.
- **Some zeros look wrong.** City-accepted streets coded both 0 include stretches of Cambridge Street
  (600 m: 570 m `arterial`, 29 m `local_public`), CambridgePark Drive, New Street and Acorn Park. The
  `local_public` and `arterial` both-0 cells in the sample cover such streets.
- **A one-sided zero on a main road is usually the median side.** MassDOT carries a divided road as two
  routes, such as `US3 NB` and `US3 SB`, each with its own `Lt`/`Rt`. Of the 189 one-0 rows on numbered
  routes (`N`, `SR`, `US`), 187 have the zero on the left; on local routes it is 39 left, 35 right. On 98
  one-0 rows a listed pano of the opposite direction is near enough to tell, and on 91 of them it lies on
  the zero side. There the 0 says "no sidewalk on the median", not "a sidewalk is missing".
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
- **Side convention (an assumption, unverified).** `Lt`/`Rt` are taken as left/right in the direction of
  increasing measure. The M values rise along the drawn vertex order on all 3,292 Cambridge rows, so
  that direction is the drawn one.
  - The median pattern above fits the assumption: traffic keeps right, so the opposite carriageway is on
    the left, and that is where the zeros are. This is indirect, and it says nothing about undivided streets.
  - The calibration's `present_on_one_0` cell tests it directly: if Lt/Rt were swapped, those sides
    would rate absent.

## Storage estimate

The list holds 11,717 panos. At about 10 MB per 16384×8192 GSV pano (panorama-tools `docs/ops.md`:
"One 16384×8192 pano is 512 tile requests and ~10 MB"), that is **about 117 GB (109 GiB)**. The 150
calibration panos are about 1.5 GB. These are
upper estimates, because some pre-2016 captures (583 panos are 2015 or older) are served at a lower
resolution. Depth artifacts are small next to that. Dropping the `ped_bike_path` and `not_coded` panos
(1,118 distinct) would save about 11 GB.

## The download command (not run)

The calibration check needs only its own 150 panos:

```bash
python3 DownloadRunner.py unused.invalid <store>/cambridge-ma-calibration \
    -c cambridge_calibration_panos_dl.csv --skip-depth
```

The full list is for later, if the check passes. From a checkout of sidewalk-panorama-tools. The host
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

The sample was drawn on 2026-12-12 and is frozen: `ma_pilot_panolist.py` keeps the file unless
`--redraw-sample` is given. What has been checked offline:

- The seeded draw, repeated from the sidecar with the 13 corrected rows put back, gives the same 150 views
  with the same values.
- Every heading, width, class and coding follows from the view's sidecar and segment rows.
- The segment bearings agree with the panos' own coordinates. 139 views have another listed pano on the
  segment within 60 m, and the direction to it differs from the bearing by 1.1° at the median and by less
  than 90° always, so no bearing is reversed. The other 11 views have no such neighbour.
- Not checked: that MassDOT's `Lt` is the left side, and anything that needs a photo.

The sheet needs the imagery, so it is not built yet. It will use `scripts/review_sheet.py` with
verdicts like `sidewalk`, `no_sidewalk`, `path_not_sidewalk` and `cant_tell`.

98 of the 150 views are on a side coded 0, because the question is whether 0 means "no sidewalk".
Present sides are the control, and `present_on_one_0` also tests the Lt/Rt convention.

| Road class | Side coded 0 | Side with a width | Total |
|---|---|---|---|
| arterial | 31 | 17 | 48 |
| collector | 1 | 10 | 11 |
| local_public | 27 | 14 | 41 |
| local_private | 25 | 9 | 34 |
| limited_or_ramp | 14 | 2 | 16 |
| **Total** | **98** | **52** | **150** |

The same views by stratum:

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
- **Some zero sides face a median.** At least 15 of the 98 zero views look at the opposite carriageway
  (11 arterial, 2 `local_public`, 2 `limited_or_ramp`): `faces_median` in
  `cambridge_calibration_view_sides.csv`. It is a lower bound, because it is found from listed panos only,
  and `unknown` does not mean undivided. All 16 arterial `zero_on_one_0` views are left sides of numbered
  routes, so most or all of them may be medians. Such a view cannot show a missing sidewalk, and the
  sidewalk across the road may be visible in it. Rate them, but report them apart.
- **What is not sampled.** Paths (`ped_bike_path`) are left out, because a path is not a street.
  `not_coded` segments are left out too.
- **Some views are near a segment end.** 33 of the 150 panos are within 10 m of one, where a view to the
  side may look down a cross street. Those may need `cant_tell`.
- **Reading the result.** Absence precision of a 0 code, per class, with Wilson intervals. With 25–31
  zero sides per main class, an interval is about ±0.15, which is enough to tell "0 means none" from
  "0 often means not collected". It is not enough for a fine estimate.

## Files

| File | sha256 | What |
|---|---|---|
| `cambridge_panos_dl.csv` | `d0dbb3dff71c2b1f6dba9641afa549f6ecefe16d2a7672a0400261875383ec38` | DownloadRunner `-c` list: `pano_id,source,lat,lng` (11,717 rows: the sidecar's 11,599, then the fill's 118) |
| `cambridge_calibration_panos_dl.csv` | `dd604311335c0cf6df11a0965328f5d0d3ba940a8f17ab024c0f6e5d5b5f4d64` | The same format, only the 150 panos of the calibration sample |
| `cambridge_panos_sidecar.csv` | `9fd13842a2b2346e59339a37a22e3404a3dfd563a2ec5b0cb08feb79b405365b` | Per thinned pano: lat, lon, capture date, segment, widths, coding, class, FFC, distance, bearing |
| `cambridge_segments.csv` | `ea090e9ac9e19ff62fa3e8f8b009f1f326a859dce803f96902437e2de55c74bb` | Per Road Inventory row: layer-4 and Road Inventory widths, class, jurisdiction, length |
| `cambridge_calibration_sample.csv` | `ac436a87edd0eff18c2720161d1d62143544d09ba43e2711ba6c7c0ca298e8ef` | The 150 side views |
| `cambridge_calibration_view_sides.csv` | `8d0c33ee5e1988245962893a015ccc1a39f3840aaff0e481e66900d5295dce7b` | Per side view: which side the opposite carriageway is on, and whether the view faces it |
| `cambridge_panos_crosswalk_fill.csv` | `70c2b221ad6be593cb724f8bea56d192e21459d0da0e8c22dbb8629567029756` | The 118 panos added for crosswalks |
| `cambridge_crosswalk_shortfall.csv` | `2246fe81510bf33003cf922bcfce3118da423e3b257b96fd2559cccf45517917` | The 182 crosswalk centroids the thinned list missed |
| `cambridge_overlap_correction.json` | | The 13 corrected rows and their former values |
| `cambridge_crosswalk_cover.json` | | Crosswalk coverage counts |
| `cambridge_counts.json` | | Counts, query provenance, input sha256s |

To reproduce, use a scratch venv with `geopandas pandas requests`, not the repo's `.venv`:

```bash
python scripts/ma_pilot_panolist.py --town cambridge --city-code 49 \
    --snapshot-city-id cambridge--massachusetts--united-states --run-date 2026-10-15
python scripts/ma_pilot_crosswalk_cover.py --town cambridge --massdot-town CAMBRIDGE

# Only the lists that follow from the committed files (no network, no pandas):
python scripts/ma_pilot_core.py docs/data/ma_pilot/cambridge cambridge
```

Both scripts write the `-c` list from the sidecar plus the fill, so they can run in either order and be
repeated. The corrected files have not been compared with a fresh run, which needs the cache or the network.

A re-run reads the cache. `--refresh` re-queries MassDOT, whose current rows can change.

## Next

1. Download the 150 calibration panos only.
2. Build the calibration sheet from the sample, and rate it.
3. If 0 and the left/right convention hold up on named, city-accepted streets, decide whether to download
   the full list and use MassDOT as auto-labels there, medians excluded. Treat unaccepted
   or unnamed ways and limited access as not collected or not applicable.
4. Repeat for Worcester (Road Inventory City code to look up).

## Crosswalk coverage fill (for the shared pilot)

**These polygons come from a model, not a survey.** The layer was recorded, when it was queried on 2026-12-12, as the output of a YOLOv8-OBB detector run on 2019 and 2021 aerial photos, and each polygon carries a confidence score (`Conf_Score`). MassDOT's own description was not read again for this revision. They can hold false and missing crosswalks, and the streets may have changed since. Here they only decide which panos to add. They are not crosswalk truth.

The crosswalk track asked that every MassDOT crosswalk polygon in the town have at least one listed pano within 15 m of its centroid. `scripts/ma_pilot_crosswalk_cover.py` checks this against MassDOT `Assets/Crosswalk_Poly` (`TOWN='CAMBRIDGE'`, queried 2026-12-12). Where a centroid falls short, it adds the nearest official-Google pano from the same tracker snapshot, provided that pano is within 15 m.

| | Count |
|---|---|
| Polygons | 2,709 |
| Covered by the thinned list | 2,527 |
| Short | 182 (98 Intersection, 74 "Internal, etc.", 6 Midblock, 3 Driveway, 1 TBD) |
| Filled from the snapshot | 122, adding 118 panos (list now 11,717) |
| Uncovered: no snapshot pano within 15 m | 60 (29 "Internal, etc.", i.e. parking lots and campuses; 24 Intersection; 4 Midblock; 2 Driveway; 1 TBD) |

The 60 uncovered centroids are listed in `cambridge_crosswalk_shortfall.csv` (`filled = False`). The snapshot is a 20 m grid sample, so some may have a Google pano that the snapshot did not keep. The added panos are in `cambridge_panos_crosswalk_fill.csv` and at the end of `cambridge_panos_dl.csv`; the nearest pano is taken whatever its age. Coverage is measured against the thinned list (the sidecar), so a re-run gives the same files.
