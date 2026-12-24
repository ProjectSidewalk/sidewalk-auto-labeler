# Prospective test of the frozen E1 Crosswalk gate on GSV: St. Louis and Teaneck (pre-registration)

Written 2026-12-08 by Claude Opus 5.5 (`claude-opus-5-5`), before any area was drawn, any detection was run, or any
image of either city was looked at. Any later change is recorded below as a dated amendment, never edited in place.

## Question

The E1 gate (our own street-scene segmenter as a Crosswalk send gate) was frozen on Juneau (GSV pixels from the PS
pano store): precision 0.958 keeping 0.967 of real crosswalks. Does it hold on two new GSV Project Sidewalk cities,
St. Louis MO and Teaneck NJ, rated blind and prospectively?

## Frozen, not changed here

- **Detector:** crosswalk_s4, `main.py --types Crosswalk --crosswalk-checkpoint <s4 .pth>` (sha256 ebad379b...).
  Sendable = confidence >= 0.23, outside the 49 deg rig mask, inside the 5.625 deg range gate.
- **E1 gate (frozen 2026-12-08 ~05:35Z, see `docs/overnight_crosswalk_20261208/RESULTS.md`):**
  `facebook/mask2former-swin-large-mapillary-vistas-semantic` at revision
  4772b6bf101d91f2534c106dc524d906aeb3c68a; classes 8 + 23; six 90 deg views at yaws 0..300, pitch -30 deg,
  1024 x 1024, source capped at 4096 px; projected to a 2048 x 1024 pano mask (OR over views); **keep iff a
  crosswalk pixel lies within 0.02 in (x/W, y/H), x wrapped.** Code `scripts/overnight_20261208/vistas_pano_gate.py`.
  The only change this study makes to that script is a GSV fetch path (`--fetch-gsv`); the segmentation and the
  distance code are untouched.

## 1. Areas, chosen without looking at imagery

- Population: each city's Project Sidewalk regions, `GET <server>/v3/api/regions` (St. Louis 14 wards, Teaneck 23
  neighbourhoods). The responses are saved beside this file with their sha256.
- Seed **20261208**. Region ids sorted ascending; order = `random.Random(20261208).sample(ids, len(ids))`.
- Walk the order; scan each region alone with `main.py --scan-only` (GSV, no model, no image download) and add its
  pano count. Stop as soon as the cumulative count is >= 2,000.
- **Cap rule:** a region whose whole count would take the cumulative count above 4,000 is subdivided instead: a
  500 m x 500 m grid (local equirectangular metres, origin at the region's bbox south-west corner), cells clipped
  to the region; the cells holding >= 1 scanned pano, sorted by (row, col), are ordered by
  `random.Random(20261208 + region_id).sample(...)` and added until the cumulative count is >= 2,000.
- Area = FeatureCollection of the chosen regions or clipped cells (main.py dissolves it). A final `--scan-only` on
  the union is the recorded pano count. Script `scripts/crosswalk_gsv_test_20261208/draw_areas.py`.
- Expected: Teaneck regions hold 5-13 km of street, so whole regions; St. Louis wards hold 69-190 km, so the cap
  rule will likely subdivide the first ward drawn.

## 2. Detection and E1, city-wide (klone)

- `main.py <area> --name <city>_gsv_xwalk --types Crosswalk --crosswalk-checkpoint <s4>` (GSV, gap fill on,
  position check as usual), labeler main at 406a2c9 (main.py is unchanged on this branch).
- E1 on every sendable label: `vistas_pano_gate.py --fetch-gsv <repo>` fetches each pano with the labeler's own GSV
  path (streetlevel metadata, `panorama.fetch_panorama`, 4096 x 2048), saves it JPEG q95, segments it.

## 3. Sample

- Population = the sendable labels of the city's run, in file order (line, detection index). Draw
  `random.Random(20261208).sample(population, 90)`: the first 80 are the sample, the last 10 the reserve. Card id
  `<city>:<pano_id>:<det_index>`. No stratification (no static rule on GSV).

## 4. Freeze, before any rating page exists

- E1's distance and keep flag for every sampled card (and the reserve), each `sample.json`'s sha256, the gate
  script's sha256 and the job ids go in `e1_freeze_gsv_2026-12-08.json` beside this file, committed and pushed
  before any page is built. A card whose pano has no pixels gets keep = null (reported, never imputed).

## 5. Rating pages

- Only RampNet's standard page: `score_274.py cards --blind --definition paint_brick`, panos at 4096 x 2048 fetched
  as main.py does, candidates CSV (pano_id, x, y, conf, city, stratum, sample_card_id), 80 cards per city. The
  implementer never opens a crop, pano or page of the sample.

## 6. Primary scoring, after Jon rates

Per city, on the 80 cards: precision as sent (yes / rated yes-or-no, Wilson 95%); **E1 precision** (yes among
E1-kept); **real crosswalks kept** (share of yes cards E1 keeps); labels per 100 panos as sent and after E1
(city-wide). Unsure ratings are reported and left out of the precision. A reserve card replaces a card only when
its pano cannot be rendered. Both cities pooled is a secondary line. Reference: Juneau 0.958 / 0.967.

## 7. City-wide counts

Per city and per GSV capture year: panos, labels as sent (/100 panos), E1 kept (/100 panos), labels without pixels.

## 8. Exploratory only

Human Crosswalk labels from `GET <server>/v3/api/rawLabels?labelType=Crosswalk&filetype=csv`, without the AI user.
Matches: (a) same pano, normalized distance <= 0.05 (x wrapped); (b) the s4 label's flat-ground point
(`geo.detection_ground_point`, 2.6 m camera) within 10 m of a human label. Reported: share of sendable s4 labels with
a human match, and share of in-area human labels with an s4 match, each before and after E1. Descriptive only.

## Amendments

### Amendment 1, 2026-12-08: St. Louis area drawn from a citywide cell grid

- **Reason.** The rule of section 1 put the whole St. Louis sample inside Ward 9, one part of the city. Amended at
  Jon's request, before any imagery was looked at and before any detection or sample existed for either city.
- **New St. Louis rule.** A 500 m x 500 m grid over all of St. Louis's PS regions (local equirectangular metres,
  origin at the south-west corner of the bbox of the union of the 14 region polygons), cells clipped to that union.
  The cells that intersect the union, sorted by (row, col), are ordered by `random.Random(20261208).sample(...)`.
  Walk that order: scan each clipped cell alone with `main.py --scan-only`; a cell with no pano is skipped (so the
  order is a seeded order of populated cells); add each populated cell's count and stop as soon as the cumulative
  count is >= 2,000. Cap 4,000 as before: a cell that would take the cumulative count above 4,000 is skipped. Area
  = FeatureCollection of the chosen clipped cells (properties: cell, the region ids it touches); a final
  `--scan-only` on the union is the recorded pano count. Script: `draw_areas.py --citywide-cells`.
- **Teaneck unchanged.** The first St. Louis draw stays in the record as `areas_st-louis.original.json` and
  `example_geojson/st-louis_gsv_xwalk_2026-12.original.geojson`; the amended draw takes the canonical names.

### Amendment 2, 2026-12-09: E1 is built with the merged send-gate code, on its in-memory pixel path

- **Reason.** The send gate merged into labeler main on 2026-12-09 (PR #206). On the Mapillary rating pages, the
  overnight script's verdicts differed from the merged code's on 5 of 190 cards. The overnight script saves each
  fetched pano as a quality-95 JPEG and segments the saved file; the merged code segments the fetched image in
  memory. Re-encoding the re-fetched panos at quality 95 reproduced the stored files byte for byte, so the JPEG
  step is the whole difference (`docs/crosswalk-send-gate.md`, "Pixels", on main). Jon chose (2026-12-09) to
  evaluate the gate as it ships. This test therefore measures the merged code, not the overnight script.
- **State when written.** Detection had finished for both cities (klone job 43947382; results sha256 Teaneck
  b8539570..., St. Louis 72bf7b09...). No sample had been drawn, no E1 had run on either city, and no image had been
  looked at.
- **Section 2, E1.** Replaced by `python scripts/build_crosswalk_gate.py <run dir>` from a labeler main checkout at
  adcf2b21 (default path: each pano fetched with `sources.gsv.fetch_pano`, as main.py does, and segmented in
  memory; no store, no JPEG). One gate file per city (`crosswalk_gate.json` beside `results.jsonl`) holds the
  verdict of every Crosswalk detection >= 0.23. The rule is unchanged: `crosswalk_gate_v1` is the same segmenter
  revision, classes, views and 0.02 radius as above. Panos the build could not fetch after its retries are listed
  in the gate's `no_pixels`, and their cards get keep = null, as section 4 already says.
- **Section 4, freeze.** `gsv_test.py freeze` reads the two gate files instead of `day2_freeze.py` reading the
  overnight output dir. Same file name and contents per card (e1_dist, e1_keep, missing pixels), plus each gate
  file's sha256 and the GPUs it was built on.
- **Sections 7 and 8** read the same gate files (`gsv_test.py table|human --gate <city>=<file>`).
- **Unchanged:** areas, detection, sample (section 3), rating pages (section 5) and scoring (section 6). The panos
  saved for the rating pages are for display only and play no part in any verdict.

### Erratum, 2026-12-09: Juneau is Mapillary, not GSV

- **Section "Question"** says the gate "was frozen on Juneau (GSV pixels from the PS pano store)". That is wrong:
  Juneau's panos are Mapillary (`imagery_source` in `runs/juneau/manifest.json` and
  `runs/juneau_crosswalk/manifest.json`), as are those of the Rio Linda and Richmond rating pages. This test is
  therefore the gate's first on GSV imagery, a new source as well as two new cities. Found in the closing check of
  PR 214. No rule, sample, verdict or number changes.
