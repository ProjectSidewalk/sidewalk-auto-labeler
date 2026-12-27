# Prospective test of the E1 Crosswalk gate on GSV: St. Louis and Teaneck (results)

Written 2026-12-09 by Claude Opus 5.5 (`claude-opus-5-5`), after Jon rated both pages. The plan is
[PREREGISTRATION.md](PREREGISTRATION.md), with Amendments 1 and 2. Nothing below changes that plan.

> **Key takeaways**
> 1. **E1 kept no false positive in either city.** Precision after E1 is 66/66 in Teaneck and 27/27 in St. Louis
>    (pooled 93/93, Wilson [0.96, 1.00]); it removed all 61 false positives. Figure (a); `score.json`,
>    `precision_e1`, `false_positives_removed`.
> 2. **It kept Juneau's share of real crosswalks**: 66/68 and 27/28 (pooled 0.969 against Juneau's 0.967).
>    Figure (b); `score.json`, `real_kept`.
> 3. **The detector alone differs a lot between the cities** (0.86 in Teaneck, 0.36 in St. Louis, mostly brick
>    roads and lane markings); after E1 the two agree. Figure (a), orange; `precision_as_sent`.
> 4. **Counting the 3 unsure cards as wrong** (not pre-registered) still leaves the pooled precision at 0.969,
>    above Juneau's 0.958. Figure (a), hollow diamonds; `precision_e1_unsure_as_no`.
> 5. **Not measured: recall** against all crosswalks in the area, and how to send one label per crosswalk.

![Precision as sent and after E1 per city and pooled, and the share of real crosswalks E1 keeps, with Wilson
95% intervals and the Juneau freeze as dashed reference lines. After E1 every rated city is at 1.0 precision,
and the real-kept shares sit on Juneau's 0.967 line.](fig_precision.png)

*Figure. Does the Juneau-frozen gate hold on two new GSV cities? (a) Precision as sent (orange squares), after E1
(blue dots, pre-registered) and after E1 with unsure counted as not-crosswalk (hollow diamonds); (b) the share of
real crosswalks E1 keeps. Wilson 95% over cards; dashed lines are the Juneau freeze. Regenerate with
`scripts/crosswalk_gsv_test_20261208/figures.py` (reads only `score.json`; data in `fig_precision.csv`).*

## What was tested

**E1** is the Crosswalk send gate: `crosswalk_gate_v1` in labeler main, `scripts/build_crosswalk_gate.py`, and
`docs/crosswalk-send-gate.md`. The crosswalk detector (crosswalk_s4) proposes a label. A separate street-scene
segmenter then looks at the same pano:
- the model is Mask2Former trained on Mapillary Vistas, with its crosswalk classes 8 and 23;
- it views the pano through six 90° views pitched down 30°.

The label is kept only if a pixel the segmenter calls crosswalk lies within 0.02 of it (x/W, y/H). The rule was
frozen on Juneau: precision 0.958, keeping 0.967 of real crosswalks. It was not tuned on either city here.
Juneau's panos are Mapillary, so this is the gate's first test on GSV imagery, a new source as well as two new cities
(the pre-registration said otherwise; see its erratum of 2026-12-09).

- **Freeze.** Each city's 80 cards were drawn at random from its sendable labels (confidence ≥ 0.23, rig mask,
  range gate). Their E1 verdicts were frozen and pushed (commit aa1718d) before any rating page existed.
- **Rating.** Jon rated the cards blind, on the standard `score_274.py cards --blind --definition paint_brick`
  page.
- **Unsure cards.** Unsure ratings are reported and left out of every precision. No card needed the reserve.

## Primary result (section 6)

| | Precision as sent | **Precision after E1** | **Real crosswalks E1 keeps** | FPs E1 removes | Unsure |
|---|---|---|---|---|---|
| Teaneck | 68/79 = 0.861 [0.77, 0.92] | **66/66 = 1.000 [0.94, 1.00]** | **66/68 = 0.971 [0.90, 0.99]** | 11/11 | 1 |
| St. Louis | 28/78 = 0.359 [0.26, 0.47] | **27/27 = 1.000 [0.88, 1.00]** | **27/28 = 0.964 [0.82, 0.99]** | 50/50 | 2 |
| Pooled (secondary) | 96/157 = 0.611 [0.53, 0.68] | **93/93 = 1.000 [0.96, 1.00]** | **93/96 = 0.969 [0.91, 0.99]** | 61/61 | 3 |
| Juneau (reference) | | 0.958 | 0.967 | | |

**Sensitivity (not pre-registered; added 2026-12-09 after review 1).** All 3 unsure cards are E1-kept. Counted as
not-crosswalk, precision after E1 is Teaneck 66/67 = 0.985 [0.92, 1.00], St. Louis 27/29 = 0.931 [0.78, 0.98] and
pooled 93/96 = 0.969 [0.91, 0.99]. The pooled worst case is still above Juneau's 0.958. Source: `score.json`,
`precision_e1_unsure_as_no`.

Brackets are Wilson 95% intervals over cards. Cards from one pano are not independent:
- Teaneck's 80 cards come from 75 panos, and St. Louis's from 67.
- St. Louis's 23 brick-road false positives come from 16 panos.

So the intervals are somewhat narrower than the data justify.

**Reading.** On GSV, E1 kept no false positive in either city. It also kept as many real crosswalks as it did on
Juneau. The detector alone differs a lot between the two cities: 0.86 in Teaneck, 0.36 in St. Louis. After E1, the
two cities agree.

### The cases E1 got wrong, or that were close

- **Real crosswalks E1 dropped (3):**
  - `teaneck:QlMeA62sSblabdyMX1lIKA:1` (confidence 0.519): nearest crosswalk pixel at 0.024, just outside 0.02.
  - `teaneck:xCo8HRfHvHqG7-6zIlFknA:4` (confidence 0.230): nearest crosswalk pixel at 0.037. Jon's note: "Crosshair
    falls just outside the actual crosswalk but yellow captures it". The yellow is the page's detection outline.
  - `st-louis:gSS59GWEE9yEwJ2clcHXYA:0` (confidence 0.456): no crosswalk pixel anywhere in the pano.
- **Unsure (3), all kept by E1:**
  - `teaneck:SWS0CctSmbANWGn38WhyPA:3`: "I would say yes if forced to vote".
  - `st-louis:vzl-8_ZJ6b7K_1SeWVo1jw:0`: a very faint crosswalk, with the crosshair on the stop line.
  - `st-louis:m_MrfMd5I5xQzlW5YSznxg:2`: no note.

### What the detector's false positives were (Jon's notes)

E1 removed every one of these. They describe the raw detector, not what would be sent.

| St. Louis (50) | n | Teaneck (11) | n |
|---|---|---|---|
| Brick road or alley | 23 | Text painted on the road ("YIELD", "ONLY", "MPH 25", no-park) | 4 |
| Bike lane, turn lane, markings parallel to the road | 13 | Parking-lot stripes | 3 |
| Road blemishes or debris | 5 | Snow on a road or driveway | 2 |
| Rail track | 3 | Double yellow line | 1 |
| Driveway, plain road, stairs, "STREET CALM" paint, white curb, no note | 6 | Car | 1 |

In St. Louis the false positives have lower confidence than the real crosswalks (median 0.36 vs 0.59). They also
sit lower in the pano (median y 0.64 vs 0.55), so they are closer to the camera.

## City-wide counts (section 7)

| | Panos | Labels as sent | /100 panos | E1 kept | /100 panos | Without pixels |
|---|---|---|---|---|---|---|
| Teaneck | 3,039 | 1,624 | 53.4 | 1,376 | 45.3 | 0 |
| St. Louis | 2,103 | 873 | 41.5 | 332 | 15.8 | 0 |

Rows by GSV capture year are in [citywide_counts.json](citywide_counts.json). Most years have too few panos to read
anything into them. The two big years per city, 2025 and 2026, keep the same pattern as the city totals:
- Teaneck keeps 0.92 and 0.83 of its labels;
- St. Louis keeps 0.16 and 0.44.

These counts are per-view labels, not crosswalks. Each crosswalk is labelled several times, from neighbouring panos
and more than once per pano (the clustering session's finding, SidewalkWebpage#6117). They must not be read as a
crosswalk inventory.

## Human Crosswalk labels (section 8, exploratory, descriptive only)

Human labels come from `rawLabels?labelType=Crosswalk`, without SidewalkAI. Teaneck's were pulled 2026-12-08 and
St. Louis's 2026-12-09.

| | Human labels in area | s4 labels within 10 m of a human label, as sent → after E1 | Human labels in area within 10 m of an s4 label, as sent → after E1 |
|---|---|---|---|
| Teaneck | 657 | 0.873 → 0.962 | 601 → 596 (0.915 → 0.907) |
| St. Louis | 50 | 0.313 → 0.723 | 47 → 47 (0.94 → 0.94) |

These shares move the same way as the rated precision. They are not a precision, because human coverage of
either area is incomplete. Same-pano matches are rare, because human labels sit on different panos: 113 human
labels lie on Teaneck run panos and 10 on St. Louis run panos. The full output is in
[human_labels_exploratory.json](human_labels_exploratory.json).

## What this does and does not settle

- **Settled.** On two new GSV cities, rated prospectively, E1 as it ships held Juneau's precision and kept the
  same share of real crosswalks.
- **Not settled: how to send.** Crosswalk sends stay on hold pending the clustering work: one label per
  crosswalk, against today's several per-view labels. That work is SidewalkWebpage#6117 and labeler#210/#211.
  Any send needs Jon's clearance of the exact plan.
- **Not settled: recall.** Recall against all crosswalks in the area was not measured; "real crosswalks kept" is
  measured only among the detector's own labels.

## Jon's decisions in this study

| Date | Decision |
|---|---|
| 2026-12-08 | The gate's segmenter (Mask2Former trained on Mapillary Vistas) may be used in the send path |
| 2026-12-08 | Redraw St. Louis from a citywide cell grid rather than one ward (Amendment 1), before any imagery or detection |
| 2026-12-09 | Evaluate the gate as it ships: the merged in-memory pixel path, not the overnight script's JPEG path (Amendment 2), before any sample or E1 run |
| 2026-12-09 | Crosswalk sends stay on hold while the clustering work settles how to send (one label per crosswalk) |
| 2026-12-09 | The 160 verdicts and notes in `ratings_<city>.csv`, rated blind on the standard page; 3 cards rated unsure |

## Replication

All paths are relative to the repo root. In-repo:
- the gate files (`crosswalk_gate_<city>.json`; sha256s match the freeze);
- the samples and candidate lists;
- the run records (`runs/<city>_gsv_xwalk/`: area, manifest, position check).

**On the lab share**, everything else: `/projects/makeabilitylab/RampNet/archives/crosswalk_gsv_test_2026-12/`.
- **Archive file:** `xwalk-gsv-test-2026-12.tar`, 387 MB, sha256 `a72c8057b3e25b7452458153212309a08dfb9f48c0edc5c4706b9c689c9ca43d`.
- **Rating pages, as rated:** self-contained, with the crops embedded.
- **The GSV panos they were cut from.** GSV does not re-fetch byte-exactly, so the panos are kept.
- **City-wide data:** `results.jsonl` for both cities, the gate caches, and the klone sbatch files and logs.
- **The `rawLabels` pulls:** Teaneck sha256 `6f551d12...`, St. Louis `66afa358...`.
- **The Mapillary rating pages behind PR 206.**

Each file is listed in the archive's README and SHA256SUMS. With `<A>` the unpacked archive:

```bash
D=docs/crosswalk_gsv_test_20261208
# results.jsonl for both cities: tar xf <A>/klone_run.tar (runs land in repo-rio-linda/runs/<city>_gsv_xwalk/)
python scripts/crosswalk_gsv_test_20261208/score.py --freeze $D/e1_freeze_gsv_2026-12-08.json \
    --ratings teaneck=$D/ratings_teaneck.csv --ratings st-louis=$D/ratings_st-louis.csv --out $D/score.json
python scripts/crosswalk_gsv_test_20261208/figures.py --dir $D   # fig_precision.{png,svg,csv}, from score.json only
python scripts/crosswalk_gsv_test_20261208/gsv_test.py table \
    --gate teaneck=$D/crosswalk_gate_teaneck.json --gate st-louis=$D/crosswalk_gate_st-louis.json \
    --city teaneck=<teaneck_gsv_xwalk/results.jsonl> --city st-louis=<st-louis_gsv_xwalk/results.jsonl> \
    --out $D/citywide_counts.json
python scripts/crosswalk_gsv_test_20261208/gsv_test.py human \
    --gate teaneck=$D/crosswalk_gate_teaneck.json --gate st-louis=$D/crosswalk_gate_st-louis.json \
    --city teaneck=<results.jsonl>,<A>/api/teaneck_rawLabels_Crosswalk.csv,runs/teaneck_gsv_xwalk/area.geojson \
    --city st-louis=<results.jsonl>,<A>/api/st-louis_rawLabels_Crosswalk.csv,runs/st-louis_gsv_xwalk/area.geojson \
    --out $D/human_labels_exploratory.json
# Rebuild the gate verdicts from scratch (GPU; labeler main at adcf2b21, see klone/gsv_gate.sbatch):
python scripts/build_crosswalk_gate.py runs/<city>_gsv_xwalk   # needs that city's results.jsonl in the run dir
```

A rebuilt gate re-fetches the panos from GSV, which may serve different imagery today, and it may run on a
different GPU (fp16). The rated verdicts are therefore the committed gate files, not a rebuild.

Not used for any reported number: the pre-Amendment-2 path, kept as the record of the original plan. That is
`klone/gsv_e1.sbatch`, `gsv_test.py points`, the `--e1` option of `table` and `human`, and
`scripts/overnight_20261208/vistas_pano_gate.py --fetch-gsv`.

## Where each number lives

| Number | File |
|---|---|
| Precision, real crosswalks kept, unsure, misses (per city and pooled) | `score.json` (from `score.py`) |
| Worst-case sensitivity (unsure counted as not-crosswalk) | `score.json`, `precision_e1_unsure_as_no` (not pre-registered) |
| The figure and every number plotted in it | `fig_precision.png` / `.svg`, `fig_precision.csv` (from `figures.py`, matplotlib 3.11.2) |
| Jon's verdicts and notes | `ratings_teaneck.csv` (sha256 59801b25...), `ratings_st-louis.csv` (sha256 f245445f...) |
| Frozen E1 verdict per card | `e1_freeze_gsv_2026-12-08.json` (commit aa1718d) |
| E1 verdict for every city-wide label | `crosswalk_gate_teaneck.json`, `crosswalk_gate_st-louis.json` |
| The 80 + 10 drawn cards per city, and the page's candidate list | `sample_<city>.json`, `candidates_<city>.csv` |
| The pages, crops and panos Jon rated | lab-share archive (above) |
| City-wide and per-year counts | `citywide_counts.json` |
| Human-label matches | `human_labels_exploratory.json` |
| False-positive categories | Jon's notes in the ratings CSVs, grouped by hand above |
