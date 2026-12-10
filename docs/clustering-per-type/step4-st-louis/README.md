# SW#6117 step 4, St. Louis: the two pass bars for FROZEN

Study record for the two bars that gate a test-server send of FROZEN-grouped Crosswalk labels in St. Louis
(the held-out GSV city), as fixed in `FROZEN.md` (a copy of the scratch record `heldout/FROZEN.md`; its addenda
and amendment are dated and written before each run they govern, except where they say otherwise).
Plan: `plan_step4/PLAN_v3.md` sections 4 and 5 (in the archive below).

| Bar | Result | Record |
|---|---|---|
| Count page, 2026 street view (amendment 2026-12-10) | **PASS**: 0.052 extra clusters per crosswalk (3/58, bar <= 0.25); raw over-count FROZEN 8 < today 47 | `count_page/score_streetview_2026.json` |
| Count page, 2022 aerial (first pass, superseded as ground truth, kept) | FAIL: 0.286 (8/28); 32 < 71 | `count_page/score_aerial_2022.json` |
| Paint re-check (frozen gate on FROZEN's re-aimed pixels) | **PASS**: 207/211 kept (0.981, bar >= 0.90); lost 1/36 and split 3/31 unchanged; 0 of 92 objects lose every label | `paint_recheck/paint_recheck.json` |

Why two count-page results: the first page showed Esri's z20 aerial, the 15 cm "St Louis2022" layer dated
2022-03-09, while the AI ran on GSV panos of 2026-08..10. Jon marked the crosswalk paint changed since 2022 on 20
of 25 cards. `FROZEN.md` records that the ground truth moved after the first rating and its FAIL, and why.

## Files

- `count_page/`
  - `build_count_page.py`: the first (aerial) page; `build_count_page_sv.py`: the street-view page.
  - `cards_key.json`: the 25 cards, FROZEN and today clusters, OSM units (never shown to the rater).
  - `views_key.json`: the panos chosen per card, projected dots, Esri capture dates per zoom.
  - `count_verdicts_stlouis.json`, `count_verdicts_stlouis_sv.json`: Jon's exports, as downloaded.
  - `score_count_page.py` (+ `test_score_count_page.py`), and the two score files.
  - `images.SHA256SUMS`: sha256 of every image the two pages showed (aerials, z19 satellite, GSV panos and
    strips, Esri tiles) and of both pages. The images themselves are in the archive below.
- `paint_recheck/`
  - `write_frozen_reaimed.py`: FROZEN's re-aimed labels (one per pano and object) as a gate-ready results file.
  - `results.jsonl`, `anchored.csv`: that file (211 labels, 134 panos) and the label table behind it.
  - `crosswalk_gate.json`: the frozen gate (`crosswalk_gate_v1`, labeler main code at `adcf2b2`) over it, klone job
    44014144; `gate_44014144.log`, `gate_frozen_stlouis.sbatch`.
  - `paint_recheck.py` and its output `paint_recheck.json`.

The scripts import the step-4 tracker code (`tracker_osm/`: `pipe.py`, `objects.py`, `exp_honest.py`,
`rva_common.py`), which is not in this repo yet (PLAN_v3 section 6 ports it). It is in the archive.

## Archive (binaries and the full working folder)

Everything not committed here, on the Makeability Lab share (makelab2's `makeabilitylab` dataset, backed up by
CSE IT; lab members only):

    /projects/makeabilitylab/sidewalk-auto-labeler/sw6117_step4_2026-12-10/

It is a copy of the step-4 working folder (`sal-scratch-keep/6117_step4`, 0.5 GB), checked with its
`SHA256SUMS` (797 files; that list's own sha256 is 3ec25f1ea25499fe4dc812918752c251e8251cddbc79d8ac3d3e5a5699c58cbc):

- `count_page/`: both rating pages as rated, and every image they showed (`aerial/` z20 2022, `aerial19/` z19
  2026-03-25, `panos/` 73 GSV 4096x2048, `strips/`, `tiles/` the Esri tiles), matching `images.SHA256SUMS`.
  GSV and Esri imagery do not re-fetch byte for byte, so these copies are what the verdicts were made on.
- `heldout/st-louis-mo/`: the detection run's `results.jsonl`, its `crosswalk_gate.json`, PS streets and
  human labels as pulled 2026-12-09, OSM crossings; `frozen_reaimed/` (the paint re-check inputs and outputs).
- `tracker_osm/`: the clustering and scoring code these scripts import; `plan_step4/`: the plans and reviews.

## Replicate

    # in a copy of the archive folder (Python 3.12, numpy, pandas, scipy, Pillow; no network)
    cd count_page
    python score_count_page.py count_verdicts_stlouis_sv.json      # PASS 0.052
    python score_count_page.py count_verdicts_stlouis.json         # FAIL 0.286
    python build_count_page_sv.py page                             # rebuilds the street-view page from the archived images
    cd ../tracker_osm
    python write_frozen_reaimed.py                                 # byte-identical results.jsonl (sha256 in the gate file)
    python paint_recheck.py                                        # the paint bar from the archived gate file
    # the gate itself (GPU, fetches GSV): labeler main, scripts/build_crosswalk_gate.py on frozen_reaimed/ (see the sbatch)

Written by Claude Opus 5.5 (`claude-opus-5-5`); ratings by Jon Froehlich.
