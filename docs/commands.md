# Command reference

Every command for this repo's pipeline, archival and analysis scripts, with the notes that
go with each. Moved verbatim from `CLAUDE.md` (which keeps only the core commands) so the
instruction file stays inside Claude Code's size budget. "Above"/"below" in a note refers
to this file; "the GSV depth section" and similar point to [architecture.md](architecture.md).

## Contents

- [Environment setup](#environment-setup)
- [Scope an area: scan-only and reuse-scan](#scope-an-area-scan-only-and-reuse-scan)
- [Thinning spacing experiment](#thinning-spacing-experiment)
- [Run the labeler (GSV, Mapillary, Panoramax)](#run-the-labeler-gsv-mapillary-panoramax)
- [Half precision (--precision fp16)](#half-precision---precision-fp16)
- [Panoramax asset study (HD vs SD)](#panoramax-asset-study-hd-vs-sd)
- [Panoramax measured: Bayonne and the error model](#panoramax-measured-bayonne-and-the-error-model)
- [Lyon (Panoramax training city)](#lyon-panoramax-training-city)
- [Gap fill](#gap-fill)
- [Ground truth lives in RampNet; benchmark bundles and native-res archives](#ground-truth-lives-in-rampnet-benchmark-bundles-and-native-res-archives)
- [GSV depth harvest and stand-in planes](#gsv-depth-harvest-and-stand-in-planes)
- [Multi-view fusion and pose modes](#multi-view-fusion-and-pose-modes)
- [GSV partial pose study and confirmatory run](#gsv-partial-pose-study-and-confirmatory-run)
- [Camera height: auto, per-pano, inventory oracle, Mapillary per-rig](#camera-height-auto-per-pano-inventory-oracle-mapillary-per-rig)
- [Fusion scored against RampNet GT](#fusion-scored-against-rampnet-gt)
- [Heatmap grid and sub-cell decode](#heatmap-grid-and-sub-cell-decode)
- [Seam band (--border keep / wrap)](#seam-band---border-keep--wrap)
- [Reprojection residual](#reprojection-residual)
- [PS server-side clustering eval (Richmond, beyond Richmond, Vancouver)](#ps-server-side-clustering-eval-richmond-beyond-richmond-vancouver)
- [Runs rebuilt from the pano store; provenance gate](#runs-rebuilt-from-the-pano-store-provenance-gate)
- [AI-vs-crowd agree rate](#ai-vs-crowd-agree-rate)
- [Server-side read (validation precision, auditor agreement)](#server-side-read-validation-precision-auditor-agreement)
- [Live report](#live-report)
- [Label-frame beta](#label-frame-beta)
- [Mined-positive precision](#mined-positive-precision)
- [Site explorer](#site-explorer)
- [Mapillary rig tilt study](#mapillary-rig-tilt-study)
- [Pose backfill](#pose-backfill)
- [DEM road grade](#dem-road-grade)
- [GSV ground plane study](#gsv-ground-plane-study)
- [Depth at the detection study](#depth-at-the-detection-study)
- [Aerial sidewalks (Tile2Net) study](#aerial-sidewalks-tile2net-study)
- [Footway: segmenter vs depth study](#footway-segmenter-vs-depth-study)
- [NoSidewalk zero-shot study (Seattle vs SDOT)](#nosidewalk-zero-shot-study-seattle-vs-sdot)
- [NoSidewalk on Laurens (expert labels, Mapillary + GSV)](#nosidewalk-on-laurens-expert-labels-mapillary--gsv)
- [Sideless NoSidewalk labels on Laurens (hand sides)](#sideless-nosidewalk-labels-on-laurens-hand-sides)
- [NoSidewalk teacher labels (#220 Phase 1)](#nosidewalk-teacher-labels-220-phase-1)
- [Position check and reposition](#position-check-and-reposition)
- [Post-submission coverage check](#post-submission-coverage-check)
- [Review order (validator ranking of live AI labels)](#review-order-validator-ranking-of-live-ai-labels)
- [NoSidewalk stretch review sheet (#220)](#nosidewalk-stretch-review-sheet-220)
- [Crosswalk detector (second label type)](#crosswalk-detector-second-label-type)
- [CurbRampDINOv3 (second curb-ramp model)](#curbrampdinov3-second-curb-ramp-model)
- [Crosswalk send gate](#crosswalk-send-gate)
- [Crosswalk harvest training labels](#crosswalk-harvest-training-labels)
- [Crosswalk harvest label set L2](#crosswalk-harvest-label-set-l2)
- [Crosswalk gate on GSV: prospective test (Teaneck, St. Louis)](#crosswalk-gate-on-gsv-prospective-test-teaneck-st-louis)
- [Overnight Crosswalk study (E1 to E5, 2026-12-08)](#overnight-crosswalk-study-e1-to-e5-2026-12-08)
- [Tests](#tests)
- [Submit to Project Sidewalk](#submit-to-project-sidewalk)

## Environment setup

```bash
# Set up the environment (GPU strongly recommended). requirements.txt is the single
# source of truth for pins; environment.yml just pins python and defers to it.
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# ...on Windows/macOS install the CUDA torch build first (linux-64 gets it by default):
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# conda also works: conda env create -f environment.yml && conda activate sidewalk-auto-labeler
```

## Scope an area: scan-only and reuse-scan

```bash
# Scope an area first: pano count + runtime estimate, no model load, nothing processed
python main.py example_geojson/bend.geojson --name bend --scan-only
# ...every tile pass is saved to runs/<name>/scan.json; --reuse-scan (OFF by default —
# coverage churns, so a reused scan misses newer panos) lets the follow-up run skip it
python main.py example_geojson/bend.geojson --name bend --reuse-scan
```

## Thinning spacing experiment

```bash
# THINNING SPACING (docs/thinning-experiment.md): an UN-thinned run (--thin-spacing 0) of a
# small Mapillary/Panoramax area, then coverage vs spacing / proximity / newest-vs-random
# from the run's own scan.json (offline). Measured: 5 m stays the default; 10 m is a budget
# fallback that loses well-seen sites (10-18 pts on Panoramax, 3-9 on Mapillary).
python scripts/thinning_experiment.py runs/thinexp_bayonne [--min-confidence 0.3]
python scripts/thinning_experiment.py figures   # redraw docs/figures/thinning-experiment/ from the CSVs
# Lyon (#148, docs/thinning-experiment-lyon.md): three boxes thinexp_lyon_{a,b,c}; `subset` = offline
# densify cost of a thinned run, `crosscheck` = a box vs the canonical run; figures --out docs/figures/thinning-experiment-lyon
python scripts/thinning_experiment.py subset runs/lyon --from 10 --to 5 --panos-per-second 2.505 --out docs/figures/thinning-experiment-lyon/data
```

## Run the labeler (GSV, Mapillary, Panoramax)

```bash
# Run the labeler over an area; all per-area state goes to runs/<name>/
# (--name defaults to the geojson filename stem)
python main.py example_geojson/bend.geojson --name bend

# Same pipeline on Mapillary 360 imagery (needs MAPILLARY_ACCESS_TOKEN — a client
# token from mapillary.com/dashboard/developers — in the env or in gitignored ./.env)
python main.py example_geojson/richmond.geojson --name richmond --source mapillary

# ...or on Panoramax (federated open imagery, no token; coverage is mostly France today)
python main.py example_geojson/bayonne.geojson --name bayonne --source panoramax
# ...paced at 1 picture/s + 1 metadata request/s (#161; per process), pool capped at 4,
# metadata batched 100 per /search. --panoramax-asset sd (opt-in: it loses ~37% of HD's
# 0.30 detections, docs/panoramax-asset-study.md) reads the 2048-px derivative but records
# the sensor frame; bound in the manifest. Talk to the maintainers before a big run.
PANORAMAX_PICTURES_PER_SECOND=1 python main.py example_geojson/bayonne.geojson     --name bayonne_sd --source panoramax --panoramax-asset sd

# A live city whose PS boundary GREW: run only new-minus-old in a new run dir, never the
# whole new boundary (re-thinning the old area can pick newer panos -> duplicate live labels).
# docs/production-deployment.md "A city whose boundary grew"; Juneau 2026-11-07 is the example.
python scripts/area_difference.py <regions pull>.geojson runs/<city>/area.geojson \
    --union-out example_geojson/<city>_<yyyy-mm>.geojson --out example_geojson/<city>_expansion_<yyyy-mm>.geojson
```

## Half precision (--precision fp16)

```bash
# Opt-in, CUDA only, CurbRamp and Crosswalk: 1.5 to 2.5 times faster, nearly the same points.
# For a NEW city: the run is bound to it, and send_to_ps.py refuses a city that mixes precisions
# (--allow-mixed-precision, recorded). reinfer.py and detect_from_store.py refuse fp16 runs.
# docs/half-precision.md
python main.py <area>.geojson --name <new city> --source mapillary --precision fp16
```

## Panoramax asset study (HD vs SD)

```bash
# The asset study behind the default (docs/panoramax-asset-study.md; GPU only for `run`):
python scripts/panoramax_asset_study.py sample --results <lyon results.jsonl> --data <dir>
python scripts/panoramax_asset_study.py fetch-sd --data <dir>     # 600 SD assets at 1/s
python scripts/panoramax_asset_study.py run --data <dir>          # hd / sd / sd_sim arms
python scripts/panoramax_asset_study.py score --data <dir> && python scripts/panoramax_asset_study.py figures
```

## Panoramax measured: Bayonne and the error model

```bash
# PANORAMAX MEASURED (issue #57 part 1; docs/panoramax-bayonne.md, corrected after two PR #125
# reviews). Bayonne ran in full at --thin-spacing 10 (rule: 10 m if the scan-only estimate > 16 h;
# it printed 21.1 h at 5 m; the manifest did not record the spacing at the time; since #126 every
# main-pass run entry records `thin_spacing_m` + `panos_before_thinning` and the run dir is bound
# to the spacing (Bayonne's manifest predates it and was BACKFILLED by hand to 10 m, marked
# `thin_spacing_backfilled`: run.log + a re-thin of scan.json reproduce the cache exactly)): 73,161 in-area
# pictures -> 28,634 thinned -> 28,524 processed, 0 failed, 6.7 h on the A40. 104 of the 110
# skips are GoPro MAX2 uploads whose `hd` image is a vertically CROPPED equirect (declared
# 7680x3840, served 7680x2940) -- correctly skipped; 3 more are unexplained (#127: truncated body
# or transient 404; both are retryable now, and those 3 were removed from the local cache). 0.135 detections per pano at 0.55 -- INSIDE the Mapillary range (Clovis
# 0.123 ... Richmond 1.048), worth GT, not anomalous. The municipal rig burns a white logo band
# from y 0.791 (dip 52.4 deg), inside the nadir mask (2 of 10,011 stored detections there).
# ERROR MODEL: the leave-one-out residual gained a normalized form (`chi2` = r'S^-1 r, S = the
# view's cov_en + the held-out solution's covariance; `seq_mates` / `pose_group` / rig
# breakdowns; `--fit-sigma-pitch TARGET` solves sigma_pitch and sigma_gps for a chi2/dof
# target). MAPILLARY_ERRORS reads 0.18-0.43 on the five Mapillary runs, so the rule was
# re-anchored on Richmond (0.269) before Bayonne was read. The amendment's stated mechanism
# (shared same-sequence error cancels) is NOT ESTABLISHED: Richmond reads the opposite way.
# What is measured: its 3 m sigma_gps is ~2.7x Richmond's leave-one-out-calibrated between-view
# scatter (1.11 m). Bayonne, MEASURED ON THE 5 m RUN (#147; doc s2 keeps a 10 m vs 5 m table):
# 0.556 [0.536, 0.576] (median form 0.559), m p50 3.44 -> still TOO TIGHT under the amended rule
# on the point estimate, but only 3% over the 0.538 bar and the CI now INCLUDES it (10 m: 0.580
# [0.539, 0.618], 8% over). Rig confound stands: Mapillary GoPro Max populations read 0.18-0.50
# (Richmond's GoPro Max views 0.499, Laurens 0.431, Morgantown 0.177; Bayonne 1.11x Richmond's,
# NOT distinguishable from it: site-bootstrap CIs just separate, but those 1,301 views are 14
# capture sequences and a sequence bootstrap overlaps -- Richmond [0.454, 0.559], Bayonne [0.534,
# 0.578]; panoramax_bayonne_figures.py writes sequence CIs beside the fig1/fig2a/fig2b/cuts site
# CIs only, as *_seq_lo/_hi (seq_lo/seq_hi in fig2b), #162 review).
# The site-size confound mostly went away: sites grew 3 -> 4 views, chi2/dof fell only 0.024, and
# within the run there is no trend by site size (0.549 / 0.535 / 0.579). The excess is ACROSS the
# ray (vs Richmond's GoPro Max views re-solved alone: along-ray +0.2..-0.5 m, cross-ray +0.6-0.8 m),
# not pitch: no sigma_pitch <= 15 deg fixes it. Calibrated sigma_gps: Bayonne 2.10 m vs Richmond
# 1.11, Richmond GoPro Max 1.81, Laurens 1.74, Morgantown 0.80. NOTHING adopted -- error_model_for(
# 'panoramax') stays MAPILLARY_ERRORS; GT (eval_sites) or a second Panoramax city decides. Pose:
# pers:pitch/roll LOOSENS the same-site spread in every sign convention (real-tilt p90 7.56 ->
# 9.85-13.20 m at 0.55, 225 groups), so Panoramax stays flat. GT: the RampNet bundle (125 panos,
# sampled from the 10 m run, reconcile 1:1) awaits review.
# DENSIFIED TO 5 m (#147, 2026-10-06; doc s1.1): manifest rebound 10 -> 5 by hand
# (`thin_spacing_changed`), resumed on Hyak with --reuse-scan --thin-spacing 5 -> 50,528 thinned,
# 21,885 new processed / 12 MAX2 skips / 0 failed; runs/bayonne now holds 50,409 panos (0.148 per
# pano at 0.55, census in data/census_5m/). The error model and Figures 1-6/7b are the 5 m run;
# skips.csv, Figures 7a/7c/7d and the bundle stay on the 10 m run (redrawing them needs network).
# The 10 m readings (data/ at 7a7a1a6, data/census/, skips, examples, bundle) read $R10, a run root
# whose bayonne/results.jsonl is the 10 m BYTE PREFIX (`head -n 28524 runs/bayonne/results.jsonl`,
# sha256 4f38ff52...; recipe in doc s5): pointed at runs/bayonne they read the 5 m file instead.
# Times in the doc are unpaced (before PR #173). The 21,885 added panos were archived on
# makelab2 on 2026-10-07 (doc s4); at today's 1 picture/s re-archiving them would take ~6 h
# and a 5 m run from scratch ~14 h (doc s5, "Re-running it today").
python scripts/run_census.py $R10/bayonne --out docs/figures/panoramax-bayonne/data/census --band-y 0.79
python scripts/run_census.py runs/bayonne --out docs/figures/panoramax-bayonne/data/census_5m --band-y 0.79
python scripts/reprojection_residual.py bayonne richmond --camera-height-m 2.6 --refuse \
    --fit-sigma-pitch 0.269 --benchmark-root /nonexistent   # GT-free; --min-confidence 0.3 too
python scripts/panoramax_bayonne_figures.py data && python scripts/panoramax_bayonne_figures.py figures
#   data: run files -> data/fig*.csv (site bootstraps, seed 57; ~1.5-2 h (two sigma_gps
#   bootstraps, site and sequence), no GPU/network, byte-reproducible; --only for parts,
#   refused on ANY partial run (`inputs` or not, `cuts` too) whose run files differ from
#   data/inputs.csv; --allow-changed-inputs overrides);
#   skips / examples: network, on $R10 (skips also needs $R10's rebuilt 10 m cache, doc s5);
#   crops: from the RampNet bundle; figures: committed data only,
#   byte-reproducible (PNG + LF SVG)
```

## Lyon (Panoramax training city)

```bash
# LYON (RampNet#159 training-only Panoramax city; docs/panoramax-lyon.md). Slice 1 ran on makelab2's
# A40 from a separate worktree (~/sal-lyon): --reuse-scan --thin-spacing 10 --limit 40000, i.e. the
# first 40,000 of the 10 m set's sorted UUIDv4 ids (a uniform subset); runs/lyon was bound to 10 m for the
# slices (5 m since the densify below), and --limit continued past what was processed. run_census.py's
# rig_detections.csv gives detections per pano per (make, model, dimensions, capture year) at both
# tiers -- the per-rig diagnostic Bayonne lacked. No GT bundle (train-or-evaluate rule), no submission.
# runs/lyon/results.jsonl is now the 5 m run; slice 1 is its first 39,975 lines (10 m: 86,889), so the
# slice-1 and 10 m tables regenerate from a head -n prefix saved as results.jsonl (doc section 8)
head -n 39975 runs/lyon/results.jsonl > /tmp/lyon_slice1/results.jsonl   # mkdir -p first; sha256 802230ea...
python scripts/run_census.py runs/lyon --results /tmp/lyon_slice1/results.jsonl --out docs/figures/panoramax-lyon/data/census/lyon --band-y 0.79
python scripts/panoramax_lyon_figures.py figures    # committed CSVs only; census-scan needs scan.json
# DENSIFIED TO 5 m 2026-10-07 (#148 decision, #159; Hyak job 41504145): runs/lyon is now BOUND to 5 m,
# 174,405 processed of 174,525 (120 skips, all but one no view:azimuth); sections 1-7 of the doc stay
# the 10 m evidence, section 8 + data/census/lyon_5m/ + data/full_5m/ are the 5 m run.
```

## Gap fill

```bash
# GSV runs end with a gap-fill phase (issue #32): link-target panos the run's own
# records reference but the tile scan never enumerated (coverage churn) are fetched
# by id and kept if their metadata position is in-area. --no-gap-fill skips it;
# --gap-fill-only retrofits an existing run (add --scan-only to just count targets).
python main.py runs/paterson/area.geojson --name paterson --gap-fill-only
```

## Ground truth lives in RampNet; benchmark bundles and native-res archives

```bash
# GROUND TRUTH / VALIDATION now lives in RampNet, not here. The GT gallery and the
# precision/recall scorer moved to ProjectSidewalk/RampNet — decoupled from sources/ and
# merged (RampNet#26/#31): `rampnet.validation` (verdict -> P/R) + `scripts/gt_gallery.py`
# (reads benchmark/<city>/{panos,records.jsonl}, no network), with the validated splits under
# RampNet's benchmark/. This repo is production-only: enumerate -> thin -> detect -> submit.
# Its one hand-off to RampNet is the native-res imagery bundle below (only this repo can
# fetch pixels).

# Build a benchmark bundle for RampNet from a finished run: samples a spatially
# de-clustered set of panos into <bundle>/records.jsonl (each tagged with its stratum
# as benchmark_group), fetches them at native resolution, then reconciles panos vs
# records and writes index.csv. Resumable; an existing records.jsonl is never re-sampled.
python scripts/export_benchmark.py runs/clovis/results.jsonl \
    --bundle ../RampNet/benchmark/clovis --sample 100 --empty-sample 25
# ...--records-only stops after records.jsonl, for when the pixels come from an existing
# full-city archive instead (copy those ids in, then re-run without it to verify).

# Archive every processed pano of a run at native resolution (same verification).
# index.csv/decayed.txt are written beside a `panos/` dir (else into --out itself), so
# per-city manifests never collide when several cities share an archive root.
python scripts/export_benchmark.py runs/clovis/results.jsonl --out /path/to/archive/clovis/panos
# The makelab2 drivers that ran this for every archived city (fetch.log, .done marker) are
# copied verbatim in scripts/makelab_archive/; its README says which code each one ran.
```

## GSV depth harvest and stand-in planes

```bash
# Archive GSV's depth payload for every pano of a finished run (issue #41). GSV serves
# depth alongside the metadata we already fetch, so this is a metadata-only pass (no
# imagery) and gzips to ~5-7 KB/pano — ~1 GB for all four GSV runs. Resumable, with the
# same reconcile/index.csv verification as export_benchmark.py. GSV only; Mapillary runs
# are refused. Why it matters: the ground plane's distance is a per-pano camera height
# (issue #40) -- though in the depth frame, 6-16% short of the imagery's (see below).
python scripts/harvest_depth.py runs/paterson
python scripts/harvest_depth.py runs/bend --out /path/to/archive/bend/depth
python scripts/harvest_depth.py runs/paterson --verify           # reconcile only, no network
python scripts/harvest_depth.py runs/paterson --verify --rehash  # ...and re-hash every file
#   rather than trusting a matching byte size — the only way to catch silent bit rot.
python scripts/harvest_depth.py runs/paterson --check-convention # re-verify depth.py vs
#   streetlevel's own raster on live panos — run this after any streetlevel upgrade, since
#   the payload layout is undocumented and positional. (The same check runs offline against
#   a synthetic payload in tests/test_depth.py, so CI catches a convention regression too.)
python scripts/harvest_depth.py runs/paterson --reindex    # offline: recompute every derived
#   index.csv column from the archived files after a depth.py change; refuses if an indexed
#   file is missing or empty, and replaces index.csv only when the pass finds no anomaly.
#   (reconcile also recomputes any row from an index with older columns, and never launders
#   an anomaly: an unreadable or altered file keeps its prior row and recorded sha256.)
# STAND-INS OUT OF THE SPREAD (#47 follow-up). 98% of measured GSV payloads carry a small secondary
# stand-in plane (normal exactly vertical, 2.500 m; median 1.2% of the image), and
# depth.ground_plane's height_spread_m -- the per-pano sigma under --camera-height-m per-pano --
# used to take it in. It is now computed over measured planes only (depth.is_standin); the
# dominant plane, camera_height_m and every status are unchanged (asserted column by column).
# index.csv gains n_standin_planes / standin_pixel_share. Pooled spread p50 0.105 -> 0.074 m.
# T4 (height_qc) re-read: still not rising, so the stand-ins were not why the spread fails to
# predict the residual; every #44 verdict label is unchanged. auto and 2.6 m fuses are
# byte-identical; per-pano sites move slightly (paterson 13,135 -> 13,146; world P/R unchanged).
# GSV pano blocks written before this change carry the OLD camera_height_spread_m under the
# same key. An index.csv WITHOUT n_standin_planes is REFUSED by fuse_sites.load_depth_index
# (so every fuse that reads heights, auto included) and height_qc: `harvest_depth.py <run>
# --reindex` it (offline, minutes). sites_meta.json's camera_heights records
# spread_definition when per-pano heights came from an index. Addendum in
# docs/camera-height-study.md.
python scripts/depth_standin.py snapshot    # copy each depth/index.csv aside BEFORE --reindex
python scripts/depth_standin.py measure     # old vs new -> runs/_summary/depth_standin/ + docs copy
# no_depth.txt and gone.txt are skip caches for the two deterministic outcomes — delete one
# to force a re-check. Both are append-only: a pass that doesn't re-encounter an id
# (--verify, --limit) must never be able to erase it.
```

## Multi-view fusion and pose modes

```bash
# MULTI-VIEW FUSION (issue #27, stages 2-3). Associate a finished run's detections
# into physical-ramp sites (world-space raycast + constrained clustering; no GPU,
# no network); writes runs/<name>/sites.jsonl + sites_meta.json.
python scripts/fuse_sites.py runs/paterson
# ...--pose-ablation reports within-site spread per pitch/roll sign convention
# instead (the experiment behind GSV's flat default: the FULL pose loosens every city. It
# does NOT show the equirects are gravity-rectified -- they are rig-frame, #113).
# --apply-pose {auto,off,gravity,road,partial} (issues #42, #116). The DEFAULT is `auto`, which today is FLAT
# for every source: road-relative (pitch/roll minus the sequence's SfM road grade) passed the
# first #42 rule but FAILED the pre-registered shuffled-grade control (study section 10.5), so
# the road-frame default is withheld (fuse_sites.AUTO_ROAD_SOURCES = ()); GSV is flat on
# evidence (#52). `road` is opt-in. The flag takes an explicit value (`--apply-pose road`;
# a bare `--apply-pose` is an error), and gravity/road on a run holding GSV or Panoramax
# panos warns on stderr (GSV has no grade; Panoramax's convention is unmeasured).
# `partial` (#116 follow-up; OPT-IN, GSV only) feeds the ray the frozen leaked fraction of the
# stored pose: geo.partial_pitch_roll with geo.PARTIAL_POSE_K_GSV = (0.183 pitch, 0.382 roll),
# #116's pooled `auto` fit, i.e. (-0.183 x pitch, +0.382 x roll). A GSV pano missing either
# angle, every Mapillary/Panoramax pano, and every store-built GSV block (source_detail
# `ps_store`: the PS row's pose convention is unverified) raycasts flat, with one stderr
# warning per kind; sites_meta.json's `pose` block counts `partial`, `store_unverified_flat`
# and records `partial_coefficients`. eval_sites.py --apply-pose takes it too
# (fs.POSE_MODES) and prints the same warnings. `auto` is
# NOT changed: that waits on #116's pre-registered confirmatory run (below).
# A Mapillary run from before #42 needs no
# rewrite: load_results derives the pose from source_metadata. sites_meta.json's `pose`
# block counts flat / gravity / road_relative / gravity_fallback panos -- the fallback (no
# usable sequence neighbour; 0.1% Morgantown to 6.9% Richmond) is the convention the study
# showed wrong for a car on a slope, so watch its rate on a new city.
python scripts/fuse_sites.py runs/richmond                      # = --apply-pose auto -> flat
python scripts/fuse_sites.py runs/richmond --apply-pose road    # opt-in, withheld as default
# PER TYPE (#168 item 4). --label-type T (default CurbRamp) fuses only T's detections, with
# fuse_sites.fuse_params_for(T): the spec's floor / threshold / rig mask, then its
# fuse_overrides, then every flag you pass (the association flags default to None = the type's
# value). A non-CurbRamp type writes sites.<T>.jsonl + sites.<T>_meta.json and never touches
# sites.jsonl; a file that never ran T is refused. Crosswalk has no fuse_overrides yet, and
# fusion does not apply its send-time range gate (docs/architecture.md, provisional).
python scripts/fuse_sites.py runs/<city>_crosswalk --label-type Crosswalk
```

## GSV partial pose study and confirmatory run

```bash
# GSV PARTIAL POSE (#116, a study; docs/gsv-partial-pose-study.md): a fraction of the stored
# tilt, fit on a seeded half (seed 116), scored on the other half against off / full / mirror
# and a |tilt|-bucket shuffled control, re-associated per arm, with the inventory referee and
# GT survivorship. VERDICT: FAIL on the recall clause only -> GSV's DEFAULT stays flat; the
# fraction is wired as opt-in `--apply-pose partial` (above). The study's arm_pose IS
# geo.partial_pitch_roll, so the study measures what fusion applies.
python scripts/gsv_partial_pose.py fit && python scripts/gsv_partial_pose.py score \
    --benchmark-root ../RampNet/benchmark && python scripts/gsv_partial_pose.py verdict
python scripts/gsv_partial_pose.py consistency paterson --benchmark-root ../RampNet/benchmark
#   production's `partial` beside the study arms on the TEST half (reported; gates nothing)
# CONFIRMATORY RUN (pre-registered on #116, 2026-09-30; constants and rule frozen there):
# the first GSV benchmark city with verdicts #116 never saw (Vancouver when its GT lands),
# whole run, arms off / partial / partial-shuffled / mirror; clauses (i), (iii), (iv) as
# #116, and (ii) sized to the pool: FAIL iff lost - gained >= k*(n), the smallest k with
# P(Binomial(n, 0.01) >= k) <= 0.05 (n = off-pool ramps at 2.5 m; below n = 50 a FAIL
# stands and a pass becomes INCONCLUSIVE; `loss-bar` prints the table; its power and its size
# under churn are in the doc addendum). A #116 train city (any case), a path-like name, or
# --seed != 116 is refused without --exploratory. A STORE-BUILT city (detect_from_store.py;
# Vancouver) must first pass the store-pose gate: PS-row pitch/roll vs streetlevel's on a
# seeded sample of the same ids (metadata only; network), one sign mapping agreeing within
# 0.1 deg on >= 95% of >= 50 panos -> the mapping is applied; fail or no network refuses.
# `--apply-pose partial` itself raycasts `ps_store` panos flat (warned, counted): the gate's
# mapping is applied in confirm's memory only and is NOT persisted, so a later default-switch
# PR must persist or apply it first.
python scripts/gsv_partial_pose.py confirm vancouver --benchmark-root ../RampNet/benchmark
python scripts/gsv_partial_pose.py confirm laurens_gsv --exploratory \
    --benchmark-root ../RampNet/benchmark     # the dry run; outputs labelled EXPLORATORY
python scripts/gsv_partial_pose_figures.py [--refresh]   # addendum figures 5-7, 9 (PNG 200 dpi +
#   SVG, byte-reproducible) from docs/figures/gsv-partial-pose/data/addendum_*; --refresh
#   recomputes that data (site examples re-fuse runs/paterson; simulations seed 116; no network)
```

## Camera height: auto, per-pano, inventory oracle, Mapillary per-rig

```bash
# CAMERA HEIGHT (issues #40, #79). fuse_sites.py DEFAULTS to `--camera-height-m auto` (#79):
# GSV panos get a per-rig height by capture year from the run's own depth-measured heights
# (fuse_sites.gsv_rig_assignment: a year whose median is < 2.1 m -> 2.0 m, else 2.5 m, but
# only with >= 50 measured panos that are >= 50% of the year -- else 2.5 m); Mapillary,
# Panoramax, undated GSV panos, and a GSV run with no year that meets that minimum (none
# measured, or a partly harvested depth index) stay at 2.6 m. sites_meta.json's
# `camera_heights` records the resolution and the year table. ONLY that CLI's fuse default
# moved (its --pose-ablation / --implied-height still resolve `auto` to 2.6 m):
# FuseParams() and every analysis script (eval_sites, mined_precision, agree_rate,
# reprojection_residual, ...) still default to geo.DEFAULT_CAMERA_HEIGHT_M = 2.6, so
# published numbers reproduce; `fuse_sites.py --camera-height-m 2.6` reproduces a pre-#79
# fuse. `per-pano` uses GSV's depth-measured height (pano block since #40, else the
# harvested runs/<name>/depth/index.csv) and is OPT-IN on evidence -- see the GSV depth
# section below and docs/camera-height-study.md. --implied-height is the instrument:
# bearing-only triangulation of multi-view sites, the height the imagery itself implies,
# by capture year. Associate near the answer (it drifts toward the association height).
python scripts/fuse_sites.py runs/paterson --implied-height --camera-height-m per-pano
python scripts/fuse_sites.py runs/paterson                              # auto (per-rig GSV)
python scripts/fuse_sites.py runs/paterson --camera-height-m 2.6        # the pre-#79 default
python scripts/fuse_sites.py runs/paterson --camera-height-m per-pano   # opt-in fuse
python scripts/eval_sites.py paterson --camera-height-m per-pano --out /tmp/eval_pp
# Which measured heights per-pano believes (#44): the pre-registered QC tests T1-T4 over
# the four harvested GSV cities, both association heights; writes runs/<city>/height_qc/
# and the cross-city verdicts + default-height decision table to runs/_pooled/height_qc/.
python scripts/height_qc.py
# PLACEMENT ORACLE (issue #79). Bend and Gainesville publish per-corner curb-ramp
# inventories (one point per ramp, at the ramp); `scripts/inventory_oracle.py` fetches them
# into runs/<city>/inventory_oracle/ (geojson untracked; inventory.json + report + CSVs
# tracked, sha256 in the record), re-solves Bend's and Gainesville's sites (the only GSV
# cities with an inventory; Paterson and Sao Paulo have none) under 2.6 m / per-pano x1.08 /
# per-rig with the association frozen from the 2.6 m fuse, and scores site-to-inventory
# distance one-to-one. Gainesville (64% 2026 rig) decides, Bend (84% 2024) guards the old
# rig. The verdict rule is pre-registered on #79 (inventory_oracle.verdict);
# docs/placement-oracle.md. VERDICT (amended 2026-09-26, posted on #79 before scoring): rule 4
# read one-sided, and (d) -- per-rig, but a vintage keeps its depth-median height only with
# >= 50 measured panos that are >= 50% of it (else 2.5 m) -- replaces (c), which gave thinly
# measured old vintages 2.0 m. (d) PASSES and is selected, and is now fuse_sites.py's
# default (`auto`); the oracle scores the production function itself.
# Network only in `fetch` (the registry's three ArcGIS hosts -- Vancouver's is the generic
# services.arcgis.com, shared by every ArcGIS Online org, but the layer path is fixed by the
# registry); a cached pull is reused (refused if
# area.geojson's bbox changed), --refresh re-pulls it. `score --pool-anchor frame --out
# <dir>` is the rule-3 anchoring sensitivity, never read by verdict.
python scripts/inventory_oracle.py fetch bend gainesville vancouver
python scripts/inventory_oracle.py score bend gainesville     # ~100 s for both, no GPU/network
python scripts/inventory_oracle.py verdict
# Mapillary has no depth: `per-rig` (issue #53) reads runs/<name>/camera_heights.json, a
# per-rig-class height measured by scripts/mapillary_height.py (bearing fixed point + #76's
# scale identity, a pre-registered rule, then a production gate). OPT-IN, and since #89 it
# applies NOTHING: B read as a fixed point has no validated estimator in any city (rule V:
# at the model's full noise both the line and the local crossing read +0.25-0.53 m high at a
# 1.8 m rig), so rule 3 reads b_unvalidated everywhere, #53's Annapolis 2.376 m is withdrawn,
# every group is 2.6 m and every table says recommended: false -- docs/mapillary-camera-height.md s8.
# #89: B is read as a fixed point; --validate FIRST (simulation on each city's real view graph,
# rule V picks the line or the local-crossing estimator per city; ~15 min on 10 workers, resumable).
python scripts/mapillary_height.py --validate richmond laurens clovis morgantown annapolis
# ...--exploratory adds the #98 review arms (B at h_true, oracle-clean B, local slope, noise-0
# cells: estimator_validation_exploratory.csv); rule V never reads them. docs s8.3.
python scripts/mapillary_height.py richmond laurens clovis morgantown annapolis
python scripts/fuse_sites.py runs/annapolis --camera-height-m per-rig --out /tmp/s.jsonl
# #87: B read at one association height is pulled toward it; as a fixed point it meets A (doc s7).
# Its line fixed point amplifies bias by 1/(1-b_B); #89: neither estimator passes rule V in any city (docs s8).
# `simulate` now draws the null at the injected noise (-> simulate_matched.csv); #87's committed
# simulate.csv was full-sigma at every noise scale and reproduces with --null-unmatched.
python scripts/height_gap.py sweep richmond --group gopro/max --sequences  # + simulate/gt/verdict
```

## Fusion scored against RampNet GT

```bash
# Score fusion against RampNet GT in world space: world P/R, the union-recall
# decomposition, stage-4 promotion calibration, vintage + match-radius ablations.
# Reads ../RampNet/benchmark/<city>/{verdicts.json,records.jsonl} as data (no
# RampNet code import); writes runs/<city>/fusion_eval/{report.md,*.csv}.
python scripts/eval_sites.py paterson
python scripts/eval_sites.py paterson --vintage-ablation
# --label-type T (#168; default CurbRamp, which keeps refusing a file that ran any other type)
# loads and fuses only T's detections and writes fusion_eval.<T>/; a bundle whose records did
# not run exactly T is refused (#194). It REFUSES a type whose
# benchmark tier is not 0.55, so Crosswalk (0.23) today: the GT join is still keyed to 0.55.
```

## Heatmap grid and sub-cell decode

```bash
# HEATMAP GRID (issue #111; docs/heatmap-grid.md). RampNet's heatmap is an 8x bilinear upsample
# of a stride-32 map, so every detection sits on residue 3/4 of an 8-cell block. `grid` is the
# census per run and tier; `sigma` re-fuses at the benchmark tier with sigma_peak_px 1.0 vs 2.31
# (one coarse cell's uniform quantization) at 2.6 m and auto and applies the pre-registered rule
# (verdict: KEEP 1.0). Writes docs/figures/heatmap-grid/data/. No GPU, no network.
python scripts/heatmap_grid.py grid paterson bend gainesville sao_paulo richmond
# ...the rare off-grid peak is a clipped plateau (#151 q2; doc section 5): decode.py finds peaks on
# clip(heatmap, 0, 1), so a peak > 1.0 is a flat top and its raster-first pixel wins (skimage 0.26's
# stable sort; scikit-image is pinned to 0.26.0 in requirements.txt since PR 158, and the tie order
# is also pinned in tests). `offgrid` is the census (prints only; --out writes the committed CSVs);
# `offgrid-heatmaps` (GPU) checks it on real heatmaps of the local decode panos (46/46). The one
# off-grid peak below 1.0 (Paterson, 0.57) is not a clip: it is consistent with (reachable by,
# not reproduced) a float32 near-tie of its two knots (`offgrid-tie`, GPU, fetches the pano once);
# `offgrid-tie-backend` shows the off-grid counts are this GPU's numeric backend, not the model's.
# Both write the committed data dir by default and reproduce only on the stack their meta.json
# records (they print a WARNING if this machine differs): elsewhere pass --out <scratch>.
python scripts/heatmap_grid.py offgrid --results <runs...> --labels <raw_labels.geojson> --labels-user <ai user_id> --unmatched runs/vancouver/provenance_gate/unmatched.csv
python scripts/heatmap_grid.py offgrid-heatmaps
python scripts/heatmap_grid.py offgrid-tie
python scripts/heatmap_grid.py offgrid-tie-backend
python scripts/heatmap_grid.py sigma paterson bend gainesville sao_paulo richmond
python scripts/eval_sites.py paterson --sigma-peak-px 2.31 --out /tmp/eval_s231   # one cell
# SUB-CELL DECODE (#111 decode half, docs/heatmap-grid.md section 4). OPT-IN, default argmax:
# `main.py --decode gaussian` / `reinfer.py --decode` place each peak by RampNet#221's rule
# (detectors/decode.py; detectors/rampnet_subcell.py is RampNet's subcell.py VERBATIM, hash-pinned
# by tests/test_decode.py -- vendored because the Hub package does not ship it yet). Same peaks,
# same scores; only (x, y) move: median 1.5 heatmap px per axis, p99 3.5, max 8.7 measured (a
# re-anchored peak can move about one coarse cell). A run is BOUND to its decode (manifest
# `detection_decode`), gaussian records carry "detection_decode": "gaussian" (argmax records and
# submission records are byte-identical to before; manifests and sites_meta gain the key), and
# fuse_sites / reinfer --verify /
# --write-band-file / send_to_ps.py refuse a mix (--allow-mixed-decode, recorded); eval_sites and
# provenance_gate (and agree_rate, site_explorer, gsv_partial_pose, mapillary_tilt) refuse a
# non-argmax run (bundles and live labels are argmax), so a gaussian city has no provenance
# gate yet. A mixed send under --allow-mixed-decode records the full mix. A gaussian
# campaign beside live argmax labels is a whole-city frame change and Jon's call.
# The measurement: one forward pass, both decodes (GPU `detect`), then CPU steps.
python scripts/subcell_decode.py residual --rampnet-root ../RampNet   # reads the committed decode/ outputs
python scripts/subcell_decode.py sigma-table paterson bend gainesville sao_paulo richmond --sigma 4.24 3.67
python scripts/subcell_decode.py world laurens_gsv --split laurens_gsv --results runs/laurens_gsv/results.jsonl     --decode-file docs/figures/heatmap-grid/data/decode/decode_laurens_gsv.jsonl.gz --work-dir /tmp/w
python scripts/subcell_decode.py figures
```

## Seam band (--border keep / wrap)

```bash
# SEAM BAND (#130; docs/seam-band-130.md). OPT-IN, default exclude: the peak finder drops every
# peak within 10 heatmap px of the heatmap edge (skimage's exclude_border default), so the 20
# columns at the 360-degree seam -- coarse columns 0 and 127 of the exact x8 upsample, 5.6 deg of
# azimuth -- never yield a detection. `main.py --border keep`
# / `reinfer.py --border keep` use RampNet's rule instead (exclude_border=False, NO NMS across the
# seam, so a straddling ramp can give two peaks). `--border wrap` (#130 follow-up) is keep plus NMS
# wrapped across the seam (skimage's finder re-implemented on a cylinder, decode._cylinder_peaks;
# tested against a brute-force cylinder incl. clipped ties), this repo's own rule: one peak per
# straddling ramp; bound and guarded like keep, a frame of its own (keep/wrap mixes are refused too);
# estimated on the committed Laurens data to remove 3 of keep's 15 gained peaks at 0.30 and the
# one duplicate site (seam-band-130.md section 9). Bound exactly like the decode: manifest
# `detection_border`, keep records carry "detection_border": "keep" (exclude records and
# submission records byte-identical), fuse_sites / reinfer --verify / send_to_ps.py refuse a mix
# (--allow-mixed-border, recorded; send_to_ps also reads sibling runs/*/ campaigns on the same
# endpoint, so a re-run under a new --name is caught), --write-band-file refuses it outright, and eval_sites (via
# es.require_bundle_frame: agree_rate, site_explorer, gsv_partial_pose, mapillary_tilt) and
# provenance_gate refuse a keep run (bundles and live labels are exclude). detect_from_store.py
# stays exclude. RULE: a NEW city may use --border keep from its first run; an EXISTING city only
# under a new --name, and shipping it beside live exclude labels is Jon's call.
# The measurement (Laurens, both arms; CPU): `check`/`peaks` on makelab2 where the #111 coarse maps
# live, then `world` anywhere; `verify` re-derives summary.json from the committed data, no network.
python scripts/seam_band_130.py check laurens --results runs/laurens/results.jsonl --coarse-dir /homes/gws/jonf/decode111/coarse/laurens
python scripts/seam_band_130.py peaks laurens --results runs/laurens/results.jsonl --coarse-dir /homes/gws/jonf/decode111/coarse/laurens
python scripts/seam_band_130.py world laurens --results runs/laurens/results.jsonl --peaks runs/laurens/seam_band_130/peaks.run.jsonl
python scripts/seam_band_130.py summary && python scripts/seam_band_130.py verify
```

## Reprojection residual

```bash
# Leave-one-view-out REPROJECTION RESIDUAL (issue #36; findings in
# docs/reprojection-residual.md). GT-free: for every site with >= 3 operational views,
# drop each view, re-solve the site from the rest (an information-form subtraction) and
# compare with what that view emitted, in heatmap px and metres; plus a range-scale fit
# (member - held-out = s*g exactly under a range scale k, s = 1 - 1/k), pooled and per
# capture year. GT-anchored: project the full and the leave-that-pano-out site into each
# judged benchmark pano and compare with the reviewer's box centre / missed click. No GPU,
# no network; reads runs + ../RampNet/benchmark as data, writes
# <out-root>/<city>/reprojection/ and <out-root>/_summary/reprojection/. Reads sites.jsonl
# when it matches the model (it says STALE if results.jsonl grew since); --refuse re-fuses
# in memory, which is what the published tables use. A regression check for any new city,
# source or rig: it needs no ground truth.
python scripts/reprojection_residual.py paterson --camera-height-m 2.6 per-pano --refuse
python scripts/reprojection_residual.py bend paterson gainesville sao_paulo richmond     clovis laurens laurens_gsv annapolis morgantown --camera-height-m 2.6 per-pano     --refuse --publish docs/figures/reprojection-residual/data
```

## PS server-side clustering eval (Richmond, beyond Richmond, Vancouver)

```bash
# Score Project Sidewalk's SERVER-SIDE label clustering against RampNet GT (SW#4706 step 1;
# protocol + findings in docs/ps-clustering-eval.md). Pulls the city's CurbRamp labels and
# the server's clusters from the v3 API, maps every AI label back to its stored detection,
# and scores the deployed partition, the PS algorithm re-run at a threshold sweep (on the
# server's positions and on the labeler's raycast), and fuse_sites.py, all with one scorer.
# The headline metric is COVERAGE (a cluster of that arm within the match radius); the
# `recall (union)` column is eval_sites' definition, which credits a self-detected ramp
# whether or not any cluster landed on it, and is kept only for the tie-back — read the
# `no cluster` column beside it. Needs THREE packages the pipeline does not
# (`pip install pandas scipy haversine`; the script says so if they are missing) —
# deliberately not in requirements.txt, since this is an analysis tool, not the pipeline.
# The pure scoring (`score`, `near_cluster_rate`, `size_precision`, `wilson`, the inversion,
# the report rows) lives in `scripts/clustering_metrics.py`, pandas/scipy-free, so CI covers
# it (#133); `eval_ps_clustering.py` re-exports every name.
# --ps-script points at SidewalkWebpage/scripts/label_clustering.py for the
# verbatim-reproduction check. The two API pulls are cached in the output dir and REUSED on
# a re-run (the run prints how old they are) — pass --refresh to re-pull, since the server
# re-clusters nightly. --camera-height-m sets the scoring frame (the server's own is
# 2.341219672825709) and picks the default output dir, so the two frames never overwrite
# each other. report.md/arms.csv are git-tracked like manifest.json; the two API geojson
# are not, so the report records each pull's url, fetch time, sha256 and feature count.
# It also takes per-pano / auto / per-rig (#56), resolved by fuse_sites.load_at_height -- the one
# resolver fuse_sites, eval_sites and mined_precision share -- into ps_clustering_eval_<mode>/;
# the report says how many panos fell back to 2.6 m (Richmond, Mapillary: all of them).
# --label-type T (#168; default CurbRamp) makes the API pulls, the label filter, the pixel map,
# the offline synthesis and the fusion arm T's, and the default dir gains .<T>, but
# run() still REFUSES any T but CurbRamp: the PS threshold arms are the server's CurbRamp cut.
# The committed Richmond reports are PINNED to the cached 2026-09-21 pull (--labels/--clusters):
# a fresh pull now holds ~3.4k band labels from results.band.jsonl and the 72 posfix3seq panos'
# raw-GPS labels, so against results.jsonl it refuses (unmapped AI labels) -- correct behaviour.
python scripts/eval_ps_clustering.py richmond --server https://sidewalk-richmond.cs.washington.edu
# BEYOND RICHMOND (#106; docs/ps-clustering-eval.md "Beyond Richmond" + "City-inventory
# scoring"). --offline scores a city with NO server: one label per stored detection >= the
# tier (rig-masked) at send_to_ps's integer pixel, placed by ps_placement.py -- the server's
# own estimator ported exactly (SW's 59-case parity fixture, tests/fixtures/). Regions are the
# NEAREST STREET's (the server's insert rule; --server only GETs /v3/api/streets), not
# point-in-region-polygon (6% wrong on Richmond). --offline-check (live mode) proves it:
# Richmond/Laurens placement exact to 1e-6 m (gated on ALL labels); all-AI 7.5 m partition
# Richmond 0.996 / Laurens 0.945 (1.000 / 1.000 with live humans). Regions snap to OPEN
# streets only, as the server does (/v3/api/streets returns all). --results reads
# another file (Laurens is live from results.raw.jsonl), --split names the benchmark split,
# --mask-rig for a live city whose rig labels were soft-deleted. The PS partition is BLOCKED
# (exact: single-linkage components at max t + 0.5 m), so ps_citywide runs at any size.
# fusion_server+attach = one pre-declared bearing rule for unplaceable labels (15-60 m along
# the ray, 3 m perpendicular; never tune it on GT). Pooled (10 cities; Budapest excluded --
# its local file is partial): the server rule fragments ~2x fusion (frag 5 m 0.24 vs 0.12) at
# level coverage (0.872 vs 0.876); a 12.5 m cut gets most of the way to fusion's fragmentation
# (0.15 vs 0.12) but costs 3.8 pts coverage -- no constant fixes it. Unplaceable labels are real ramps (0.96 precision) and
# 93% attach. Part 2 (city inventories, pre-registered on #106): NOT ESTABLISHED -- fusion's
# split advantage in Gainesville holds at `auto` and reverses at 2.6 m (Gainesville alone:
# it holds at 2.6 m in Bend and in the Part 1 pool); Bend misses the 5-pt split bar.
# Five runs (bend clovis morgantown annapolis richmond) predate the storage floor: their 0.30
# tier IS their 0.55 tier. The pooled driver is resumable (results, streets and verdicts
# sha256 + SCORER_VERSION; bump SCORER_VERSION by hand when a number can move), pulls each
# city's streets once, and REFUSES (exit 1, pooled outputs untouched) when any cell is
# missing or stale, unless --allow-partial.
python scripts/eval_ps_clustering.py bend --offline                      # -> ..._offline_t0.55/
python scripts/eval_ps_clustering.py laurens --split laurens_mapillary --results \
    runs/laurens/results.raw.jsonl --min-confidence 0.3 --mask-rig --offline-check \
    --server https://sidewalk-laurens.cs.washington.edu
python scripts/clustering_eval_pooled.py            # every (city, tier, frame) cell, then pool
python scripts/clustering_eval_pooled.py --pool-only   # -> runs/_pooled/ps_clustering_eval/
python scripts/inventory_clustering.py score bend gainesville && python scripts/inventory_clustering.py verdict

# DUPLICATE LABELS (#255; offline, stored pulls only; docs/data/vancouver_dups/). `pairs` lists AI
# labels a city holds twice, from its rawLabels CSV. `score` re-runs the Vancouver server-label arms
# with and without them. Neither removes anything from a server.
python scripts/duplicate_labels.py pairs vancouver-wa AI_LABELS.csv.gz --out pairs.csv

# CLUSTER-REVIEW GT (RampNet#224; protocol RampNet docs/cluster_review_protocol.md, rubric
# RUBRICS.md §6 -- those, the gallery, rampnet/cluster_review.py and the bundle live ONLY on
# RampNet branch cluster-review-224 for now, linked at e869be2 (PR #280) in
# docs/ps-clustering-eval.md; TODO: repoint to RampNet main once it merges).
# export_cluster_review.py samples OSM intersection / mid-block units (seed 224, 20 per stratum, 15% no-label, >= 60 m apart, 30 m windows by SERVER position; sampling rule v2
# drops any window touching a bridge / covered / layer>=1 way or a street below grade --
# `grade_separated`, protocol rule 6b) and writes a
# bundle into RampNet: snapshot.json + corners.jsonl (each label with its `deployed` and
# `fusion_server+attach` seed group -- inventory_clustering.server_arms, whose fusion arms come
# from fuse_server_labels, the helper score_server_arms also calls; checked against
# split_figures/state.pkl), Esri aerials and
# 45 deg / 512 px crops cut on makelab2 from the sharded PS store (site_explorer's worker; item
# `path` + job `draft_width`). Resumable; never re-samples corners.jsonl; reconciles crops and
# aerials. The run dir's inputs are read in place (the work dir, default
# runs/<city>/cluster_review, may sit inside it). cluster_review_score.py reads assignments.json AS DATA
# (no RampNet import), rebuilds every #56 arm, applies inventory_clustering.assignment_metrics +
# the pre-registered rule (fusion_server+attach vs ps @ 7.5 m) and the inventory calibration; with
# no assignments.json it writes a "NO GT YET" report and exits 0. Every arm scores the SAME labels:
# human labels out, a label an arm does not hold = its singleton. A `cant_judge` unit (reason
# required) counts in no metric and is listed with its reason. It refuses deployed clusters /
# results.jsonl whose sha256 differs from snapshot.json (--allow-arm-mismatch, recorded). Nobody but a human reviewer in
# RampNet's cluster_review_gallery.py writes an assignments file. The decision is headed
# "pre-registered" only for rater A's full pass. Anything else is REFUSED before an arm-level
# number exists (RampNet protocol Amendment 5, S1: one rater who knows the hypothesis must not
# see arm tables mid-study) -- a pilot or partial pass always, a role-b retest until the bundle's
# assignments.json is A's full pass; --allow-partial-descriptive overrides, headed DESCRIPTIVE
# and recorded. The report names the labeler commit it ran at (and any dirty tracked .py).
# The frozen inputs (label pull, deployed clusters, results.jsonl, streets, osm.json, inventory)
# are untracked; their sha256s and locations are in the doc's "Frozen inputs" table.
# --run-dir: a run dir holding the Vancouver run and those inputs, e.g. runs/vancouver
python scripts/export_cluster_review.py vancouver --run-dir runs/vancouver \
    --bundle ../RampNet/benchmark/vancouver/cluster_review [--no-crops] [--skip-aerial]
python scripts/cluster_review_score.py vancouver --run-dir runs/vancouver \
    --bundle ../RampNet/benchmark/vancouver/cluster_review    # -> runs/vancouver/cluster_review/score/
# CORNER INVENTORY (RampNet#238; protocol + results docs/corner-inventory.md). Every eligible
# #224 unit (no sampling; OSM functions imported from export_cluster_review.py, eligible counts
# asserted against the exporter's), legs walked out to 20 m; oneway same-name carriageways
# (within 90 deg) and *_link slip lanes (within 60 deg) merge by OSM tags, then any legs within
# 30 deg chain (angle alone left divided-road medians as corners -- review B1), corners =
# sectors between legs; state per unit / corner = present (operational fused site, or deployed
# cluster) > absent (a run pano within 25 m of the corner point) > unobservable. CAUTION: a
# store-built run holds the LABELED panos (+ a 300-pano unlabeled sample), so "observed" is
# conditioned on a label having been made nearby -- read every absence number with that.
# `census` makes one streetlevel metadata request per pano (no image), cached with fetch time.
python scripts/corner_inventory.py build --run-dir ../sal-vancouver/runs/vancouver \
    --osm ../sal-cluster-review/runs/vancouver/cluster_review/osm.json \
    --units224 ../RampNet/benchmark/vancouver/cluster_review/corners.jsonl \
    --out runs/vancouver/corner_inventory
python scripts/corner_inventory.py score --out runs/vancouver/corner_inventory
# --split-wide (#169; amendment of 2026-11-06 in docs/corner-inventory.md; default OFF, so the build
# above reproduces byte for byte): every sector > 150 deg gets a phantom leg opposite each real leg
# that is >= 30 deg inside both bounds, so a T's far side is two corners. Records add phantom_legs /
# phantom_start / phantom_end. corner_labels.py reads this table: same inputs as above, plus
#   --split-wide --out <dir>
python scripts/corner_inventory.py census --out runs/vancouver/corner_inventory   # network
python scripts/corner_inventory.py score-assignments --out runs/vancouver/corner_inventory \
    --assignments ../RampNet/benchmark/vancouver/cluster_review/assignments.json
python scripts/corner_inventory.py figures   # docs/figures/corner-inventory/ from committed
#   counts.csv + decision.json only (matplotlib); byte-reproducible, re-run leaves git clean
# Vancouver split examples (#56): ramps one arm splits and another does not, drawn on Esri
# aerial tiles at SERVER placement (every cluster placed) -> docs/figures/vancouver-splits/
python scripts/split_figures.py            # --rebuild recomputes the cached partitions
# VANCOUVER (#56, scored under the amended scope pre-registered on #56; docs "Step 2"). No
# RampNet GT and a run rebuilt from the pano store that the gate STOPPED (heatmap plateaus,
# #111), so the confirmatory arms are the server's own labels only: deployed, ps@t on server
# positions, fusion_server, +attach. The CONFIRMATORY fragmentation test is metric (b), the
# near-cluster proxy (share of clusters with another cluster within 5/7.5/12.5 m; SERVER
# frame for arms with label ids), and it came out against Part 1: fusion_server read MORE
# near pairs than ps @ 7.5 m, not half. The inventory split is DESCRIPTIVE there and
# frame-dependent (each arm reads best in the frame it clusters in; the `label_set: mapped`
# rows of inventory_clustering/report.md compare the frames on one label set) -- never quote
# it as the confirmatory answer. `--no-gt` skips the GT join; `--ai-user` names the AI account
# so the 22% of its labels the rebuilt run does not reproduce pixel-exactly still count as AI
# (never placeable; they enter fusion_server at the tier; an error with --offline). Without it
# such labels are refused (#105). Other GT-free output: partition agreement (ps_repro +
# --offline-check), the deployed-partition diagnostics, validation-based precision by cluster
# size from HUMAN votes (validation_precision.csv). Inputs are FROZEN: the gate's
# raw_labels.geojson, clusters + streets pulled once into ps_clustering_eval/; pass them by
# path and never --server/--refresh (a missing pull is a stop, not a re-pull). No --mask-rig:
# the rig labels are live. `--offline` at 0.55 / 0.30 and the fusion arms at auto / 2.6 /
# per-pano are EXPLORATORY (rebuilt-run detections). A bare `inventory_clustering.py score`
# scores Bend + Gainesville only; Vancouver only when named, and it reads
# ps_clustering_eval/streets.geojson (refuses if absent). Replication block in the doc.
V=runs/vancouver; P=$V/ps_clustering_eval
python scripts/eval_ps_clustering.py vancouver --no-gt --ai-user 51b0b927-3c8a-45b2-93de-bd878d1e5cf4     --labels $V/provenance_gate/raw_labels.geojson --clusters $P/clusters.geojson     --streets $P/streets.geojson --offline-check --ps-script <SW 0062ed0>/scripts/label_clustering.py
#   ...the same with --camera-height-m auto / per-pano -> ps_clustering_eval_{auto,per-pano}/
python scripts/eval_ps_clustering.py vancouver --offline --no-gt --min-confidence 0.3     --streets $P/streets.geojson      # exploratory; and at 0.55
python scripts/inventory_clustering.py score vancouver                # descriptive, no verdict
```

## NoCurbRamp labels from absent corners (#169)

Write-up: [corner-labels-169.md](corner-labels-169.md). One NoCurbRamp proposal per corner that is
absent in the corner table under `--arm/--variant` (default `fusion/primary`) and not excluded by the
city's ramp inventory under `--na-read`. That flag is REQUIRED: `count` = any inventory point excludes;
`discount` = `NA` with no `RAMPTYPE` does not. Gallery 243 settled `discount` as primary (PR #180);
`--na-read-settled` records that in `build.json`.

- `export` refuses proposals that do not match the `build.json` beside them, or a build from a dirty
  tool.
- `export` of placed labels needs `--endpoint`. Every server has a list of the corners sent to it (`sent_corners.py`),
  tracked in git: `runs/_sent_corners/<server>.jsonl` **in the main checkout**, whichever worktree a command runs in.
  `send_to_ps.py` adds a line's corners before it posts the line, and no reply takes them out. `export` leaves out a
  corner that is in the list, by id or because its label is within 7 m of a sent one (why 7: `SAME_PLACE_M`), and every
  panorama in the list. Of two corners in one export within 7 m on two panoramas it keeps the first. **Commit the list and the `.submission.json` to `main` and push right after every send, and
  pull before every export:** a machine without the list cannot know. The main checkout needs a `.gitignore` that
  keeps the list, or `export` refuses.
- **Send missing-ramp files only from a checkout that has `sent_corners.py`.** An older one checks nothing and lists
  nothing. `export` and `send_to_ps.py` print the list they use and how many corners it holds: it must be the main
  checkout's. While that checkout is on a branch without the list, the list looks empty: if labels were ever sent to
  that server, stop.
- The lists are public with this repository. A city that is not public needs an answer of its own before its first send.
- `send_to_ps.py` refuses a file with a corner or a panorama that went to that server from another file, or with
  one corner twice (the same id, or two labels within 7 m of each other on different panoramas); no flag overrides
  it. A failed send is finished by sending the same file again. Its corners stay in the list even if the server
  took none of them: to let one out again, look on the server that its label is not there, then delete its row.
- `corner_labels.py add-sent --endpoint URL FILE` puts every corner of a file sent before the list existed into it.
- `export` leaves out placed corners that are not residential, and refuses an `--out` whose `.submission.json` git
  would not keep: use `runs/<name>/results.jsonl`, or another repository.
- `export` of placed labels also needs `--sent FILE` for each file already sent, or `--nothing-sent`; a copy of
  the build folder cannot know what was sent from another. `--nothing-sent` is refused when a file an
  earlier export wrote was sent (`export.json` keeps them all, under `earlier`), and `--sent` when the file
  shows no sign of a send. The signs are `<file>.submission.json` and the `.submitted` sidecars, renamed
  ones included, and the file being named in any server's list. An empty `<file>.submitted` with nothing else
  is not a sign.
- Corners and panoramas in a `--sent` file are left out, whichever server it went to. So send the file that went
  to a test server to production as it is (its sidecar put aside), then export the rest. `export.json` lists the
  corners under `left_out`: not residential, already sent, at the place of a label sent under another id, never sent
  but on a panorama that already carries a sent label, and near another label of the same export (with the metres).
- `export` never overwrites a sent file. It refuses when an earlier placed export that is not sent yet
  shares a corner or a panorama with the new one: send that file first and name it with `--sent`, delete
  it, or export to its name. (Provisional.) Look-at exports (`--unplaced`) are exempt.
- For files not sent yet it checks only those this folder's `export.json` names, where it names them. So
  `--nothing-sent` is also your word that no copy of the build folder, and no file moved elsewhere, has labels
  sent or waiting to be sent.
- `rank` takes validator-ai's ranked CSV (columns by flag) and drops nothing.

### Labels on the curb (rule D2) and a pilot file

Rule and evidence: [nocurbramp-placement-d2.md](nocurbramp-placement-d2.md). `build` alone puts the label
where a map says the corner is; `send_to_ps.py` refuses a file with such a label (no `placement`), and no
flag overrides it. `place` needs numpy, scipy, Pillow, torch and transformers, and Mask2Former in the
Hugging Face cache (`--download-model` fetches it).

```bash
B=<build dir>; W=<work dir>     # both outside the checkout; the file to send goes in runs/<name>/, inside it
R=runs/<city>_nocurbramp; URL=https://<server>/ai/submitLabelsOnPano
python scripts/corner_labels.py build --na-read discount --na-read-settled --corners <corners_full.jsonl> \
    --run-dir <run> --out $B [--sidewalk-presence <sidewalks.geojson> --sidewalk-keep <FIELD>=<values>]
# one seeded order, one corner per intersection; --exclude-* leave out what is rated or already sent
python scripts/nocurbramp_place.py draw --dir $B --out $W/order.csv --stratum residential \
    --exclude-units $W/exclude_units.txt --exclude-panos $W/exclude_panos.txt   # [--on-disk <store>]
# stops and lists <work>/panos_needed.txt when a panorama is missing; resumes from its cached label maps
python scripts/nocurbramp_place.py place --dir $B --panos <store> --work $W --order $W/order.csv --labels 200
python scripts/corner_labels.py export --dir $B --proposals $B/proposals.placed.jsonl --out $R/pilot.jsonl \
    --endpoint $URL --nothing-sent      # after a send: --sent $R/pilot.jsonl (repeatable), and a new --out
python send_to_ps.py $R/pilot.jsonl --dry-run
# a dry run skips most guards; this asks them all, with the key a send would use, and sends nothing
python scripts/presend_guards.py $R/pilot.jsonl --endpoint $URL
# after the send, commit and push the list it names and $R/pilot.jsonl.submission.json
```

## Range-aware clustering distance (#215)

```bash
# RANGE-AWARE DISTANCE (#215) -- a pre-registered STUDY, not production; docs/uncertainty-distance.md.
# uncertainty_distance.py (repo root, numpy + stdlib) keeps PS's 7.5 m tolerance in every direction and
# adds an along-ray term that grows with flat range; eval_ps_clustering.unc_partition runs the PS
# algorithm over it. `fit` re-fuses the seven non-Richmond fit cities in the server frame (2.341 m,
# flat, cap 12 m, gate off, tier 0.55), places every member with ps_placement, drops sites within 50 m
# of a benchmark pano, and fits sigma_theta per source (far band, Gaussian + uniform mixture) plus the
# pre-registered grid. Read-only on runs/ and the benchmark; no network; never touches Richmond.
# Needs pandas scipy haversine (analysis-only). Writes runs/_pooled/unc_distance/fit.json (tracked).
python scripts/unc_distance_study.py fit --runs-root runs --benchmark-root ../RampNet/benchmark \
    --out runs/_pooled/unc_distance
# Phase 1b (scoring: the unc arms on Richmond, the human-only check, the verdict) is not built yet.
```

## Runs rebuilt from the pano store; provenance gate

```bash
# A RUN REBUILT FROM THE PANO STORE (issue #56; runbook in docs/ps-clustering-eval.md, "Step 2").
# For a city whose results.jsonl was not kept and whose panos have partly left GSV (Vancouver).
# detect_from_store.py reads pixels from the PS pano store (<id[:2]>/<id>.jpg or flat) and the
# pano block from the server's /backupImage/<id>/metadata (sequential, spaced, 429 honoured,
# cached per id in store_metadata/; source_detail "ps_store", no links/history/depth), and runs
# them through main.py's detect/record/resume path. The id list (labels' panos + a seeded
# unlabeled sample) is frozen in store_ids.txt on first use; store_selection.json (which binds
# the resolved store, layout and SERVER, checked on every call) and store_sampled_ids.txt are
# git-tracked. --metadata-only needs no model. The metadata 404 is cached as
# `metadata_404_null_field_or_no_file` -- NOT "no backup": the server 404s on a null pano_data
# field (usually camera_pitch) as well as on a missing file. jpg_missing and that 404 are
# poison-guarded (> 5% of a pass, min 20: not cached; --accept-skip-rate after a hand check).
# A store JPEG that is not the whole panorama (its shape is not the recorded one or, from 5000 px
# up, its width is not the recorded width times a power of two, e.g. 13312x6656 for 16384x8192;
# store_frame.py, #238) fails as `jpg_wrong_frame`: never cached, so the pano stays pending until
# the store file is repaired. Those panos are listed in store_wrong_frame.jsonl (rewritten by every
# pass, --metadata-only included) and counted as `wrong_frame` in the manifest's run entry;
# provenance_gate.py leaves them and their labels out of its coverage floor and always prints how
# many (0 included), corner_posdetect.py select treats them as unusable.
# A store-built run is fenced off both ways: main.py refuses a manifest with `pixels`, the
# runner refuses a run dir main.py wrote, and send_to_ps.py refuses the file when it carries
# CurbRamp labels (those are the live ones; --allow-store-file overrides). A store-built file of
# other types only, e.g. NoCurbRamp, passes, and the record's `store_built` says why (#169).
# provenance_gate.py then checks that the rebuilt run can stand in for the deployed one. The
# match rule is in COARSE heatmap cells since #111 (2026-09-30; `--rule coarse-cell`, the
# default): Arm S (always, the store run) and Arm Z (optional, --control: a zoom-3 control on
# 200 seeded labeled panos via --draw-control then reinfer.py --ids) each match a label when a
# >= 0.55 detection lies within +/-1 coarse cell = +/-(8W/1024+1) x, +/-(8H/512+1) y
# (Chebyshev, seam-wrapped), >= 0.98 of joinable labels (exact_share at +/-1 px reported, not
# gated). Why cells: RampNet's heatmap is an 8x bilinear upsample of a stride-32 map, so every
# detection sits on residue 3/4 of an 8-cell block and a near-tie flips the argmax 7-8 cells on
# a small input change; the report counts matches by distance class and names that flip.
# `--rule pixel-96` reproduces the rule PR #108's Vancouver report ran under (Arm S
# +/-(W/1024+1) px, Arm Z +/-1 px; amended after the PR #96 review, before any Vancouver
# number); PR #108's committed report is reproduced by `provenance_gate.py vancouver --control
# runs/vancouver/control_zoom3.jsonl --rule pixel-96` -- without the flag the same path is
# overwritten with the coarse-cell reading. --control refuses a control pano not in
# control_ids.txt (--control-ids), and the report says how many drawn panos the control holds
# (Vancouver: 141 of 200; the other 59 are no longer served by id, so Z is conditioned on
# survival). UNDETERMINED unless nothing is pending and joinable >= 0.95 of labels with a store
# JPEG; STOP if unclaimed tier detections on labeled panos exceed 0.02 x joinable (unchanged).
# Vancouver under the coarse-cell rule (exploratory, #111; the #56 decision stands): still STOP
# -- S 0.930 (11.3% of its matches are flips; 4,268 of 4,477 misses are sub-0.55 at the spot),
# Z 0.987 passes, P 0.029 fails; docs/heatmap-grid.md. Both checks now say WHY a miss did not
# reproduce (#111 item 3; diagnostics, never a rule): the gate's unmatched.csv carries
# `miss_class` (below_tier_in_tolerance / tier_flip / below_tier_flip / beyond / ...; pixel-96
# exposes the tier classes, coarse-cell cannot), and reinfer.py --verify classes each
# non-reproducing pano (threshold / flip / off_grid / jitter / new_or_lost / border_band_only /
# pano_drift; --mismatch-csv PATH for the rows). harvest_depth.py --from-store indexes
# pano-tools' v3 .depth.npz in place (same index.csv schema; --check-store-frame N draws until
# N panos are checked against live payloads in the image frame and records the result in
# depth/store.json -- a mirrored index array fails, a payload Google has revised since reads
# `revised`; the index pass says "frame unchecked" without it). A store-bound depth dir is
# ALWAYS addressed with --from-store (--verify --rehash too): without it the call is refused.
# pano-tools' `unavailable` goes to unavailable.txt. depth_at_detection/gsv_ground_plane read
# *.json.gz payloads, not the index, so they do not see a store index yet.
python scripts/provenance_gate.py vancouver --server https://sidewalk-vancouver.cs.washington.edu --fetch-only
python scripts/detect_from_store.py --run-dir runs/vancouver --store <store> --server <server> \
    --labels runs/vancouver/provenance_gate/raw_labels.geojson --labels-user <ai user_id> \
    --sample-unlabeled 300 --seed 56 [--metadata-only] [--batch-size 4]
# ...--batch-size N (reinfer.py too; issue #2) runs N panos per forward pass; the pass ends
# with a `detector:` line (mean batch fill, seconds in forward, panos/s) to measure it by.
python scripts/provenance_gate.py vancouver
python scripts/provenance_gate.py vancouver --draw-control     # optional Arm Z, then:
python scripts/reinfer.py runs/vancouver --ids runs/vancouver/provenance_gate/control_ids.txt \
    --out runs/vancouver/control_zoom3.jsonl
python scripts/provenance_gate.py vancouver --control runs/vancouver/control_zoom3.jsonl --rule pixel-96
python scripts/harvest_depth.py runs/vancouver --from-store <store> [--check-store-frame 5]
```

## AI-vs-crowd agree rate

```bash
# AI-vs-crowd AGREE RATE (issue #31 goal 2; write-up in docs/agree-rate-gainesville.md).
# Compares the run's detections with the city's CROWD CurbRamp labels — read-only, nothing
# is submitted (an AI label on the server would contaminate the very baseline). Three GETs
# (rawLabels CurbRamp + NoCurbRamp, regions) are pulled ONCE into runs/<city>/agree_rate/
# and are the frozen snapshot: reused on every re-run, --refresh makes a NEW snapshot and
# every number moves with it. Two frames: PANO (the headline — crowd pixel vs detection on
# the SAME pano, RampNet's matcher geometry: x*1024/y*512, seam wrap, radius 0.022; no
# camera height, no placement error) and WORLD (a bound — PS's lat/lng vs fused sites, two
# independent placement errors, with a displaced-label chance floor printed beside it).
# Every AI figure at OPERATIONAL (0.30) + BENCHMARK (0.55); world at 2.6 m + per-pano.
# Regions come from the snapshot's completion_rate: partial regions count for crowd -> AI
# but never for AI -> crowd. Validation buckets use HUMAN votes only — the feed's `correct`
# is dominated by PS's own AI validator and is reported apart. Per-label rows key on
# `label_uid` (<city>:<label_id>). Stdlib + shapely (no pandas), so its tests run in CI.
# With ../RampNet/benchmark/<city> present it also adjudicates the disagreements against
# RampNet GT. --run-dir reads the run in place (read-only); outputs always go to THIS
# checkout's runs/<city>/agree_rate/. report.md + CSVs are git-tracked, the geojson not.
# Quote the pano headline WITH its matcher: one-to-one moves it ~6 pts vs any-detection
# (both are printed, plus the "shadowed" count). The per-pano ablation needs the untracked
# depth/index.csv beside results.jsonl; the report prints how many panos had a height.
python scripts/agree_rate.py gainesville --server https://sidewalk-gainesville.cs.washington.edu
```

## Server-side read (validation precision, auditor agreement)

```bash
# SERVER-SIDE READ (PR #119; write-up in docs/server-agree-check.md). Server feeds only, no run
# dir: (1) human-validation precision of the live AI CurbRamp labels, per label AND per cluster
# (the served clusters omit labels already marked incorrect, so labels are put back within 7.5 m
# first, approximating the server's complete linkage; never quote the served-cluster rate), and
# by tier with --results (joined on send_to_ps's pixel); (2) one auditor (--human auto = the human with the most CurbRamp
# labels) vs the AI. Headline = one-to-one vs AI clusters, quoted with its chance floor; any-
# cluster is coverage, never the headline. Validations come through PS's queue, not a random
# sample. Pulls cached in runs/<city>/server_agree/ (Laurens's tracked); as-served pulls go
# only to the untracked as_served/ subdir, the tracked copy is always redacted, and an unredacted
# pull at a tracked path is refused.
python scripts/server_agree_check.py laurens --human auto --results runs/laurens/results.raw.jsonl
```

## Live report

```bash
# LIVE REPORT (scripts/live_report.py; reports in docs/live-report/). Read-only, public API, public
# cities only. Counts the AI's live labels against a baseline, looks for panos sent twice, and
# compares the AI validator's Agree votes with human votes cast before them. The alarm rules and
# their false-alarm limit are at the top of the script.
# Exit status: 0 quiet, 10 an alarm, 20 a city was not read, 30 both; 1 or 2 = it crashed or was
# called wrongly, so there is no report.
# Nothing is overwritten: <date>.md, then <date>-2.md. Hand notes go in <date>.notes.md. The answers
# and each report's JSON stay out of git, in <out>/raw/<date>/ (they hold user ids; the folder
# ignores itself); a second run that day (UTC) asks only for what is missing. To ask afresh, move that
# folder away.
# --baseline is docs/live-report/baseline.json, edited by hand after a send or once an alarm is
# settled; its "acknowledged" list holds accepted states by exact alarm text, with a digest
# of the labels behind it, so any change alarms again.
# --training-lists leaves out labels the validators trained on; without it the report says so.
python scripts/live_report.py --baseline docs/live-report/baseline.json --out docs/live-report \
    --training-lists <folder of the validator's training lists>
```

## Label-frame beta

```bash
# LABEL-FRAME BETA (issue #113). GSV equirects are rig-frame, so a detection's row is in the
# image's frame while a human PS label's pano_y is off by beta x T(b), T = pitch cos b +
# roll sin b (streetlevel's sign). Fits beta from labels paired with the nearest detection on
# the SAME pano (3 deg of bearing, 4/6/10/15 deg of elevation; pano-clustered SEs; rig-masked).
# The elevation window is a BIAS, not just noise: centred on diff 0 it truncates large shifts
# and reads low (6 deg: pool 0.863), so every fit also runs centred on T (reads high) and the
# two bracket beta; they meet by 10 deg, which is the headline. `run` pulls the city's labels
# once (read-only GET, cached, --refresh re-pulls) and reads pose + detections from
# results.jsonl; it REFUSES when > 1% of labels sit within 1 px of a stored detection (an AI
# account's labels pair with themselves at diff 0) unless --exclude-user names it. `pool` reads
# sidewalk-panorama-tools' vouched pool + pose scan (pinned by commit + sha256 in POOL_INPUTS)
# and a detections file made over those store panos; it is rebuilt end to end by `pool-ids`
# (the sorted pano list, reproduces pool_ids.txt byte for byte) -> `pool-detect` (GPU, ~2.8 h
# on the A40; writes model + commit + ids sha256 into .meta.json) -> `pool`. pool_ids.txt, the
# detections file, its meta, the original runner (it now refuses to run) and its log are tracked under
# runs/_pooled/label_frame_beta/; the API pull and the pano-tools CSVs are not.
# Results (10 deg): Gainesville 0.951 (SE 0.022); pool 0.902, legacy 0.881 / mid 0.909 /
# post179 0.943. The era gap is the POSE RECORD's, not the label era's: on the 3,518 pairs whose
# pano has both an XML and an npz pose, beta is 0.884 under XML and 0.953 under npz. Pose error
# attenuates beta, so all of these are lower bounds. NOT a placement coefficient (#116).
python scripts/label_frame_beta.py run gainesville --server https://sidewalk-gainesville.cs.washington.edu
python scripts/label_frame_beta.py pool-ids --pool <tilt-jm-pool.csv.gz> --pose <tilt-pose-jm.csv.gz> \
    --out runs/_pooled/label_frame_beta/pool_ids.txt
# pool-detect takes the pool and pose scan again for each pano's recorded size: a store file that is
# not the whole panorama (store_frame.py, #238) becomes an `error` line and is counted at the end;
# running it again tries every `error` line again, and keeps the lines it takes out in <out>.dropped.
# The first run (2026-09-29, runs/_pooled/label_frame_beta/pool_detect.py) had no such check; the
# scan's jpg sizes show none of its detected panos was one. That script now refuses to run.
python scripts/label_frame_beta.py pool-detect --pool <tilt-jm-pool.csv.gz> --pose <tilt-pose-jm.csv.gz> \
    --ids runs/_pooled/label_frame_beta/pool_ids.txt \
    --store /projects/makeabilitylab/sidewalk_panos/Panoramas --out <pool_detections.jsonl>
python scripts/label_frame_beta.py pool --pool <tilt-jm-pool.csv.gz> --pose <tilt-pose-jm.csv.gz> \
    --detections runs/_pooled/label_frame_beta/pool_detections.jsonl   # -> runs/_pooled/label_frame_beta/
```

## Per-type clustering (Crosswalk, NoSidewalk)

`scripts/clustering_per_type.py` measures how Project Sidewalk's server clustering treats Crosswalk
and NoSidewalk, offline, on a committed snapshot of public `/v3/api` pulls
(`docs/figures/clustering-per-type/data/`, gzipped). Findings and the replication table:
[docs/clustering-per-type.md](clustering-per-type.md) (SidewalkWebpage#6117, #210).

```bash
pip install pandas scipy haversine matplotlib   # analysis extras
python scripts/clustering_per_type.py all       # every published number, ~4 min, no network
python scripts/clustering_per_type.py figures   # the two figures + CSVs, byte-identical
# On your own pulls or another AI run:
python scripts/clustering_per_type.py step1 <pulls_dir> out.json [city ...]
python scripts/clustering_per_type.py step2 <pulls_dir>/<city> {sdot,osm} <gt_file> out.json
python scripts/clustering_per_type.py ai runs/<name>/results.jsonl <pulls_dir>/<city> out.json [--static-filter]
```

Notes:
- `label_id` is per city. Every subcommand reads one city's files at a time, so ids never meet
  across cities; `step1` still builds `<city>:<label_id>` and asserts it unique.
- The offline rule is rebuilt on exactly the labels the server clustered (the clusters API lists
  them); it reproduces 98-100% of served clusters, which is what makes the arms comparable.
- `ai` applies what `send_to_ps.py` would (the type's operational tier, rig mask and range gate)
  and treats every AI label as one user. `--static-filter` is off by default: in Richmond it drops
  real crosswalks. `--placement ps` places labels with the server's own toLatLng
  (`ps_placement.label_latlng`) instead of the labeler's flat raycast.
- `ai` also runs two detector-free controls (one point at each camera position). They score 70-82%
  on "more clusters than legs", so that share saturates with label density and cannot rank AI
  rules; quote it only beside the controls, and prefer clusters per leg or an inventory.

## Mined-positive precision

```bash
# Precision of positives mined from multi-view consensus (RampNet#158 step 1 /
# RampNet#102): for each site with >=3 operational panos and each judged benchmark pano
# nearby that is NOT one of its members (membership is the only test a real miner can
# apply — it has no verdicts), project the site into the pano (geo.ground_point_to_pano)
# and ask the reviewer's GT what is there. TWO denominators are reported side by side and
# they read the pre-registered rule differently, so never quote one alone: `hard-only`
# = tp/(tp+fp) is the rate at which mined targets are misses the model does not already
# make; `all-mined` additionally counts `already_detected` (the pano did detect the ramp,
# into a different site) as correct, because a miner cannot filter those out and the
# labels it ships for them are right. A verdict-FALSE detection at the site counts as a
# false positive under both (the reviewer looked there and said no). No GPU, no network;
# writes runs/<city>/mined_precision/{report.md,candidates.csv} (at 2.6 m; any other
# height writes mined_precision_<frame>/, e.g. _auto or _h2.20, like eval_ps_clustering;
# a pooled run over mixed heights names each, _h2.60+h2.20+...; a --placement run adds
# _placed-<label or placement file stem>) — one CSV row per
# candidate, always carrying the nearest GT point and its distance (`within_match` says
# whether it adjudicated), which is how the localization hypothesis gets tested.
# --radius may not exceed the 25 m ground-raycast range: past it no GT mark can be
# placed, so a candidate could only ever be counted false (refused, not silently wrong).
# --camera-height is the #101 range-anchoring knob. GSV's 2.2 m is the median measured
# from GSV depth payloads (#40/#41) -- a depth-frame height, 6-16% below what the imagery
# implies (docs/camera-height-study.md); Mapillary serves no depth, so richmond has NO
# measured height — and no constant helps there (a sweep is flat at 0.31-0.32 over
# 2.0-2.6 m and worse below), which is itself the finding.
python scripts/mined_precision.py richmond
python scripts/mined_precision.py paterson --camera-height 2.2 --radius 10 15 20
# Name several cities to ALSO get the pooled headline (runs/_pooled/mined_precision).
# The RampNet#158 decision numbers are pooled, so these two commands are what
# regenerates them — the PR-body table comes from exactly these. `site_id` is a
# per-run serial, so never pool by concatenating candidates.csv and grouping on it;
# the city column is there because (city, site_id) is the key, as with a PS label_id.
# --camera-height takes one value for all, or one per city in the order named; a value may
# also be per-pano / auto (#56, the shared resolver), and the report records the mode.
python scripts/mined_precision.py richmond paterson bend gainesville sao_paulo
python scripts/mined_precision.py richmond paterson bend gainesville sao_paulo \
    --camera-height 2.6 2.2 2.2 2.2 2.2   # richmond has no measured height; GSV does
# STEP 2 (RampNet#158, 2026-09-29; docs/mined-precision.md): the same check under
# per-rig/per-pano and auto heights on inputs frozen to step 1 (the 2026-09-21 gap fills
# are cut off; hashes in docs/figures/mined-precision/data/inputs.json). GSV's point
# estimates move from drop into visibility on both denominators, NOT decisively (each CI
# crosses a band edge); richmond cannot move (per-rig applies 2.6 m, #89).
# mined_precision_compare.py lays several --out dirs side by side (per city, range band,
# pooled, pooled GSV) from their candidates.csv, with mined_precision's own tallies.
python scripts/mined_precision.py richmond paterson bend gainesville sao_paulo \
    --camera-height per-rig per-pano per-pano per-pano per-pano --out /tmp/mp/perrig_perpano
python scripts/mined_precision_compare.py --cities richmond paterson bend gainesville \
    sao_paulo --mapillary richmond --arm a=/tmp/mp/h2.6 --arm b=/tmp/mp/perrig_perpano
# PHASE 2 (image-based placement; docs/mined-precision.md). --emit-sources writes, per
# candidate, the source view the pre-registered SOURCE RULE picks (nearest member camera;
# nothing GT-derived). RampNet's scripts/analysis/mined_placement_158.py runs a #48
# placement arm on those pairs; --placement FILE then adjudicates the placed pixel on the
# SAME candidates (paired), and --paired-base in the compare tool gives fixed/broken counts.
# Under the pre-registered 5 m world match, roma_local moves 9 richmond false positives
# into already_detected (9 / 0) - but that does NOT show it places the SITE's ramp: the
# post hoc attribution below finds 6 of the 9 land on a detection of ANOTHER multi-pano
# site 5.4-11 m away (>= 2 demonstrably a different ramp), and on GSV it turns 7 true hard
# positives into already_detected. Nothing helps on GSV. See docs/mined-precision.md.
python scripts/mined_precision.py richmond paterson bend gainesville sao_paulo \
    --camera-height per-rig per-pano per-pano per-pano per-pano --out /tmp/mp/roma_local \
    --placement docs/figures/mined-precision/data/placement/roma_local.jsonl
# POST HOC (after review): which fused site does each changed candidate's adjudicating
# detection belong to? own site (impossible by construction) / another multi-pano site /
# singleton / none, plus a strict all-mined sensitivity; --verify refuses unless every
# recomputed bucket equals the committed run's.
python scripts/mined_placement_attribution.py richmond paterson bend gainesville sao_paulo \
    --runs-root $FROZEN --camera-height per-rig per-pano per-pano per-pano per-pano \
    --arm roma_local=docs/figures/mined-precision/data/placement/roma_local.jsonl \
    --verify docs/figures/mined-precision/data/frozen --mapillary richmond
# STEP 3 (peak-anchored targets; docs/mined-precision.md). floor_infer_archive.py re-runs
# RampNet at the 0.1 storage floor on a pinned run's ARCHIVED panos (pano blocks untouched)
# and gates it (--check: >= 95% of panos reproduce their >= 0.55 detections; bend FAILED,
# 0.70). peak_anchor.py turns an anchor into a --placement file: emit the strongest
# [0.1, 0.55) peak within the 0.022 benchmark radius, or not at all (emit: false leaves both
# denominators). --own-site is a secondary read (other_site = closer to another fused site).
python scripts/floor_infer_archive.py --results $A/richmond/results.jsonl --panos $A/richmond/panos \
    --ids docs/figures/mined-precision/data/step3/richmond_ids.txt --out richmond.floor.jsonl
python scripts/peak_anchor.py --sources-root docs/figures/mined-precision/data/frozen/perrig_perpano \
    --cities richmond paterson gainesville sao_paulo --runs-root $FROZEN \
    --peaks richmond=docs/figures/mined-precision/data/step3/richmond.floor.jsonl --out /tmp/peak_flat.jsonl
```

## Site explorer

```bash
# Eyeball the fusion: one HTML card per site with a crop from every member view,
# a plan view (cameras/rays/error ellipses/fused 1-sigma) and the RampNet verdict.
# Crops are cut on makelab2's native-res archive and pulled back as a tarball, then
# cached under runs/<city>/explorer/crops/ (re-renders are offline).
python scripts/site_explorer.py richmond              # 40 GT-seen sites
python scripts/site_explorer.py sao_paulo --select fp # only the false positives
python scripts/site_explorer.py richmond --select fragment  # over-split suspects
python scripts/site_explorer.py richmond --inline     # one shareable file
# ...--local-panos <dir> cuts crops locally instead (no SSH; e.g. a RampNet bundle).
# A pano file that is not the whole panorama (store_frame.py, #238) is never cut: the card says so
# and the run prints how many it refused and how many it could not check by size. The same cutter
# serves export_cluster_review.py (reason in crops_missing.csv; delete that csv to retry after a
# store repair) and corner_gallery.py (snapshot.json crops_not_cut, report.md). Crops cut before
# the check are kept as they are: to re-check them, delete the crops dir.
```

## Mapillary rig tilt study

```bash
# MAPILLARY RIG TILT (issue #42) -- the STUDY behind the production wiring. OpenSfM's
# `computed_rotation` sits in every Mapillary record's source_metadata; the decomposition
# (convention locked four ways) now lives in geo.py (geo.opensfm_pose /
# mapillary_pitch_roll) and the road grade in fuse_sites.sequence_grades, and this script
# imports both, so what it measures is what production does. Full write-up + the wiring's
# precondition in docs/mapillary-tilt-study.md. No network, no GPU; stdlib on top of
# geo.py/fuse_sites.py/eval_sites.py except `rectify`/`examples` (numpy, Pillow, SciPy) and
# `figures` (matplotlib).
# Eleven subcommands. All but `pose` take a city list (default: all five Mapillary runs)
# and --out; `pose` takes pano ids and --run. --out redirects the CSVs only: `figures`
# and `examples` always write into docs/figures/mapillary-tilt/.
python scripts/mapillary_tilt.py stats                 # tilt distributions + compass identity
python scripts/mapillary_tilt.py displacement          # flat vs tilt-corrected ground point
python scripts/mapillary_tilt.py grade                 # is the tilt the rig's or the road's?
python scripts/mapillary_tilt.py horizon               # GT marks raycast above the horizon
python scripts/mapillary_tilt.py ablation              # multi-view sign lock, by tilt/grade bucket
python scripts/mapillary_tilt.py eval                  # world P/R vs RampNet GT per convention
python scripts/mapillary_tilt.py precondition          # #42 gate: p90/median GT-to-site per
#   arm (off/gravity/road + road-shuffled-within/-across grade controls), one site set + one GT
#   set, 25 m cap, through PRODUCTION's loader, plus off-pool recall and unplaceable-mark counts
#   (survivorship); applies BOTH pre-registered rules and prints the verdict that sets `auto`
python scripts/mapillary_tilt.py rectify               # pixel-level sign lock (vertical edges)
python scripts/mapillary_tilt.py examples              # the annotated before/after strips
python scripts/mapillary_tilt.py figures               # redraw docs/figures/mapillary-tilt/
python scripts/mapillary_tilt.py pose <mapillary_id> --run richmond
# Two traps the study had to design around, both worth knowing before reusing the numbers:
# every convention must be scored on the SAME sites (an unplaceable member silently drops a
# whole site, so the rows are otherwise different subsets), and the GT recall DENOMINATOR
# moves with the convention (GT marks are raycast under the pose being tested) -- hence
# `recall_vs_off_pool_*` in gt_eval.csv. The ablation runs uncapped, so its raw mean/p90 are
# pessimistic about any correction that lengthens rays; median and mean/range are the
# centre. See sections 4.4/4.5/6 of the study. `ablation` and `eval` pin apply_pose=off and
# BENCHMARK_CONFIDENCE and reproduce PR #50's committed CSVs cell for cell (re-checked after
# the #42 roll-sign flip); the per-pano ROLL columns of `stats`/`rectify` now have PS's sign,
# the opposite of the committed tilt_summary/tilt_by_rig/tilt_by_sequence/verticality CSVs.
```

## Pose backfill

```bash
# POSE BACKFILL (issue #42). Offline, no token: fill camera_pitch/camera_roll from each
# line's own source_metadata (PS's /backupImage gate 404s on a null camera_pitch). It
# REFUSES to write over a file with a .submission.json or any .submitted* / .band-*.submitted
# sidecar beside it, in place OR as the --out target (that breaks send_to_ps.py's sha256
# guard for the live campaign and stales its position check) -- write a new file and push
# it pano-only instead; --min-confidence 2.0 submits zero labels. A pano-only push still
# UPSERTS each pano row's lat/lng, so every pano must be pushed from the file whose
# positions are live for it: Richmond's 72 posfix3seq panos are live at raw GPS, so they go
# out from results.posfix3seq.raw.pose.jsonl and are EXCLUDED from results.pose.jsonl's
# push (exact steps in PR #74's body).
python scripts/backfill_metadata.py runs/richmond/results.jsonl --pose --dry-run
python scripts/backfill_metadata.py runs/richmond/results.jsonl --pose --out runs/richmond/results.pose.jsonl
```

## DEM road grade

```bash
# DEM ROAD GRADE (issue #51) -- the independent arm of the #42 shuffled-grade control. USGS 3DEP
# float32 GeoTIFF tiles (network: elevation.nationalmap.gov only; tiles cached under
# runs/<city>/dem/tiles/, hashed in the tracked tiles.json) -> runs/<city>/dem/grades.csv (SfM,
# SfM-fitted, DEM 2-point, DEM-fitted grade per pano; untracked, sha256 in the tracked report.md).
# `fuse_sites.py --grade-source {sfm,sfm-smoothed,dem}` (default sfm; only matters under
# --apply-pose road) reads it. VERDICT: NEGATIVE -- the pre-registered rule (eval_sites.dem_verdict)
# fails (i)+(ii), so AUTO_ROAD_SOURCES stays (); DEM and SfM grades agree (r 0.80-0.83 in hilly
# cities) and land within 0.23 m in fusion. grades.csv is BOUND to its results file by grades.json
# (sha256): fusing another file (e.g. laurens results.raw.jsonl) or a stale/truncated CSV refuses. The service returns SQUARE degree-pixels whatever size
# is asked, so the grid is square in degrees and every tile's georeference is checked.
python scripts/dem_grade.py richmond clovis morgantown annapolis laurens   # --verify re-hashes
python scripts/mapillary_tilt.py precondition --grade-source dem           # eight arms + verdict
```

## GSV ground plane study

```bash
# GSV GROUND PLANE (issue #52) -- a STUDY, not production: the depth payload's dominant ground
# plane NORMAL per pano, decomposed into along-travel grade + cross-slope, and the direct test of
# #50's road-relative raycast claim (off / ground-normal / shuffled-normal, same site set, plus an
# exploratory rig-attitude arm and, on review, travel-only / magnitude-matched shuffles / cross-sign
# arms on their own `*_review` site set). Verdict UNDERCUT by the pre-registered rule (verdict() in the
# script, committed before the run) -- meaning the GSV estimates cannot improve the flat raycast, NOT
# that #50's mechanism is refuted (it is untested); write-up in docs/gsv-ground-plane-study.md. No network, no
# GPU. Inputs are read in place via --run-root (runs/<city>/{results.jsonl,depth/}); outputs go
# to runs/<city>/ground_plane/ + runs/_summary/ground_plane/, committed copies under
# docs/figures/gsv-ground-plane/data/. `planes` must run first (~10 min, multiprocess).
python scripts/gsv_ground_plane.py planes --run-root runs    # step 1 (+ frame checks)
python scripts/gsv_ground_plane.py chain --run-root runs     # grade persistence along links
python scripts/gsv_ground_plane.py ablation --run-root runs  # frozen-association spread
python scripts/gsv_ground_plane.py eval --run-root runs      # world P/R vs RampNet GT, 25 m cap
python scripts/gsv_ground_plane.py crossslope --run-root runs  # slope at ramp bearings (step 4)
python scripts/gsv_ground_plane.py verdict                   # the pre-registered reading
python scripts/gsv_ground_plane.py figures
```

## Depth at the detection study

```bash
# DEPTH AT THE DETECTION (issue #47 step 1) -- a STUDY, not production: what GSV's depth model puts
# under every stored detection's pixel (ground / another floor plane / horizontal non-floor / wall /
# no plane), the height of a secondary floor plane above the LOCAL road (the first different floor
# plane down the same payload column; the dominant-plane offset is extrapolation, never a height),
# and the plane's range against the flat raycast (a third range instrument, #40/#101). IMAGE frame:
# the lookup is depth._plane_at + the exact ray (depth._direction_continuous) -- NEVER depth.depth_at
# (raster frame, snapped ray). Only `measured` payloads enter the headline; anything joined to GT is
# tier 0.55 through eval_sites.judged_gt_panos. Pre-registered verdict() (rules (i) surface on True
# detections, (ii) free FP signal, flagged underpowered) -- docs/depth-at-detection-study.md.
# Measured 2026-09-26: "no plane" under a detection NEVER happens (0 of 114,932); (i) SUPPORTED
# (0.919 of True on surface) but (ii) NOT SUPPORTED (False sits on surface as often; not underpowered),
# so depth is no FP filter. 10-27% of "floor" hits are an EXACTLY level 2.5 m secondary plane --
# Google's stand-in again, now as a secondary plane. Set aside the way the registration sets stand-ins
# aside (out of the denominator) True surface is 0.930, still SUPPORTED; counted as failures, 0.782 --
# quote (i) with that qualifier. The stand-ins read ~0.13-0.15 m above the local road, but that is the
# road's TILT carried out to the hit (were the road level, the stand-in would sit ~0.14 m BELOW it), so
# no ramp plane measured here sits ~0.15 m up (real planes: ~0.03 m). offset_local always includes the
# reference's tilt extrapolated over the distance from where the column walk met it to the hit;
# level_floor.csv splits it. Follow-up (shipped): height_spread_m (#44's per-pano sigma) now leaves
# those secondary stand-ins out (depth.is_standin) -- see the stand-in command block above.
python scripts/depth_at_detection.py measure       # ~53k panos, multiprocess; --limit N smoke-tests
#   (to detections.limit.csv, never over the full file); --summaries-only refuses a row-count mismatch
python scripts/depth_at_detection.py gt            # reads ../RampNet/benchmark
python scripts/depth_at_detection.py verdict
python scripts/depth_at_detection.py figures       # also copies aggregates to docs/figures/depth-at-detection/data/
```

## Aerial sidewalks (Tile2Net) study

```bash
# AERIAL SIDEWALKS (issue #104) -- a STUDY, not production: Tile2Net (VIDA-NYU/tile2net, BSD-3;
# Hosseini et al., CEUS 2023) sidewalk/crosswalk/road/footpath polygons from aerial tiles, scored
# against the run under rules pre-registered on #104 (q1/q3/q4_verdict in the script); write-up
# in docs/aerial-sidewalk-study.md. Tile2Net runs in its OWN venv on makelab2 (never a pipeline
# dependency) with `--deterministic` -- without it cudnn benchmark probing peaks at ~34 GB VRAM on
# the shared A40 (1.4 GB with it). Paterson uses Tile2Net's `nj` source (2020 orthos); Oregon is
# NOT supported upstream (and OSIP's cert expired 2026-09-26), so Bend's tiles are the City of
# Bend 2019 orthos fetched by scripts/aerial_fetch_tiles.py (stdlib, TLS verified) and fed through
# `tile2net generate --input <dir>/z/x/y.png`. Outputs archived on makelab2 under
# /projects/makeabilitylab/sidewalk-auto-labeler/runs/<city>/aerial/; the GeoJSON exports
# (polygons.geojson, network.geojson) are copied untracked into runs/<city>/aerial/, bound by
# sha256 in the tracked tile2net.json (source, date, URL, terms, zoom, commit, checkpoint sha256s,
# Tile2Net's tile grid, runtime, tile count). load_aerial REFUSES a recorded network.geojson that is
# missing or altered (without it Paterson's Q3 anchors silently drop 5,815 -> 3,853).
# scripts/t2n_convert.py is the GeoParquet -> GeoJSON converter (runs in the tile2net venv; its
# 7-decimal rounding is what polygons_geojson_sha256 binds).
# --run-root reads results.jsonl / depth index / inventory_oracle / ps_streets.geojson from another
# checkout as data; outputs always go to THIS checkout's runs/<city>/aerial/ + runs/_summary/aerial/.
# Needs numpy + shapely (+ pandas/scipy/haversine for `anchors`, Pillow for --gallery, matplotlib
# for `figures`). Bend is a RampNet TRAINING city: every Bend GT/detection number says so.
python scripts/aerial_sidewalks.py tiles bend --tiles-csv <copy of archive tiles.csv>  # tile audit
python scripts/aerial_sidewalks.py gt bend paterson --run-root <runs>        # Q1 mask vs GT + Bend inventory
python scripts/aerial_sidewalks.py project bend paterson --run-root <runs> --gallery   # Q2 (+ untracked gallery)
python scripts/aerial_sidewalks.py anchors bend paterson --run-root <runs>   # Q3 corner anchors vs frag
python scripts/aerial_sidewalks.py precision bend paterson --run-root <runs> # Q4 off-surface by verdict
python scripts/aerial_sidewalks.py verdict && python scripts/aerial_sidewalks.py figures
# VERDICT (2026-09-28): Q1 NOT USABLE (Bend inventory 0.703 within 2 m vs the 0.90 bar -- polygons
# are MISSING, not misplaced; Paterson GT 0.913); Q2 median 3.4 px (Paterson, auto) against a 5.2 px
# displaced-mark chance floor; Q3 NO (snapping merges nothing, merging at crosswalk anchors fuses
# dual ramps); Q4 NOT ESTABLISHED (17 False pooled < 30; Bend's mask misses 30% of true ramps).
# Bend's network step crashed (centerline TooFewRidgesError) after writing polygons.
# REVIEW FIXES (PR #109): Q2's nearest-edge metric favours LOWER heights for any point (denser
# edges), so `auto` beating 2.6 m is mostly that: of Paterson's 1.17 px lead only 0.34 px survives
# the displaced-mark chance row, and none at the box centres. It is NOT evidence for #79's heights;
# compare heights on `p50_minus_displaced` in q2.csv. Q1's missing Bend polygons are mostly NEWER
# than the 2019 flight: 55% of ramps > 2 m away were installed 2020+ (inventory InstallDate), the
# 25 Tile2Net inputs with no polygon at all hold 278 ramps (274 installed after 2019), and none of
# the 1,565 blank tiles (tile_audit.json) is under a ramp. Pre-2019 ramps still read 0.859 < 0.90.
```

## Footway: segmenter vs depth study

```bash
# FOOTWAY: SEGMENTER vs DEPTH (issue #47 step 2) -- a STUDY, not production; docs/footway-depth-study.md.
# 416 judged GSV benchmark panos with a `measured` payload; Mask2Former Swin-L Mapillary Vistas (pinned
# revision; processor resize OFF; torch + transformers deliberately NOT in requirements.txt, only `segment`
# needs them) on 16 PERSPECTIVE TILES per pano (90 deg, 1024 px, 8 headings x pitch 0/-35), voted back onto
# a 1024x512 image-frame grid. Depth classes, the plane lookup and offset_local are IMPORTED from
# depth_at_detection.py. Tiles + label maps stay in the untracked runs/_pooled/footway/work/ (sha256 in
# masks_manifest.json). Measured 2026-09-30, corrected on review of #124 the same day: below the horizon
# depth puts a floor almost EVERYWHERE (98% within 25 m), so P(WALK|ROAD | depth surface) 0.90 is a BASE
# RATE (marginal 0.88; a 180-deg-rotated / mirrored depth null gives 0.89) -- always quote (A) beside its
# null. Signal lives in the walls: P(STRUCTURE | depth wall) 0.66 vs 0.42/0.47 null; kappa 0.25 vs 0.17/0.19.
# "Depth draws the ground through objects" holds against the scrambled-geometry NULL (95% of OBJECT pixels
# on a floor vs 94% null: no object-shaped holes; do not argue it from a lift over the nadir-heavy marginal).
# The segmenter class at the peak pixel is NO FP filter (False 2/42 vs True 43/770). GSV depth shows no
# ~0.15 m curb step, at most a few cm (0.022 m above the LOCAL reference plane; 0.042 m road-referenced,
# exploratory). Trap: the 2048 px direct arm's Curb Cut loss was RESOLUTION; at 4096 px the direct equirect
# keeps Curb Cut but labels the nadir FILL under the car SKY -- a city/rig-dependent failure (-80..-70 deg:
# Bend 0.000, Paterson 0.110, Sao Paulo 0.097, Gainesville 0.247). Tile (or full-res + mask the nadir).
# Inputs not in git (benchmark JPEGs, depth payloads, results.jsonl) live in the makelab2 run archive;
# sample.csv / inputs.json hold their sha256. `check-numbers` re-reads every quoted number (exit 1 on drift).
python scripts/footway_segmentation.py sample --run-root <runs> --benchmark-root ../RampNet/benchmark
python scripts/footway_segmentation.py tiles --benchmark-root ../RampNet/benchmark --workers 8
python scripts/footway_segmentation.py tiles --benchmark-root ../RampNet/benchmark --direct-width 4096
python scripts/footway_segmentation.py segment --in runs/_pooled/footway/work/tiles     --out runs/_pooled/footway/work/tile_labels --fp16 --batch-size 2          # GPU; ~19 min on a 3070
python scripts/footway_segmentation.py segment --in runs/_pooled/footway/work/direct     --out runs/_pooled/footway/work/direct_labels --target 1024x512 --fp16 --batch-size 1
python scripts/footway_segmentation.py segment --in runs/_pooled/footway/work/direct4096     --out runs/_pooled/footway/work/direct4096_labels --target 1024x512 --fp16 --batch-size 1   # 5.7 GiB
python scripts/footway_segmentation.py stitch  --run-root <runs> --benchmark-root ../RampNet/benchmark
python scripts/footway_segmentation.py compare --run-root <runs> --benchmark-root ../RampNet/benchmark
python scripts/footway_segmentation.py examples --run-root <runs> --benchmark-root ../RampNet/benchmark  # example panels
python scripts/footway_segmentation.py check-numbers   # every quoted number vs its committed file; exit 1 on drift
python scripts/footway_segmentation.py figures   # COMMITTED files only: byte-reproducible figures + data/numbers.csv
#   (every quoted number re-read from its committed file and checked) -- no GPU, network or work/ needed
```

## NoSidewalk zero-shot study (Seattle vs SDOT)

```bash
# NOSIDEWALK ZERO-SHOT -- a pre-registered STUDY, not production; docs/overnight/nosidewalk_zeroshot.md.
# Per block face (seattle:<edge>:<side>): two lateral views per mid-block GSV pano, Mask2Former-Vistas (the
# footway_segmentation.py `segment` recipe, unchanged), walkway share of a 3-15 m ground band, q75 over
# pano-sides, one threshold fitted on dev. Ground truth = SDOT via the #5222 face table (Planning
# reference/sidewalk-presence-sdot-study/results/sp_face.csv.gz). Verdict CONTINUE (2026-11-27). Small
# outputs are committed in docs/overnight/data/nosidewalk_zeroshot/; views and label maps are not (their
# sha256 are in input_manifest.json.gz). gsv-views and segment ran on klone (nosidewalk_zeroshot_klone.sh).
# ANY change to nosidewalk_zeroshot.py must re-run `score` on a copy of the committed data dir and diff
# metrics.json, face_scores.csv and gallery.csv against the committed ones: cmd_score's wiring (which key
# tau is fitted on, which CI decides "beats the prior") has no unit test, and CI cannot run `score` (it
# needs sp_face.csv.gz from the Planning repo). Byte-identical outputs, or the change is a result change.
python scripts/nosidewalk_zeroshot.py sample --sp-face sp_face.csv.gz --streets streets.geojson
python scripts/nosidewalk_zeroshot.py gsv-views --work $WORK          # klone CPU job; streetlevel
python scripts/nosidewalk_zeroshot.py mly-views --work $WORK          # needs MAPILLARY_ACCESS_TOKEN
python scripts/footway_segmentation.py segment --in $WORK/views --out $WORK/labels --fp16 --batch-size 4   # GPU
python scripts/nosidewalk_zeroshot.py bands --work $WORK
python scripts/nosidewalk_zeroshot.py osm-tags                         # optional; Overpass drifts
python scripts/nosidewalk_zeroshot.py score --sp-face sp_face.csv.gz  # COMMITTED files only; byte-reproducible
python scripts/nosidewalk_zeroshot.py figures   # COMMITTED files only: docs/figures/nosidewalk-zeroshot/
```

## NoSidewalk on Laurens (expert labels, Mapillary + GSV)

```bash
# NOSIDEWALK LAURENS (#208) -- a pre-registered STUDY, not production; docs/nosidewalk-laurens.md.
# #201's arm, UNCHANGED and pinned (score refuses if nosidewalk_zeroshot.py's LF sha256 or the Seattle taus
# change), scored on Laurens, IA against expert NoSidewalk labels on expert-complete streets. Every id is
# laurens:<edge>:<side>. Small outputs are committed in docs/data/nosidewalk_laurens/; views and label maps
# stay on klone (sha256 in input_manifest.json.gz). The snapshot pull is one read-only DB call on makelab1
# (the SQL is in snapshot_<date>/snapshot.json) plus the public rawLabels CSV and streets GeoJSON.
python scripts/nosidewalk_laurens.py snapshot --pull-dir $PULL --cutoff 2026-12-09T04:20:00Z   # no network
python scripts/nosidewalk_laurens.py faces --mly-run-dir runs/laurens            # truth, tiers, split
python scripts/nosidewalk_laurens.py panos --mly-run-dir runs/laurens --gsv-run-dir runs/laurens_gsv
sbatch --export=ALL,W=$W,STEP=gsv scripts/nosidewalk_laurens_klone.sh           # klone: views by pano id
sbatch --export=ALL,W=$W,STEP=mly,ENV_FILE=$ENV scripts/nosidewalk_laurens_klone.sh   # needs the token
sbatch --export=ALL,W=$W,STEP=segment --gpus=1 --mem=64G scripts/nosidewalk_zeroshot_klone.sh  # #201's, as is
python scripts/nosidewalk_laurens.py score      # COMMITTED files only; first-snapshot study streets
# confirmation: snapshot, faces and panos of a later pull each take their own --out (+ --snapshot)
python scripts/nosidewalk_laurens.py score --confirm <later faces dir>   # ONCE, frozen taus (see the doc)
python scripts/nosidewalk_laurens.py figures    # COMMITTED files only: docs/figures/nosidewalk-laurens/
```

## Sideless NoSidewalk labels on Laurens (hand sides)

```bash
# SIDELESS NOSIDEWALK (follow-up to #208/#209) -- a STUDY; docs/nosidewalk-laurens-sides.md.
# PS stores no street_side within 1 m of the centerline (SidewalkWebpage#2886). Jon hand-sided the 159 expert
# NoSidewalk labels in that band; score compares the heading rule with them and re-reads #209 with them
# (truth_hand, a named post-hoc sensitivity: #209's primary is unchanged). The page is NOT blind to the rule:
# its side marks encode the heading rule's answer (score: rule.page_marks, 159/159), so 155/159 agreement is
# not an independent accuracy. The blind re-rate (page --blind 40, seed 20261209) is: 36/38 (2 can't tell),
# in side_metrics.json rule.blind; score reads side_verdicts_blind.json when it is present. A second look at the
# 2 blind disagreements (page --second-look, compass + PS link, NOT blind) sided with the rule on both; it is
# reported apart (rule.blind.second_look), never folded into 36/38.
python scripts/nosidewalk_sides.py prepare                 # reads #209's committed snapshot; byte-identical
python3 scripts/nosidewalk_sides.py crops --jobs docs/data/nosidewalk_laurens/sides/crop_jobs.csv --out <dir>/img
                                                           # on recycle: crops from the PS pano store;
                                                           # a file that is not the whole panorama (#238)
                                                           # gets no crop and is counted; an earlier run's
                                                           # crop of it is renamed *.refused.jpg (then
                                                           # .refused-2.jpg, ...). These are
                                                           # Mapillary panos: the damage in #238 is Street
                                                           # View's, so a "refused" count above 0 means
                                                           # something new; look at the files first. This
                                                           # city's store files were not checked. Another
                                                           # city's were (2026-12-24): 1,467 of 1,467 have
                                                           # the recorded size, as do 843 of 843 native
                                                           # Mapillary downloads in the benchmark bundles
python scripts/nosidewalk_sides.py page --out <dir>        # local review page (needs network: Leaflet, Esri tiles);
                                                           # --recheck <ids>: same page, those ids only, not blind
python scripts/nosidewalk_sides.py page --out <dir> --blind 40   # side_blind.html: seeded 40, no marks/ray/ticks/PS link
python scripts/nosidewalk_sides.py page --out <dir> --second-look 3242,964   # side_adjudicate.html
python scripts/nosidewalk_sides.py score                   # COMMITTED files only; byte-identical
python scripts/nosidewalk_sides.py figures --img <dir>/img # docs/figures/nosidewalk-laurens-sides/misses.jpg
```

## NoSidewalk teacher labels (#220 Phase 1)

```bash
# NS TEACHER (#220 Phase 1) -- Sonnet 5.5 teacher labels for NoSidewalk option B, and the Columbus
# re-frame fix; docs/ns-teacher-220.md. A data-generation STEP, not production: Claude is a teacher,
# never part of the shipped pipeline. Spends real API money: `batch` reads ANTHROPIC_API_KEY_CLAUDE20
# inside the process only and stops a chunk when measured spend (the ledger's `batch` rows) + the
# in-flight estimate + the chunk would pass min(--max-usd, HARD_CAP_USD). The split is per street,
# f(sha256(salt:city:street_edge_id)), pre-registered; never change it after views are sent.
# Private data (pano ids, views, answers) stays under NS_TEACHER_WORK (default runs/_teacher,
# gitignored); the repo gets code, the rule, the batch-level ledger and aggregates.
python scripts/ns_teacher.py fetch-panos                       # each city's /adminapi/panos (public)
python scripts/ns_teacher.py plan --store-list <file> --target 40000 --oversample 1.2   # no request; views_spec + jobs
nice -n 10 python3 scripts/ns_teacher_render.py --jobs jobs.csv --out /scratch/jonf/ns_teacher/<run> \
    --store-root <PS pano store> --workers 16   # on recycle; a 13312 x 6656 file is PADDED into
                                                # 16384 x 8192 (top-left), views > 25% black skipped
python scripts/ns_teacher.py register --run main --render-log <render_log.csv>
python scripts/ns_teacher.py batch --run main --order-seed 20261214 --limit 500 --no-wait      # the pilot
python scripts/ns_teacher.py collect --run main [--wait]
python scripts/ns_teacher.py export --run main                 # answers.csv
# Unanswered requests (errored, expired, no result line) are listed per batch (`not_succeeded`) and
# sent again by the next `batch`, at most MAX_ATTEMPTS = 3 times per view (then `given_up` in
# batches.json); views in an uncollected batch are never sent twice. `export` appends derived columns
# and leaves every existing one unchanged: pano_multi_split, drop_one_pano_one_split (the bake-off's
# rule 3 on the sent views, as registered), bench_pano (bench street OR a pano of a human-truth
# sample) and drop_one_pano_one_split_pool (rule 3 evaluated on the rendered pool). Which rule-3
# column the bake-off uses is its decision D19 (docs/nosidewalk-phase1-bakeoff.md).
python scripts/ns_teacher.py fix-plan                          # Part 1: PR 231's mis-framed Columbus views;
python scripts/ns_teacher.py fix-score                         # then render/register/batch --run fix
python scripts/ns_teacher.py summary
```

## NoSidewalk along the street on Laurens (stretches, low-tail face statistics)

```bash
# NOSIDEWALK PROFILE (#212) -- a pre-registered STUDY, not production; docs/nosidewalk-profile.md.
# Reuses nosidewalk_laurens.py (#208) and #201's pinned arm unchanged. A stretch is one observed view
# (pano x side) at its station; truth comes from expert label feet (rule table in the doc). Ids are
# laurens:<view_id> / laurens:<label_id>. Everything runs locally from committed files, no network.
python scripts/nosidewalk_profile.py stretches   # truth + geometry only -> docs/data/nosidewalk_profile/
python scripts/nosidewalk_profile.py dev         # DEV ONLY (Laurens dev streets, Seattle dev split):
                                                 #   dev.json + prereg.json (sha256 of every input + script)
python scripts/nosidewalk_profile.py figures     # committed files only -> docs/figures/nosidewalk-profile/
                                                 #   (code in nosidewalk_profile_figures.py, NOT hash-pinned)
python scripts/nosidewalk_profile.py dev --amend "<reason>"   # required whenever the re-stamp CHANGES
                                                 #   prereg.json; appended, dated, to its amendments
python scripts/nosidewalk_profile.py baseline    # 1.5's q75 baselines from #208's PUBLISHED test-split face
                                                 #   scores (no band) -> baseline_208.json
# STAGE 2 ONLY, after Jon's decision A. Refuses without --read-test, without a matching prereg.json,
# if the script / prereg.json / stretches.csv are modified, untracked, git-ignored (so not from runs/) or
# differ from HEAD's blob,
# and on a second read. The read stamps the git HEAD:
python scripts/nosidewalk_profile.py score --read-test face   # the registered face-level test
python scripts/nosidewalk_profile.py score --read-test all    # + stretch level (T1, underpowered)
# Confirmation set, ONCE: a later snapshot's faces.csv (nosidewalk_laurens.py faces --out <dir>), then its
# stretches; <dir>'s faces.csv and stretches.csv must be committed, and their hashes go into the read:
python scripts/nosidewalk_profile.py stretches --snapshot <later snapshot dir> --faces <dir>/faces.csv --out <dir>
python scripts/nosidewalk_profile.py score --read-test face --confirm <dir>
```

## Position check and reposition

```bash
# POSITION CHECK (SidewalkWebpage#5361) — a STANDARD part of the pipeline, not a step to
# remember: main.py runs it at the end of every run (--no-position-check skips it, e.g. no
# internet egress) and send_to_ps.py REFUSES a Mapillary file whose position_check.json is
# missing, stale (results_sha256 mismatch, or written under another verdict `rule`) or
# flagged (--ignore-position-check overrides). The manual commands below are for re-checks
# and for confirming a reposition output. Scores every pano's position against OSM street
# centerlines (one cached Overpass query, no GPU, no imagery, no second source needed).
# Mapillary serves two positions per image and the run submits one of them
# (--mapillary-position, default sfm = computed_geometry, a whole-run per-city choice — there
# is deliberately no per-sequence `auto`); SfM sequences can sit 8-10 m off the street as a
# block, and every label inherits its pano's error 1:1. The metric FLOORS near 1.75 m (the
# Laurens GSV control), so it gates only GROSS drift (issue #62): exit 1 = some sequence's
# submitted field sits > 5 m from the street (median unsigned cross-track, or most of it
# beyond 30 m of any street) AND the other field is closer PANO BY PANO on the same street by
# > 2 m (the paired metric) without being > 1.5x as scattered (IQR). Fields differing by
# <= 2 m are reported `undecidable` and never gate. The submitted field is judged per sequence
# from the coordinates, so a mixed (repositioned) file is checked correctly. Writes
# position_check.json + (--report) a self-contained position_report.html, both git-tracked
# beside manifest.json. A partial Overpass answer (HTTP 200 + `remark`) is refused and never
# cached.
# It also REPORTS each Mapillary contributor's GPS timing (`gps_timing`, gps_lag.py; needs numpy): does
# the raw fix trail or lead the images along the street? Prints a pooled
# verdict, what share of the panos was read sequence by sequence, and the sequences that disagree.
# It gates nothing and changes no exit status: docs/position-timing.md.
python scripts/position_check.py runs/laurens --report
python scripts/position_check.py runs/laurens --report --labels <ps_v3_rawLabels.geojson> \
    --reference runs/laurens_gsv     # optional: the server's own placements; a second run over
                                     # the same area as an independent layer (Laurens only)
# ...then fix a flagged run WITHOUT re-detecting: rewrite the flagged sequences' pano lat/lng
# from the recommended field into a new file (new hash -> fresh submission campaign). An
# output that would put any pano elsewhere than its live position (newest campaign wins, per
# pano, over every .submission.json in the dir) is REFUSED, and so is sending it: PS places a
# label once, at insert, so resending moved panos DUPLICATES their live labels unless those
# are soft-deleted first — a whole-city decision, overridden only with --reposition-live-city.
python scripts/reposition.py runs/laurens/results.jsonl --from-check
python scripts/reposition.py runs/laurens/results.jsonl --field raw   # whole file, one field
# ...and confirm the output IN PLACE — never swap it into results.jsonl (main.py's field
# binding cannot see inside the file, so a resume would append the manifest's field to a
# mixed file). Outputs land beside it as results.check.position_check.json / _report.html.
python scripts/position_check.py runs/laurens --results runs/laurens/results.check.jsonl
```

## Post-submission coverage check

```bash
# POST-SUBMISSION COVERAGE CHECK (issue #46). Read-only (GET only): does every pano we sent
# labels to have its backup image on the server? The EXPECTED set comes from the submission
# records + sidecars (position_check.campaigns_for, each campaign replayed through
# transform_record at the range it sent and its recorded rig mask), never from results.jsonl
# alone, and every record in the run dir is unioned (Richmond = three files, 4,613 panos).
# The range a BASE entry sent is not its recorded min_confidence once it has bands: when a
# band completes, send_to_ps.write_submission_record moves the base min_confidence DOWN to
# the band's floor and adds the band's labels to the base labels_submitted, so the base is
# replayed from the highest band ceiling (a partial band has moved nothing: the recorded
# value stands). Anyone changing write_submission_record must keep that rule in step. Every
# replay is checked against its record (band = its replay; base = its replay + its complete
# bands) and a mismatch is exit 2. Backup state is `has_backup` from /labels/all joined to
# rawLabels on label_id; `false` means UNCONFIRMED (NULL reads as false), never absent.
# /backupImage/<id>/metadata also 404s when the pano row has a null camera_pitch, so its
# probe (sequential, spaced, no redirects, JSON 200 required, 429 honoured, --max-confirm) is
# decisive only for pose-pushed panos: 404 + pitch = missing, 404 + null pitch = unconfirmed.
# No live AI label left = `retired` (never a gap) only when the pano row has `has_labels`;
# otherwise `never_landed`, which is exit 2, as are unjoinable AI labels and expected panos
# with no pano row. Exit 0 clean, 1 missing (or unconfirmed with --strict) and nothing else,
# 2 undetermined (incl. usage errors and crashes; a run that stops before classifying still
# rewrites report.md as exit 2). --archive <index.csv|dir> lists the archived fallback files
# (fallback.csv); placing them is out of scope (SW#4865). Pulls are FRESH every run (a re-run
# after the scraper's night must not read yesterday's flags), staged so a failed GET leaves
# the old set whole, and cached in runs/<city>/coverage/ (untracked); --reuse-pulls re-reads
# them for an offline re-render, refusing an edited file or a set fetched > 10 min apart.
# report.md + CSVs tracked.
python scripts/coverage_check.py runs/richmond/results.jsonl --server https://sidewalk-richmond.cs.washington.edu
python scripts/coverage_check.py runs/laurens/results.raw.jsonl --server https://sidewalk-laurens.cs.washington.edu
```

## Review order (validator ranking of live AI labels)

```bash
# REVIEW ORDER (#168 item 5). An ORDERING of the AI labels live on one server for human review,
# most-likely-wrong first, from sidewalk-validator-ai's scores. Never a filter: nothing is
# withheld, deleted or sent, and no submission record is written. Offline (no server call).
# Input: ONE validator-ai run of analysis/ai_labels_eval.py made with `select --all-ai`, then
# `crops`, then `score` (labels.csv, selection.json, manifest.csv, predictions.csv,
# predictions_provenance.json). Refused (exit 2) unless selection.json says all_ai, labels.csv
# hashes to labels_csv_sha256, manifest.csv hashes to the provenance's manifest_sha256,
# predictions.csv has the provenance's n rows, every prediction's label_uid is in the manifest
# and labels.csv with the same pano_id, label_uid is unique and = city:label_id, pixels are
# integral and an input rank_score is finite. The pull's server must be the --endpoint host
# (test and prod share every pixel key): read from the run's rawlabels/cities.json (fetch_all's
# listing) when present, else --ranker-server; both given must agree. --city (validator id,
# e.g. richmond-va) when labels.csv has several cities; author != ai rows are dropped.
# UNIT = the server label, per endpoint, over every campaign of every run dir given (siblings
# such as runs/juneau + runs/juneau_expansion share an endpoint): one row per AI labels.csv row
# whose (label type, pano_id, pano_x, pano_y) some campaign shipped (coverage_check.
# replay_campaigns: bases, bands, per-type campaigns, partial sidecars; checked against the
# records' label counts and each file's sha256). `campaigns` = every campaign that shipped the
# key; `campaign` (and `confidence`) = the one that CREATED the label: the earliest whose
# last_submission_utc is not before the label's time_created (2 min clock slack). Not "newest":
# a band send moves the base entry's timestamp and a derived record copies an older campaign,
# so newest gave Richmond's whole 0.55 core to results.band.jsonl. Order: rank_score descending
# (the input's column if present, else validator-ai's log(p_incorrect) - log(p_correct),
# clipped to [1e-45, 1]), then unscored labels (crop_failed / not_cropped / not_scored) by
# detector confidence ascending. Shipped keys with no server row -> not_on_server.csv
# (soft-deleted, overwritten, sent after the pull); ranker rows that join nothing ->
# unmatched.csv; keys of a type the ranker does not cover (Crosswalk today) are counted, not
# listed. Warnings: < 90% of shipped keys on the server, < 90% of rows with a prediction, rows
# created after every campaign that shipped them, a campaign sent after `select` ran
# (selected_on is not the pull time; the pull is no later). Zero rows, a record problem or a
# changed file = exit 2, nothing written. Outputs in runs/<name>/review_order/<endpoint host>/
# (':' -> '_'): review_list.csv, not_on_server.csv, unmatched.csv (local) + summary.json,
# report.md (tracked). --check compares the records, the results files and the list's hash with
# summary.json: fresh (0) or stale (1); an absent list is said, not stale. RE-RUN after every
# campaign and after any overwrite run (label ids change, SidewalkWebpage#5707; --check cannot
# see an overwrite). Richmond plumbing check, synthetic scores (2026-11-16): 12,962 of 12,962
# shipped keys joined the 2026-09-26 rawLabels pull; by time_created 9,436 rows are
# results.jsonl's, 3,383 the band's, 143 results.posfix3seq.raw.jsonl's.
python scripts/review_order.py runs/richmond \
    --endpoint https://sidewalk-richmond.cs.washington.edu/ai/submitLabelsOnPano \
    --ranker-run /path/to/validator-run --city richmond-va   # + --ranker-server <host> without rawlabels/cities.json
python scripts/review_order.py runs/richmond \
    --endpoint https://sidewalk-richmond.cs.washington.edu/ai/submitLabelsOnPano --check
```

## Review sheets (shared module) and the tilt sheet

```bash
# REVIEW SHEETS (#222). scripts/review_sheet.py build_card_sheet() turns a sheet script's cards
# into one self-contained page: aria-pressed verdict buttons, a note per card, a zoom view with a
# Pannellum look-around (jsDelivr, integrity-hashed, loaded on first zoom), PS's image
# adjustments, number-key shortcuts, hide-decided passes, browser storage and Export JSON. Design:
# docs/architecture.md "Review sheets". Pages open from disk; imagery and built pages are never
# committed, only the selection.
#
# Optional per sheet: reference_html (a collapsible section under the intro, open until there is
# saved work, then folded), a hint line per verdict ((value, label, hint) triples),
# verdict_aliases (old -> new values, applied whenever stored or earlier work is read; a card
# keeps verdict_was until re-rated, and the export records the map as verdict_aliases),
# level_grid (cyan verticals and a red horizon over the look-around, with a toggle; while the
# lines are on, the view's pitch is held at 0, since they are true only then) and
# card_min_px (wider card columns). None of them touches the item list or the storage key.
#
# SCOPE (#242): the module is for card-based GT pages, one verdict per card (crosswalks, curb ramps,
# NoSidewalk). Per card, optional: caption (under a single image, aria-describedby, also in the zoom
# view), zoom_img (sharper zoom image), zoom_img_clean (the same without baked-in marks). A data: URI
# img is kept only in its <img>, not repeated in the config.
#
# KEYS: 1-9 rate the card you are on and move to the next undecided; 0 clears; n = Next undecided;
# Enter opens the zoom view, Esc closes it; in the zoom view a verdict click rates and moves on (a
# click that clears stays; with nothing left undecided it stays and says so), ArrowLeft/ArrowRight
# (or Previous/Next card) step the shown cards, held at the ends, except while the look-around is
# up (its arrows turn the view); m shows/hides marks (overlay marks, or the clean image); [ and ]
# step a card's photos; L loads the look-around (look_on_demand); Ctrl+Z (or Undo) undoes the
# last verdict change. Hide decided is remembered per sheet (reviewsheet-ui:<sheet>).
# LOCKOUT (input_lock_ms=, default 400, 0 = off; recorded in the page config as inputLockMs; the DC
# G2 stage-2 rule, #246): verdict clicks and keys (1-9, 0) are ignored, silently, for that long after
# each card is shown (the page moves on to it, and again once the zoom view's image has loaded), so a
# double-click or a held key cannot rate the next card too. A held key never repeats a verdict (a
# held Enter on a verdict button clicks once). A click after the lockout counts whatever the OS
# counts it as, so a slow double-click setting does not drop deliberate clicks.
# The restart on image load happens only while the zoom view is open, and not after an image error.
# A verdict counts once the lockout ends even if a slow zoom image is still loading (local pages load
# well within 400 ms). A dropped input changes nothing on screen or in the live region.
#
# EXPORT: <sheet>[__<label>]__<YYYY-MM-DD_HHMM>.json, local time (export_label=, e.g. the rater;
# the old export_name= still works, its stem becomes the label). Every card carries rated_at (time
# of its last verdict change) when it has one, and carried: true when its verdict came over
# unchanged. review_sheet.newest_export(dir, sheet, label) finds the latest file.
#
# CARRY-OVER: saved verdicts live in the browser under reviewsheet:<sheet>:<items_sha>, so a page
# rebuilt with other cards gets a new key. When that key is empty (first open of the rebuilt
# page), carry_over (default on, but only when the sheet is built with a bind=: without one a
# positional card id such as c001 would match another item) copies each of this page's cards from
# earlier versions of the same sheet saved with the same bind (bind_sha, stored on every save, with
# saved_at, which orders the earlier versions): the newer rated_at wins
# outright (a later clear beats an older verdict), then a card with a rated_at beats one without, then
# decided beats undecided; the card's note and
# the newest version's review notes come along. A note has no time of its own: between versions with
# the same verdict and rated_at, the one saved last (saved_at; any save restamps it) wins, note and all. The page starts EMPTY when: the bind differs (another rater, rubric or
# image set); the earlier saves predate #242 (no bind_sha); another browser or profile; or the key
# already holds anything. legacy_import={'key': 'cw274-rate-<label>', 'shape': 'cw274_v1'} then
# fills cards still undecided from a RampNet score_274.py crosswalk page (empty verdict -> null,
# rated_at "prefill" -> carried, the legacy undo stack is not read). Earlier keys and the legacy key
# are only read, never changed; the banner names what came. A carried verdict that is not one of
# the sheet's verdicts (a missing verdict_aliases entry) is left out, and the banner counts it; when
# nothing else came, nothing is written, so a rebuild with the alias added still carries them. The
# legacy key never fills a card an earlier version decided, cleared or had such a verdict on. If writing the carried work fails, it
# stays in the tab with the save-failed banner until a save works. Checked 2026-12-15 in
# Chrome 158 with a throwaway profile: file:// pages in different folders share one localStorage
# (location.origin is "file://"), so a new page opened from any folder can read an older page's
# saves. Jon rates in Chrome; other browsers were not checked. Carry-over runs once, at the first
# open of the rebuilt page: verdicts made on the old page after that are not picked up (the "Earlier
# work" notice only counts them). Exporting before a rebuild stays the safe habit.
#
# VENDOR into another repo (a copy, pinned by hash; no build-time self-check). INTERIM ONLY: the
# module's long-term home is sidewalk-panorama-tools (Planning#57 Q3 = a, panorama-tools#276), as
# package data; this repo's callers then import it from there and this copy goes.
python scripts/review_sheet.py vendor ../OtherRepo/tools/review_sheet
#   copies review_sheet.py, review_sheet.js, review_sheet_page.html and vendor/PanoImageAdjustments.js
#   and writes REVIEW_SHEET_VENDOR.json (source repo, HEAD commit, clean in git or not, sha256 per
#   file; vendor from a clean checkout). In the consumer repo: add `tools/review_sheet/** text eol=lf`
#   to .gitattributes (a CRLF checkout changes the hashes), and a test that re-hashes each file
#   against the manifest, so a local edit fails CI instead of drifting; re-vendor to update.
#
# ARCHIVE a finished GT effort (Jon's rule: archive what cannot be rebuilt): copy the page bundle
# (index.html, img/, pano/, the build or selection record) and Jon's exports into the archive
# folder, then write a manifest beside them:
#   cd <archive>/<effort> && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
#   sha256sum -c SHA256SUMS      # verify after the copy
#
# TILT SHEET (#223), the first sheet, a binary fallen-rig check: are Mapillary panos with a
# placeholder (level to 1e-6 deg) or over-tilt pose clearly tilted or broken in the image? Verdicts
# fine ("Looks fine"), tilted ("Clearly tilted or broken"), cant_tell; slight tilts are #225's
# (automatic estimator). At Jon's request this replaced a three-level rating (level, slight_tilt,
# strong_tilt, cant_tell); answers made under it are aliased (level and slight_tilt -> fine,
# strong_tilt -> tilted), with the same storage key. select reads the nine Mapillary runs' local
# results.jsonl (refuses if any is missing) and writes docs/data/tilt_check_223/selection.csv
# plus selection.json (seed, rule, per-run line count and sha256 of the records; a re-select
# from changed records is refused without --accept-changed-records), both committed: 30
# over_tilt (census), 50 placeholder (geo.is_placeholder_pose; 13 large sequences always + 18 of
# 99 small ones, <= 2 panos each, inclusion weight per row), 15 control (ordinary pose under 15
# deg) and 5 control_tilted (ordinary poses with a high SfM tilt, 15-40 deg: they test whether SfM
# tilt shows in the image, not a miss rate, since a high SfM tilt does not prove a tilted image).
# Neither control stratum has a known answer: score both by their recorded SfM tilt band
# (sfm_tilt_deg), not as "level expected". fetch downloads each card's whole equirect (img/,
# 1024x512), its look-around file (pano/, 2048 wide) and the reference panorama (reference/;
# laurens 605609095941616, never a card, though two cards share its sequence: flag them in the
# analysis); needs MAPILLARY_ACCESS_TOKEN (env or the checkout's
# .env, never printed).
# Only a Graph API 400/404 marks a pano unavailable (an image 404 is an expired signed URL: retry).
# A pano Mapillary no longer serves goes into unavailable.txt (committed): re-run select, which
# replaces it within its own sequence or stratum, then fetch. page refuses until every selected
# pano is fetched, then renders from the local pano files (no network) each card's image: four
# 90-degree level views (front/right/back/left, 4 x 320 px) with cyan plumb lines every 50 px and
# a red mid-height horizon (grid/), plus the reference strip: the reference panorama rolled 0, 2,
# 5, 10, 20, 45 and 90 deg, drawn the same way: up to 10 deg captioned "looks fine", from 20 deg
# "clearly tilted". The decision rule: if you have to study it, it looks fine. The zoom view has the same grid over
# the look-around. Score per run and with the weights (later, under #223): not a simple sample.
python scripts/tilt_review_sheet.py select --runs-root /path/to/main/checkout/runs
python scripts/tilt_review_sheet.py fetch
python scripts/tilt_review_sheet.py page      # -> docs/data/tilt_check_223/index.html (open in a browser)
```

## NoSidewalk stretch review sheet (#220)

```bash
# Jon's blind review of amendment B1's 98 stretches (docs/nosidewalk-side-intervals-eval.md, amendments B1
# and B3; design: docs/nosidewalk-review-sheet-design.md). One local page per rater on the review-sheet
# module, 2-5 photos per card aimed along the stretch, gates A and B drawn on the photos, a minimap. Zero
# spend, no network but Pannellum on first look-around. The bundle (runs/_review/ns_stretch_220/,
# ..._practice/ for --practice) is git-ignored; plan refuses one git would track. Only the main bundle's
# build.json and score.json are copied to docs/data/ns_stretch_220/ (no pano id, face id or group).
# First, on recycle, the size of each candidate's file in the store the worker will read (JPEG headers only;
# ids: one pano id per line). A 13312 x 6656 file of a pano recorded as 16384 x 8192 is the top-left 13/16 of
# its tile grid: plan keeps it as 'padded' (black frame, flagged padded_photo, no photo over 25% black, full
# panos first); any other size mismatch is dropped.
python3 ns_stretch_render.py --census /scratch/<user>/ns_dims.txt --ids <pano ids> \
    --store /projects/makeabilitylab/sidewalk_panos/Panoramas/columbus-oh
python scripts/ns_stretch_review.py plan --key <cards_key.json> --streets <streets.geojson.gz> \
    --panos <panos.json> --store-list <store_list.txt> --store-dims <ns_dims.txt> \
    [--seen-before c001,c002] [--practice] [--replace-pages]
#   Every input is pinned by sha256 (the key and the --store-dims census only for the main bundle).
#   A re-plan with the same cards, render jobs and rubric (e.g. a new --seen-before) keeps the render
#   and page records. A plan that would change any of them refuses, writing nothing, while a page is
#   built; --replace-pages goes ahead, drops the records and renames each void index__<rater>.html
#   to .void.html.
# Photos: on recycle, with the standalone worker (numpy + Pillow only; selftest proves it renders the
# repo's bytes). It stamps --out with the jobs file's sha256 and refuses other jobs: use a fresh --out.
# Output made before the stamp existed: write the sha256 of the render_jobs.json it was rendered from as
# the only line of <out>/jobs.sha256, then ingest (ingest's refusal prints the hash).
nice -n 10 python3 ns_stretch_render.py --jobs render_jobs.json \
    --store /projects/makeabilitylab/sidewalk_panos/Panoramas/columbus-oh --out /scratch/<user>/ns_out --workers 8
python scripts/ns_stretch_review.py render --ingest <the worker's --out, pulled back>   # or --store <local store>
#   render checks every file before it changes the bundle. Other images void the pages; the same images
#   (e.g. the same output ingested again) keep them.
python scripts/ns_stretch_review.py page --rater jonf        # -> <bundle>/index__jonf.html
python scripts/ns_stretch_review.py score --rater jonf [--interim]
# After PR 234's readout fix: B1's precision re-score from the committed D1/D2 answers (no bundle needed)
python scripts/ns_stretch_review.py rescore --face-readout docs/overnight/data/nosidewalk_side_intervals_eval/face_readout.csv \
    --face-readout docs/overnight/data/nosidewalk_side_intervals_eval/face_readout_inclusive.csv \
    --out docs/data/ns_stretch_220/rescore_pr234.json
#   reads the newest <bundle>/<sheet>__jonf__<YYYY-MM-DD_HHMM>.json (move the download there), else the
#   older verdicts__jonf.json; --verdicts PATH overrides.
python scripts/ns_stretch_review.py selftest [--pano <a local store jpg>]
#   page refuses a cards.json, image set or rubric other than the ones plan and render recorded, missing
#   planned images, and files the plan does not name (delete an OS file such as Thumbs.db). The items hash (the storage key) binds the rater, the rubric, cards.json and
#   the images, not the commit, so a page rebuilt after a code fix keeps its ratings. score, though,
#   compares the export's whole meta (commit included) with build.json's page: after any page rebuild,
#   reload the page and export again before scoring. score refuses a practice bundle, another sheet, a
#   changed key, unknown answers, and undecided cards without --interim (never published; shares not
#   printed). The precision re-score carries `applies`: it is a B1 result only when D1 reads as correct
#   detections.
```

## Crosswalk detector (second label type)

```bash
# CROSSWALK (#168; RampNet#274 crosswalk_s4, a local checkpoint, not on Hugging Face).
# --types takes a comma list; --crosswalk-checkpoint (or env CROSSWALK_CHECKPOINT) is required
# with Crosswalk and its sha256 must be in detectors/checkpoints.py KNOWN_CHECKPOINTS (s4 =
# ebad379b...; copies on klone /gscratch/makelab/jonf/crosswalk274/v4_s1/ and the lab share
# /projects/makeabilitylab/RampNet/archives/stage1_crosswalk_detector_274/checkpoints/crosswalk_s4/).
# Crosswalk's frame is fixed by its spec: argmax, border keep, floor 0.05, operating point
# 0.23, rig mask on. --decode/--border are CurbRamp's and are refused without CurbRamp.
python main.py <area>.geojson --name <city>_crosswalk --types Crosswalk \
    --crosswalk-checkpoint <path>/final_step_1000.pth
# ...both types in one pass (one shared GPU lock). Both models ran together on the 8 GB RTX 3070
# for a 4-pano smoke (--limit 4, batch size 1, 2026-11-15); peak memory was not measured and
# no longer run has been tried. The end-of-pass detector line counts panos at the 50-peak cap.
python main.py <area>.geojson --name <city>_both --types Crosswalk,CurbRamp --crosswalk-checkpoint <pth>

# LOADER ACCEPTANCE TEST (GPU, not in CI): CrosswalkDetector on the exact JPEGs RampNet inferred
# on, peak for peak against its stored s4 predictions (pass rule in the script's docstring;
# exits 0 on PASS). <A> = the archive stage1_crosswalk_detector_274 (lab share, or a local copy).
python scripts/crosswalk_parity.py --checkpoint <A>/checkpoints/crosswalk_s4/final_step_1000.pth \
    --preds <A>/work/s4_preds/score_preds_v4/crosswalk_s4/test.jsonl \
    --images <A>/stage2_root/images/test --out <scratch>/parity_test
# ...val (1,029 panos): .../val.jsonl + images/val; (b'): bprime_preds_v4/crosswalk_s4/bprime.jsonl
# + <A>/bprime/images_4096. Measured 2026-11-15 (RTX 3070, torch 2.8.0 vs RampNet's A40, 2.6.0):
# PASS on all three -- test 3,783/3,783 peaks at the same pixel, val 6,124 + 1 near-tie swap
# (two coarse cells 7 px apart, values 2e-6 apart), bprime 3,097/3,097; max |diff| 5.1e-5;
# operational (>= 0.23) counts identical. The rule was then tightened (only the 0.05 floor
# excuses an unmatched peak; it had also excused peaks near 0.23, which had excused none) and
# the test split re-run under it: the same PASS, excused 0, operational 2,405 = 2,405.
#
# THE 0.23 OPERATING POINT HOLDS ON LABELER-MADE PIXELS (2026-11-16, PR #188 follow-up
# comment issuecomment-6909410126). RampNet's stored JPEGs are the native PS store pano
# shrunk to 4096 px and saved at JPEG q92; re-running that recipe reproduces its stored
# predictions. Scored with RampNet's scorer on the Seattle test GT at 0.23: the labeler's
# store path (store JPEG -> panorama.normalize_image, what a records-mode run feeds the
# detector) P 0.802 / R 0.850 / F1 0.825 vs stored 0.815 / 0.843 / 0.829 (348 panos with a
# native store JPEG); the live zoom-3 GSV fetch P 0.832 / R 0.835 / F1 0.833 vs stored
# 0.829 / 0.843 / 0.836 (278 fetchable panos). Individual peaks move between paths (crosswalk_parity.py
# --native, report only, fetches through the labeler's GSV path instead of reading the
# JPEGs: median per-pano max |diff| 0.044, max 0.27), but F1 stays within half a point (the
# store path's precision is 1.3 points lower, its recall 0.7 higher). Seattle only: it says
# nothing about Juneau imagery, where RampNet's rated marks put s4's recall at 63 of 110. The
# two scripts behind the table are not yet in the repo.

# SMOKE SEND RUNBOOK for a new city (every step needs Jon's clearance of the exact plan, and
# the city and s4-vs-s7 are his call). Juneau went first: the store-backed pilot below sent
# 3,525 + 54 Crosswalk labels to juneau-test on 2026-11-17 (0.23, under the range gate), and
# its committed submission records name no other endpoint.
#   1. a SMALL area of a city whose PS server is up, a fresh --name, --types Crosswalk --limit 20
#   2. python send_to_ps.py runs/<n>/results.jsonl --dry-run      # labelType Crosswalk, >= 0.23
#   3. send to the TEST endpoint only: --endpoint https://<city>-test.../ai/submitLabelsOnPano --limit 5
#   4. Jon looks at where the labels land on the map before anything goes further. PS places
#      each label from its pano pixel, and a far detection lands short of its target (the
#      distance estimate is bounded near 23.85 m), which is what the RANGE GATE below holds back.
# A Crosswalk file's submission record says label_types + type_frames (keep); its frame guard
# compares only with campaigns that sent Crosswalk. Bands (--max-confidence) are refused.
# A STORE-BACKED PILOT (a city whose panos PS already holds; Juneau first):
# detect_from_store.py --records runs Crosswalk on the store pixels of exactly the panos a
# finished campaign sent, copying each pano block from that results file (so source, the
# reposition.py-moved positions and credit lines match what PS holds), and inherits the
# source run's imagery_source / mapillary_position / area.geojson. send_to_ps.py treats the
# file as store-built (manifest `pixels`) and lets it through because it carries no CurbRamp
# (PR #179). Run position_check.py on the new run dir before any send (a Mapillary file).
# --records must be the file PS actually received: its <file>.submission.json must record the
# file's own sha256 and some lines sent (refused otherwise), and the manifest's `pixels` keeps
# the endpoints as records_received_by. After reposition.py that is the repositioned file
# (Juneau: results.check.jsonl), never the pre-reposition results.jsonl. The binding is by
# resolved path + sha256, so resume from the checkout the run started in. `pixels.store` is the
# copy the pixels were read from (Juneau: klone scratch); the durable source is the PS pano store.
# Juneau: runs/juneau_crosswalk (from runs/juneau/results.check.jsonl) and
# runs/juneau_expansion_crosswalk (from runs/juneau_expansion/results.jsonl); Jon's juneau-test
# votes and the AI validator's scores are in runs/juneau_crosswalk/validation/ (its README).
python scripts/detect_from_store.py --run-dir runs/<city>_crosswalk --store <store>/<city> \
    --records runs/<city>/results.jsonl --types Crosswalk --crosswalk-checkpoint <pth>
# NOT yet for Crosswalk: reinfer.py (CurbRamp only), detect_from_store.py's server-metadata
# mode (CurbRamp only; it writes GSV pano blocks). Fusion shipped in PR #176 (see below).
#
# RANGE GATE (#192, Jon 2026-11-17). PS places a label from its pixel row with a distance
# estimate bounded near 23.85 m, so far detections land far short of their target. send_to_ps
# holds back every Crosswalk detection STRICTLY shallower than 5.625 deg below the image horizon
# (DetectorSpec.min_depression_deg; detectors.beyond_range_gate). Peaks sit on 2.8125-deg cells,
# so the cut is a cell edge: row 272/512 is exactly 5.625 and is kept; rows 267/268 go, 275/276
# stay. Image frame, no pose. CurbRamp is ungated. Juneau at 0.23: 4,400 -> 3,525 labels
# downtown, 60 -> 54 in the expansion. The dry run and the real run print "Held back by the range
# gate" per type; those detections are excluded from the "below --min-confidence" count.
# results.jsonl keeps every detection, but no route sends the held-back ones later yet: that
# needs new code (e.g. a gate band, by analogy with confidence bands, which are refused on any
# file that is not CurbRamp-only). Each campaign entry of a gated type's record (endpoint
# entry, types[T], band) carries range_gate_deg: the cut it was sent under, or null; a CurbRamp
# record gains no key. A resume keeps the recorded cut. If it differs from the spec's, the run
# refuses unless the lines already sent carry the same label count under both cuts; then it
# adopts the spec's cut with a NOTE (runs/juneau_crosswalk's 8-line, 0-label test campaign is
# this case). Adoption needs a trusted record: after --ignore-submission-guard, or with a sidecar
# short of the recorded lines, the recorded cut is kept; counts are taken at the entry's recorded
# min_confidence. --ignore-submission-guard finishes a refused campaign under the recorded cut.
# A dry run sends the spec's cut and prints what a real run would do (adopt, keep, refuse).
# RECONSTRUCT what a campaign sent: send_to_ps.transform_record(rec, ..., mask_rig=<rig_masked>,
# range_gate=<range_gate_deg>) (a number = that cut, None/False = ungated, True = the spec's);
# position_check.campaigns_for, coverage_check/review_order's replay and reinfer's derived record
# all do. The held-back labels are transform_record(..., range_gate=False) minus the gated payload.
# Crosswalk fusion: fuse_sites.py --label-type Crosswalk (sites.Crosswalk.jsonl); its spec has no
# fuse_overrides, so the association knobs are CurbRamp's.
```

## NoSidewalk labels (proposal, dry run only)

```bash
# #220. Per-side student -> placed labels -> a results file send_to_ps.py accepts in --dry-run and
# refuses to send. Needs a GPU, the pano store, the student heads and the DINOv3 ViT-L/16 directory
# (both on klone; the module checks each file's sha256). --results = the file PS received. Resumable; with
# view_scores.csv complete it runs on the CPU without --panos/--backbone.
python scripts/emit_nosidewalk.py runs/juneau --results results.check.jsonl --panos <store>/juneau-ak \
    --checkpoint probe_feats1024.pt --backbone <dinov3-vitl16-pretrain-lvd1689m dir> --out runs/juneau_nosidewalk \
    --segmenter <mask2former-swin-large-mapillary-vistas-semantic snapshot dir>   # optional: dots on visible ground
python send_to_ps.py runs/juneau_nosidewalk/results.jsonl --dry-run     # without --dry-run: refused, whatever the flags
#   --hold-unsure also holds back labels under 0.7 confidence or on a stretch under 20 m (off by default, not adopted)
# Label-level scoring on Laurens (development data) from cached view scores (CSV view_id,p_missing).
python scripts/nosidewalk_label_eval.py --scores stored_view_scores.csv --results results.raw.jsonl --out <dir>
```

Design, limits and numbers: [nosidewalk-labels.md](nosidewalk-labels.md).

## Rig persistence study (overnight)

```bash
# RIG PERSISTENCE. Flags a detection >= 0.30 when the same heatmap spot (within T px, seam-wrapped)
# fires in >= K distinct non-stationary frames of its capture sequence; tunes (T, K, F) on Laurens,
# freezes them, scores the other open cities against the 49 deg nadir mask (not applied here).
# Refuses multi-type (#168) and non-default decode/border records. No network/GPU; ~3 min;
# byte-identical on rerun. Verdict and caveats: docs/overnight/rig_persistence.md.
python scripts/rig_persistence.py run --runs-root runs --benchmark-root ../RampNet/benchmark \
    --out docs/overnight/data/rig_persistence        # --rule frozen|local|both, --cities ...
```

## Bearing refit study (overnight)

```bash
# BEARING REFIT. Bearing-only IRLS ray intersection (B) vs fusion's flat 2.6 m GLS (A) on one
# frozen site set (tier 0.55, rig mask, >= 3 views); leave-pano-out azimuth error against RampNet
# boxes/peaks, GT-free leave-one-view-out, and a wrong-height stress (2.0 / 3.2 m; B solvable
# needs spread >= 10 deg on both sides). `run` writes per-city CSVs, `summarize` applies the
# pre-registered rules. No network/GPU; 2-4 min per city. Doc: docs/overnight/bearing_refit.md.
for c in richmond laurens bayonne paterson; do
  python scripts/bearing_refit.py run $c --run-root runs --benchmark-root ../RampNet/benchmark
done
python scripts/bearing_refit.py summarize     # -> docs/overnight/data/bearing_refit/summary*
```

## Recall by tilt study (overnight)

```bash
# RECALL BY TILT. One row per GT ramp of the judged RampNet bundles (no run files), the pano's
# pose in #113's convention, and the pre-registered three-clause rule (quartile gap, logistic
# coefficient, within-rig x city pose shuffle). --lyon-tilt is REQUIRED to exist (Lyon's pose
# source); the script raises rather than reading Lyon as unposed. Bundles must be CurbRamp-only.
# ~10 s, seeded. Doc: docs/overnight/recall_by_tilt.md.
python scripts/recall_by_tilt.py --benchmark-root ../RampNet/benchmark \
    --lyon-tilt ../RampNet/analysis_out/pano_tilt/lyon.json \
    --out docs/overnight/data/recall_by_tilt        # --quick: smoke draws only
```

## Best-view emission study (overnight)

```bash
# BEST-VIEW EMISSION. Arms choose which of today's labels to emit (all / one best-dip member per
# fused site / random member / range gates), each scored at SERVER placement (ps_placement)
# against the city inventory: anchored p90 distance, coverage at 3/5/8 m, workload, approximate
# server clustering. The inventory is verified only when its sha256 matches
# runs/<city>/inventory_oracle/inventory.json; any other file is a SUBSTITUTE and `verdict`
# prints UNDETERMINED. VERDICT: FAIL on the verified 2026-09-26 snapshots (Gainesville reads the
# first 35,204 lines of its grown results.jsonl; the doc's Replication stages a scratch runs
# root). Needs numpy, scipy, shapely; no network. Doc: docs/overnight/best_view_emission.md.
python scripts/best_view_emission.py score bend gainesville --runs-root <scratch>/runs
python scripts/best_view_emission.py verdict
```

## Per-rig threshold study (overnight)

```bash
# PER-RIG THRESHOLD. Leave-one-city-out over 8 judged open-imagery RampNet bundles: a threshold
# per camera rig (A2) vs one global threshold chosen the same way (A1) vs production's 0.30 (A0),
# maximizing U = TP - lambda FP (lambda 1). Predictions are RampNet's low-floor op_cache (Lyon:
# the run's stored peaks), cut to the 0.10 floor, exclude_border and the rig mask. Sub-0.55
# precision is a lower bound (bundle trap). VERDICT: FAIL; 0.30 holds. ~40 s plus bootstrap
# (2,000 draws, 200 rig shuffles), seeded. Doc: docs/overnight/per_rig_threshold.md.
python scripts/per_rig_threshold.py --rampnet-root ../RampNet \
    --out docs/overnight/data/per_rig_threshold          # --quick: smoke draws only
```

## Dual-corner split study (overnight)

```bash
# DUAL-CORNER SPLIT. Splits fused sites at their minimum-chi-square two-part cut and emits one
# best-view label per part (scored like best_view_emission, at SERVER placement). `tune` reads
# Bend only (the rule is frozen in the script); `score` runs both cities, tiers 0.30/0.55, frames
# auto/2.6 m, the frozen rule and the exploratory `knee`. Same verified snapshots and scratch
# runs root as best_view_emission (Gainesville = first 35,204 lines). VERDICT: FAIL in Gainesville
# (all three clauses). Needs numpy, scipy, shapely; no network; about 15 min.
# Doc: docs/overnight/dual_corner_split.md.
python scripts/dual_corner_split.py tune bend --runs-root <scratch>/runs
python scripts/dual_corner_split.py score bend gainesville --runs-root <scratch>/runs
python scripts/dual_corner_split.py verdict
```

## Crosswalk FP filter study (overnight)

```bash
# CROSSWALK FP FILTERS. GT-free geometric filters for the Juneau Crosswalk pilot's labels:
# rig-cell mask (A), steep-dip cut (B), dip x beside-the-vehicle band (C), A union the better
# of B/C (D), each tuned on the non-random votes and confirmed once on the seeded random sample
# (weighted to 3,579), with a random-removal control. VERDICT: C passes the registered rule but
# is not independent of its design (design_leak_sensitivity.csv); nothing adopted. --results is
# the CurbRamp run over the same panos (pano blocks only, for camera-to-travel offsets).
# Stdlib only; ~20 s. Doc: docs/overnight/crosswalk_fp_filters.md.
python scripts/crosswalk_fp_filters.py --validation-dir runs/juneau_crosswalk/validation \
    --results runs/juneau/results.jsonl --out docs/overnight/data/crosswalk_fp_filters
```

## Image tilt study (#225)

```bash
# IMAGE TILT. World-up from the pixels on four 90-degree views: LSD line lean (RANSAC, pole gate,
# level/sky prior) and GeoCalib per view (inverse-variance combine, 9-frame coarse search so a fallen
# rig is reachable). Scored on Laurens panos leveled by their SfM pose and rotated by known tilts, and
# on the raw Laurens panos against SfM. Only GeoCalib is missing from requirements.txt (pinned install and the
# versions run: section 6 of the doc). GeoCalib: ~14 s/pano on an RTX 3070, line lean ~0.4 s on CPU.
# `estimate` prints only a row count. `pair-sheet` builds a 2AFC page (as captured vs levelled, shuffled;
# answer key in pair_mapping.csv beside it). Both refuse a path in the repo. Don't rate a pair sheet built
# before 2026-12-13's fix: its levelled strip is blurred. `score-sheet` scores estimates against an exported
# verdicts JSON, with the threshold's plateau, exact intervals, leave-one-out and bootstrap range. The
# 100-card estimates were computed after the verdicts were exported and committed (so not blind in timing),
# by estimator code frozen before the export.
# New work: the port in sidewalk-panorama-tools (its PR 271). Doc: docs/image-tilt-study.md.
python scripts/image_tilt_study.py synthetic --panos <dir of pano/<id>.js> \
    --results runs/laurens/results.jsonl --out <scratch>/syn.csv   # --estimators, --shard k/n
python scripts/image_tilt_study.py laurens --panos <dir> --results runs/laurens/results.jsonl --out <scratch>/laurens.csv
python scripts/image_tilt_study.py report <scratch>/*.csv
python scripts/image_tilt_study.py estimate --panos <sheet>/pano --out <outside the repo>/estimates.csv
python scripts/image_tilt_study.py pair-sheet --panos <sheet>/pano --estimates <estimates.csv> \
    --estimator geocalib --out <outside the repo>/pair_sheet
T=docs/data/tilt_check_223   # this prints section 8's tables
python scripts/image_tilt_study.py score-sheet --estimates $T/estimates_2026-12-12.csv \
    --verdicts $T/verdicts_jonf_2026-12-12.json --selection $T/selection.csv --threshold 8.29 \
    --flag 1090594409446165 --reference-sequence vngsVZuQaY9U4lF7zJ6dro --disagreements
```

## Overnight figures

```bash
# One takeaway figure per overnight study, from the committed CSVs only (no run files, no
# network): docs/figures/overnight/<study>.png, byte-reproducible with the same matplotlib.
python scripts/overnight_figures.py
```

## CurbRampDINOv3 (second curb-ramp model)

```bash
# NEW Mapillary / Panoramax towns only (RampNet#107): replaces CurbRamp in the run, sent at 0.35.
# --dinov3-checkpoint (or env DINOV3_CHECKPOINT) is required; any other weights file is refused.
# The town's host must be in curb_ramp_model_guard.CURB_RAMP_MODEL_HOSTS before a send.
python main.py <town>.geojson --name <town> --source mapillary --types CurbRampDINOv3 \
    --dinov3-checkpoint <path>/final_step_9378.pth
```

Steps, refusals, who reads the records and the licence: [dinov3-curb-ramp.md](dinov3-curb-ramp.md).

## Crosswalk send gate

Rule, contract and evidence: [crosswalk-send-gate.md](crosswalk-send-gate.md).

```bash
# BUILD (GPU; klone or any CUDA box): crosswalk_gate.json beside results.jsonl. Runs the Vistas
# segmenter (pinned revision) on every pano with a Crosswalk detection >= 0.23 and writes one
# verdict per detection, bound to the results file's sha256 + byte length. Pixels: --store first
# (<id[:2]>/<id>.jpg or <id>.jpg; a file that is not the whole panorama (#238) or does not decode is
# never measured), else the run's own source (fetch_pano, as main.py; Mapillary
# needs MAPILLARY_ACCESS_TOKEN). A retryable fetch failure is retried (--fetch-retries 3, backoff
# --fetch-backoff 15 60 240 s); a pano still without pixels is listed in the gate's no_pixels and
# its labels dropped, and the run ends with "NOT GATED: N pano(s) ... M sendable label(s)".
# Resumable through <gate>.cache.jsonl (not tracked); a pano without pixels is never reused from
# it, so a re-run tries every one again. With --no-fetch the reason is `not in`, `wrong frame in` or
# `unreadable in --store`. The FIRST rebuild over a cache from before #238's check measures its
# full-size GSV panos (16384x8192, 13312x6656) and its 3328x1664 ones again, once: those entries do not say where their
# pixels came from (crosswalk-send-gate.md, "Where the pixels came from"). Entries a started gated
# campaign is bound to are kept, a test server's included; the log names the endpoints, and
# --remeasure-despite <test endpoint> measures them again before the prod send. Retry BEFORE the first send: a started campaign resumes
# under a rebuilt gate only if every verdict in the file is unchanged. The gate file is tracked. About 1.4 s per pano on a klone GPU, 1.6 s on the RTX 3070.
python scripts/build_crosswalk_gate.py runs/<city>_crosswalk
python scripts/build_crosswalk_gate.py runs/<city>_crosswalk --store <store> --no-fetch
# ...offline HF cache without refs/main: --checkpoint <cache>/snapshots/4772b6bf...

# SEND: a Crosswalk send refuses a missing / stale / malformed / other-rule gate, drops what it
# drops, prints "Held back by the send gate", and records crosswalk_gate {rule, segmenter
# revision, gate sha256, verdicts_sha256} in the campaign entry. A campaign cannot switch rules
# (gated <-> ungated) on resume, nor resume under a rebuilt gate whose verdicts differ anywhere in
# the lines the file had at the last record write, sent or not (crosswalk-send-gate.md, "After a
# partial send"). A gate listing panos without pixels refuses; --drop-ungated drops their labels
# and records the flag, the sent lines' dropped-label count and the pano ids.
python send_to_ps.py runs/<city>_crosswalk/results.jsonl --dry-run
python send_to_ps.py runs/<city>_crosswalk/results.jsonl --endpoint <url> --drop-ungated
# Send ungated (recorded as {overridden, reason}); a campaign sent before the gate existed
# resumes only this way:
python send_to_ps.py runs/<city>_crosswalk/results.jsonl --endpoint <url> --no-crosswalk-gate

# ONE LABEL PER CROSSWALK (#210; opt-in, new towns only, not for a send: the Los Angeles test is undecided): CPU,
# after the build above. Writes crosswalk_grouped_gate.json (tracked); --second-view is part of
# the rule. Build once and commit it before sending. Labels sent from elsewhere, with no record or
# sidecar here, are not seen. After an append, keep the old grouped file and rebuild both gates:
# appended panos send none. Prints why each detection is not sent, and refuses a gate not built at
# the model's own cut-off (`cut_off` in detectors/checkpoints.py; build_crosswalk_gate.py --min-confidence).
python scripts/crosswalk_grouping.py runs/<city>_crosswalk
python send_to_ps.py runs/<city>_crosswalk/results.jsonl --endpoint <url> --one-per-crossing

# SCORE the prospective check (Rio Linda, Richmond) from the committed ratings:
python scripts/crosswalk_gate_score.py --page rio_linda_strat
python scripts/crosswalk_gate_score.py --page richmond
```

## Crosswalk harvest training labels

Rules, schema, counts and hashes: [crosswalk-harvest-labels.md](crosswalk-harvest-labels.md) (#244). CPU
only (klone: `sbatch`, never a login node). Every path comes from the CLI; `--root` is the harvest root
and the other inputs default to its layout (`opus/cards.csv`, `opus/panos.csv`,
`opus/results/mlyh_claude-opus-5-5.jsonl`, `train/records.jsonl`, `train/dets_s4.jsonl`,
`train/vistas/train/`, `vectors/<area>/inventory.geojson`, `selection/sealed_ids.txt`, `PLAN.md`).

```bash
# SMOKE: the first 50 panos by id. --out must not exist; a build is never overwritten.
python scripts/harvest_labels.py --root <harvest root> --out <out>/smoke50 --limit 50

# BUILD 1 (before Jon rates). --trainer-py runs the pinned RampNet trainer's own validators
# (supervision_mode, supervision_ignore_boxes, supervision_negative_points, lifted out of train.py
# with ast; train.py itself is never imported) over every rampnet/*.json and records its sha256.
# --expect-sha256 NAME=HASH refuses a changed input (names as in MANIFEST.json "inputs", including
# vistas, the hash of the grids' VISTAS_SHA256SUMS, checked once the grids are read).
python scripts/harvest_labels.py --root <harvest root> --out <out>/build1 \
    --trainer-py <RampNet>/stage_two/train.py --expect-projections 3445 \
    --expect-sha256 plan=<PLAN.md sha256>

# Rebuild and compare (byte for byte, through SHA256SUMS):
python scripts/harvest_labels.py --root <harvest root> --out <out>/build1 --trainer-py <...> --check

# SHEETS. A: the held inventory cards (Opus not_crosswalk on a qualifying piece), from build 1.
# B: a seeded 50 of the crosswalk_no_inventory cards; draw-j4 writes the ids once, before rendering.
# sheet-a compares every store file with the size in the harvest's records.jsonl (the path in the
# build's MANIFEST.json, or --records) and writes nothing if one is not the whole panorama (#238).
# The #244 harvest store holds 4096x2048 copies only (3,608 of 3,608, 2026-12-24), so there the check
# can refuse nothing, and every pano whose recorded size is another counts as not checkable.
python scripts/harvest_review_sheet.py sheet-a --labels-dir <out>/build1 --store-dir <harvest root>/train/store --out <sheets>/a
python scripts/harvest_review_sheet.py draw-j4 --labels-dir <out>/build1 --out <sheets>/b/draw_j4.json
python scripts/harvest_review_sheet.py sheet-b --draw <sheets>/b/draw_j4.json --opus-items <harvest root>/opus/items.jsonl --out <sheets>/b
python scripts/harvest_review_sheet.py score --export <harvest_j4_244_verdicts.json>   # precision, Wilson 95%

# BUILD 2: Jon's sheet A export. Its sheet slug and items hash must match this build's held pieces
# (sheet ids are <card_id>.<piece hash>, so a changed piece refuses);
# crosswalk -> positive (why jon_review), everything else stays ignore. New --out, own manifest.
python scripts/harvest_labels.py --root <harvest root> --out <out>/build2 \
    --ratings <harvest_j2_244_verdicts.json> --trainer-py <...>
```

Refusals: a path with a `sealed` component, a record whose split is not `train`, a pano in
`sealed_ids.txt`, a missing / duplicate / unknown Opus verdict or reason, a frozen `vistas_xw_002`
that the grid does not reproduce, a recomputed projection count or position that differs from
`panos.csv` / `cards.csv`, a det or vis card within 0.03 of any projection, and a negative within
the trainer's 0.05 of a positive.

## Crosswalk harvest label set L2

`scripts/harvest_promote.py` (#247): a post-pass over a finished `harvest_labels.py` build (L1) that
adds the paint-backed `crosswalk_no_inventory` cards as positives (L2). The rule, its clarifications
and the assertions are in [crosswalk-harvest-labels.md](crosswalk-harvest-labels.md#amendment-l2-dated-2026-12-16-promoting-the-paint-backed-crosswalk_no_inventory-cards-247).
CPU only (klone: `sbatch`). Run it from the builder's commit: it refuses if `harvest_labels.py`
differs from the file that made the base build. Five pins are required.

```bash
PINS="--expect-sha256 base=<sha256 of <L1>/SHA256SUMS> --expect-sha256 sheet_b=<export sha256> \
      --expect-sha256 sheet_b_draw=<draw_j4.json sha256> --expect-sha256 amendment=<sha256> \
      --expect-sha256 clarifications=<sha256>"
IN="--base-build <L1> --root <harvest root> --sheet-b <harvest_j4_244_verdicts.json> \
    --sheet-b-draw <draw_j4.json> --amendment <amendment.md> --clarifications <DECISIONS.md>"

# Counts only (steps 1-4): counts.promotion and the duplicate diagnostics under both readings
# (plain split and the proposed merge). Writes nothing.
python scripts/harvest_promote.py $IN $PINS --counts-only

# Build L2. --out refuses unless both radii are given (the duplicate rule is pending): 0 0 is the
# plain split, 0.05 0.05 the proposal. --count-window defaults to the pre-registered 900 1208
# promoted cards. --trainer-py as in the builder. An existing <out>.partial refuses (never deleted).
python scripts/harvest_promote.py $IN $PINS --out <out>/build3_L2 --merge-radius <R> --l1-positive-radius <R> \
    --trainer-py <RampNet>/stage_two/train.py

# Rebuild and compare (same radii):
python scripts/harvest_promote.py $IN $PINS --out <out>/build3_L2 --merge-radius <R> --l1-positive-radius <R> \
    --trainer-py <...> --check
```

## Crosswalk gate on GSV: prospective test (Teaneck, St. Louis)

Pre-registration, result and full replication (with the lab-share archive's path and sha256):
[crosswalk_gsv_test_20261208/RESULTS.md](crosswalk_gsv_test_20261208/RESULTS.md).

```bash
# GSV E1 TEST (2026-12-08/09). draw_areas.py drew the areas (seed 20261208; --citywide-cells = St.
# Louis's Amendment 1); gsv_test.py `sample` drew 80 + 10 cards per city, `fetch` built the
# candidates CSV for RampNet's score_274.py cards page, `freeze` read the merged gate files
# (Amendment 2), `table`/`human` give the city-wide and exploratory human-label numbers. The
# gate files came from scripts/build_crosswalk_gate.py at adcf2b21 (klone/gsv_gate.sbatch).
# NOT USED for any reported number (pre-Amendment-2 path): klone/gsv_e1.sbatch, `gsv_test.py
# points`, the --e1 options, and overnight vistas_pano_gate.py --fetch-gsv.
# Offline from committed files: score.py reproduces score.json byte for byte (its
# precision_e1_unsure_as_no is a not-pre-registered worst case); figures.py draws fig_precision.
D=docs/crosswalk_gsv_test_20261208
python scripts/crosswalk_gsv_test_20261208/score.py --freeze $D/e1_freeze_gsv_2026-12-08.json \
    --ratings teaneck=$D/ratings_teaneck.csv --ratings st-louis=$D/ratings_st-louis.csv --out $D/score.json
python scripts/crosswalk_gsv_test_20261208/figures.py --dir $D
```

## Overnight Crosswalk study (E1 to E5, 2026-12-08)

Results, the map from the hand-off's scratch names to the committed files, and what was not
committed: [overnight_crosswalk_20261208/RESULTS.md](overnight_crosswalk_20261208/RESULTS.md)
(preface). Inputs (Jon's Juneau votes, run files, marks, Graph API caches) are not in the repo,
so these scripts document how each committed JSON was made; they do not rerun offline.

```bash
# E1 vistas_pano_gate.py (GPU; the segmenter gate, superseded in the send path by
#    scripts/build_crosswalk_gate.py) + e1_score.py.  E2 static_breaker.py, e2_juneau.py,
#    e2_report.py, e2_corroboration_sample.py.  E3 e3_recall.py.  E4 e4_gemini_marks.py,
#    e4_placebo.py.  E5 rig_scout.py, densest_core.py, e5_aggregate.py.  Day 2 day2_freeze.py,
#    day2_city_table.py.  Shared Juneau weighting: juneau_scoring.py.  klone/: the sbatch files.
# Each script's docstring gives its exact usage, e.g.:
python scripts/overnight_20261208/e1_score.py <e1 out dir> <votes csv> <juneau_probe.json> <out.json>
```

## Tests

```bash
# Run the tests (no GPU/network/model; light deps via requirements-test.txt)
pytest
```

## Submit to Project Sidewalk

```bash
# Submit a produced JSONL file to a Project Sidewalk endpoint
python send_to_ps.py runs/bend/results.jsonl --dry-run
python send_to_ps.py runs/bend/results.jsonl --endpoint https://<server>/ai/submitLabelsOnPano
```
