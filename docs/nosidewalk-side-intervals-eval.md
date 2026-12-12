# NoSidewalk side-interval readout on real Sonnet answers: Laurens, IA and Columbus, OH

Part of #220. Stacks on PR 233 (`side_intervals.py`, the readout) and PR 232 (`ground_grid.py`). Code:
`scripts/nosidewalk_side_intervals_eval.py`; small data: `docs/overnight/data/nosidewalk_side_intervals_eval/`.
Written by Claude Opus 5.5 (`claude-opus-5-5`). **Zero spend:** no API call of any kind, no remote host, no
download. Every input is a Sonnet 5.5 answer that PR 231 already paid for.

## 1. Pre-registration (committed and pushed before any score is read)

### Question

PR 230 and PR 231 found that Sonnet 5.5 reads single views correctly (Columbus view AUC 0.978 against the
inventory at the view's own location) but that pooling a side's views with q75 turns a side whose sidewalk ends
partway into "present": partial-absent vs present face AUC 0.804 (Laurens) and 0.848 (Columbus), against about
0.975 for fully absent sides. PR 233's readout fuses each view on the ground and reports absent intervals along
each (segment, side). **On the same answers, does the readout find partial-absent sides better than q75 face
pooling, without losing fully absent sides or adding false alarms on present sides?** And where a per-location
truth exists (Columbus), do its intervals sit where the inventory says the sidewalk is missing?

### Data (read-only, from PR 231's branch `220-sonnet-rural-check` at 48bf12f)

| what | file | used for |
|---|---|---|
| Laurens answers | `docs/overnight/data/nosidewalk_claude_rural/answers_sonnet_p1_laurens_full.csv` (3,006 views) | `p_present` per view |
| Laurens view geometry | `docs/data/nosidewalk_laurens/views_{mly,gsv}.csv` (#209, on main) | pano lat/lng, pano heading, view world heading (`face_bearing_deg`), source |
| Laurens faces, truth, split, q75 | `face_scores_full.csv` (PR 231) | `truth2` (`none` = absent), `tier` (full / partial), `split`, `stratum`, q75 `score` |
| Laurens streets | `docs/data/nosidewalk_laurens/snapshot_2026-12-09/streets.geojson` (#209's frozen snapshot) | segment geometry |
| Columbus answers | `columbus/answers_sonnet_p1_columbus.csv` (2,980 views) | `p_present` per view |
| Columbus view geometry | `columbus/views_spec_columbus.csv` | pano lat/lng, pano heading, `face_bearing_deg`, `s_m`, `local_hits` |
| Columbus faces, truth, split, q75 | `columbus/faces_columbus.csv`, `columbus/face_scores_columbus.csv` | `truth`, `tier`, `split`, `stratum`, q75 `score` |
| Columbus streets | #221's `census_cache/ps/columbus-oh/streets.geojson.gz` (sha256 `3e2bd199...`, the file PR 231's build recorded), branch `220-nosidewalk-phase0` | segment geometry |
| Columbus inventory | #221's cached MapServer pages (`columbus/cache/inventory/`, each page checked against `fetch_meta.json`'s sha256) | per-location truth along s |

Score direction is PR 230's: `p_present` is the probability a sidewalk is **present**; NoSidewalk (absent) is
the positive class; a view or face is absent when its score is <= tau. The 4 `cannot_tell` answers (3 Laurens, 1
Columbus) have no `p_present`; their views contribute no footprint, as q75 already drops them.

### How views become footprints

- One `ground_grid.GroundGrid` per street (cell 1 m, square, centred on the street's bounding box, extent = the
  box's larger side + 2 x 30 m), so a view's footprint (out to `geo.DEFAULT_MAX_RANGE_M` = 25 m) is never clipped.
  Only that street's views go in, the same views q75 pools for its two faces. Each pano is added once with its
  views of that street (both sides), as `add_pano` requires.
- Each view: `ground_grid.footprint_from_view(pose, heading_deg=face_bearing_deg, fov_deg=90, pitch_deg=-30,
  value=p_present, channel='sidewalk_present')`. `face_bearing_deg` is the view's **world** heading (the
  views CSVs' `view_heading_deg` is relative to the pano centre column; `face_bearing = pano_heading +
  view_heading`, checked below). 90 deg FOV, square, pitch -30 deg, 1024 px is the render geometry of #203 / #209
  / PR 231. Pose from `geo.pano_pose` with the pano's lat/lng and compass heading, pitch/roll null (flat, as
  fusion's default); camera height `geo.DEFAULT_CAMERA_HEIGHT_M` = 2.6 m for every pano; error model
  `geo.error_model_for(source)` (GSV or Mapillary).
- `RefSegments` holds every open PS street whose bounding box comes within 30 m of the grid, coordinates in their
  digitized order, so a cross street claims its own cells near corners. Only the profiles of the target street's
  two sides are read.
- **Side convention.** PR 231's faces use "left = left of the edge's digitized direction" (`EdgeGeom.project`,
  cross > 0 is left); `RefSegments` uses side +1 = left of vertex order. They agree when the coordinates are
  passed in digitized order, and the script checks it rather than assuming it (gates below).
- Readout: `side_intervals.readout_side_intervals(grids, ref)` with **`SideIntervalParams()` defaults,
  unchanged** (tau 0.28, d 3-10 m, 1 m bins, min_n_panos 1, min_absent_m 10, max_gap_m 5, full_fraction 0.8,
  min_observed_fraction 0.5). Nothing is tuned, on dev or test.

### Geometry gates (no score is read; if one fails, the run stops and is reported, not fixed silently)

1. **Heading:** `(pano_heading_deg + view_heading_deg) mod 360 == face_bearing_deg` within 0.01 deg for every view.
2. **Side:** for each view, of its footprint samples that fall in the 3-10 m strip of its own street, the share
   on the view's own side (by `RefSegments`). Pass if the median view is >= 0.95 on that measure, in each city.
3. **s:** `RefSegments`' s at each pano agrees with the CSV's `s_m` (EdgeGeom) within 1 m for >= 95% of views.
4. **Inventory join (Columbus):** the vendored copy of #221's join rule reproduces `views_spec_columbus.csv`'s
   `local_hits` strings for >= 99% of views.

### Faces and truth (PR 231's, unchanged)

Faces scored by q75 in PR 231 (at least 2 views). Laurens: `truth2` (`none` = absent, with the gravel relabel),
tiers `full` / `partial`; the 2 dev faces with no tier (the relabel) are left out of tier analyses. Columbus:
`truth` from the inventory, tiers `full`, `partial`, `present_mixed`, `present_clean`. Test counts: Laurens 60
full / 41 partial / 47 present; Columbus 275 full / 70 partial / 375 present (85 mixed, 290 clean).

### Arms

- **Q (baseline):** PR 231's q75 face score; absent when <= 0.28. Continuous score for AUC: the q75 score
  (lower = absent).
- **R (readout, primary):** a side is called absent when `readout_side_intervals` reports **at least one
  interval or verdict `absent`** (so `partial` and `absent` count; `unobserved` counts only if an interval was
  still reported, since the readout computes intervals before the coverage verdict). Continuous score for AUC:
  `absent_fraction` = absent metres / observed metres (higher = absent); a side with nothing observed scores 0.
- **M (secondary, not in the verdict):** min over the face's views of `p_present`, absent when <= 0.28 ("any
  view says absent"). It asks whether the ground fusion adds anything beyond the simplest per-view rule.

### Metrics (test split; dev is reported but decides nothing)

Per city, three face sets: `partial` (partial-absent vs all present), `full` (full-absent vs all present),
`all` (every absent vs present).

1. AUC per arm (ties count one half), and the paired difference R - Q (and M - Q, R - M).
2. Recall on the absent faces, false-alarm rate on present faces, precision, for Q, R and M at their operating
   points; paired differences R - Q.
3. 95% CIs from a **street-cluster bootstrap**: streets resampled with replacement within their stratum (PR
   231's `stratum`: Laurens AA / PP / D / AU, Columbus D / W / M / A / P), both faces of a street together,
   2,000 replicates, seed 20261127.
4. Descriptive, marked as test-tuned: Q's recall on partial faces at the largest q75 threshold whose test
   precision is at least R's.
5. **Coverage:** per tier, the share of the side profile observed (`observed_m / span_m`), and the share of
   sides with verdict `unobserved`. **Columbus has at most 3 views per face** (916 of 1,032 faces have 3, 116 have
   2), and a 90 deg view at pitch -30 sees roughly as far along the 3-10 m strip as it is from it, so many bins
   on Columbus sides will be unobserved and many sides `unobserved`. Laurens has about 10 views per face.
6. **Interval agreement (Columbus only).** Truth per 1 m bin: #221's join rule (nearest present/absent
   inventory line within 25 m, within 30 deg of the street, at least 2 m to that side) at the bin centre's s
   on that side. Over bins both observed by the readout and hit by the inventory: per-bin sensitivity and
   specificity of "bin inside a reported interval" against "inventory absent", and the pooled IoU (sum over faces of
   |interval bins AND absent bins| / sum of |interval bins OR absent bins|), on all test faces and on partial
   faces. Descriptive; no bar.

### Decision rule (per city, on the `partial` set, test split)

- **BETTER** if the R - Q AUC difference's CI lower bound > 0, **and** the R - Q partial-recall difference's
  CI lower bound > 0, **and** R's precision on the `partial` set >= 0.90.
- **WORSE** if the R - Q AUC difference's CI upper bound < 0.
- Otherwise **INCONCLUSIVE**.
- **Guard on whole sides:** on the `full` set, the R - Q AUC difference's CI lower bound must exceed -0.03. A
  city that is BETTER but fails the guard reads **BETTER ON PARTIAL, REGRESSES ON FULL**.

**Overall:** **ADOPT the readout (default params) over q75 for teacher face labels** if Columbus (the primary
city: per-location truth, 70 partial and 375 present test faces) is BETTER and passes the guard, and Laurens (41 /
47, the replication) is not WORSE. If Columbus is BETTER and Laurens WORSE: **MIXED**. Otherwise **NOT SHOWN**.

Laurens's truth is expert labels (a face without a NoSidewalk label is "present"), its partial tier is small,
and its CIs will be wide; that is why Columbus is primary.

### Not done here

No re-render, no new answers, no tuning of `SideIntervalParams` or tau, no per-rig camera height, no pose. No
per-location truth for Laurens (expert labels are points on absent stretches only, so they cannot mark where a
sidewalk is present).

<!-- RESULTS BELOW ARE WRITTEN AFTER THE PRE-REGISTRATION ABOVE -->
