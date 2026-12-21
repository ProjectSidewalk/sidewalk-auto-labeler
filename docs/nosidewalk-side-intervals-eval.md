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

## 2. Results

> **Revised 2026-12-21 (PR 234 review).** The numbers below replace the first results of 2026-12-12. Those did
> not reproduce from the committed code, for two reasons found in review (Fable 5.2 and Gemini "Neon"):
>
> 1. **Ties at tau decided by rounding.** Sonnet's answers sit on a few levels, and 0.28 (tau) is one of them:
>    11.1% of Laurens answers and 6.2% of Columbus answers. A 1 m bin seen only by views that answered 0.28 has
>    an exact ratio of 0.28. The readout's float64 `evidence / observed` lands on 0.28 or one ulp either side,
>    depending on summation order and platform, and its `ratio < tau` then flagged or kept the bin by rounding. A
>    Windows run and a Mac run disagreed on 33 of 212 Laurens faces.
> 2. **The readout changed under the script.** The first run used `side_intervals.py` at 58a3006. PR 233 then
>    merged with review fixes (`min_merge_share`, the merge rule, `from_verdict` intervals), and section 1 says
>    "defaults, unchanged", so the re-run uses the merged readout.
>
> **The fix, approved by Jon on 2026-12-21:** keep the registered rule for each arm and make it deterministic.
> The readout is `ratio < tau - 1e-12` (`side_intervals.ratio_is_absent`), so a tie counts as present, which is
> the documented strict `<` in exact arithmetic. Q and M are `score <= tau + 1e-12`, their registered inclusive
> rule. "At or below" for the readout too was considered and not chosen. It would align the three arms, but
> changing a rule after seeing test results would be a deviation from the registration. Its numbers are
> reported below as an **unregistered sensitivity**, so the cost of the choice is visible.
>
> **Other review fixes in this re-run:**
> - The bootstrap resamples every test street within its stratum and only then keeps a face set. It used to
>   filter to the set first, which fixed how many streets of that set a replicate drew and narrowed the CIs.
> - Gate 2 reads unclipped footprints, so it can fail in B2's clipped run.
> - Per-bin precision is reported where the text used specificity.
> - The outputs are full precision and carry no machine-local paths.
>
> **The verdicts do not change:** Laurens INCONCLUSIVE, Columbus INCONCLUSIVE, overall NOT SHOWN, under either
> tie rule. Some secondary readings do change, and they are marked below. The first run's numbers are in git at
> 41099c1 and summarised in "Superseded numbers" at the end of this section.

**What ran.** The pre-registration above was committed and pushed in
[c06fd37](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/commit/c06fd374e90324bba11e43826c6c8e6ecb76460a)
at 20:55:49Z on 2026-12-12, before the script existed. On 2026-12-12 the geometry gates were run alone, with no
score read, and then the scoring once. The 2026-12-21 re-run (macOS arm64, numpy 2.5.3, scipy 1.18.1) runs every
city's gates before reading any score, and stops if one fails. `metrics.json` records the sha256 of
`side_intervals.py` and `ground_grid.py`. Spend: $0.

**Gates: all pass in both cities.**

| gate | Laurens | Columbus |
|---|---|---|
| 1. heading (`pano + view = face_bearing`) | 0 of 3,006 off | 0 of 2,980 off |
| 2. side share, median (10th percentile) | 1.00 (1.00), 2,111 views | 1.00 (1.00), 2,948 views |
| 3. s within 1 m of `s_m` | 100% (median 0.003 m) | 100% (median 0.003 m) |
| 4. vendored inventory join reproduces `local_hits` | n/a | 100% of 2,980 views |

Gate 1 covers every view. Gates 2 and 3 cover only the views on the streets with a scored face (`run_city`
processes those streets alone): 2,114 of Laurens's 3,006 views. Of these, gate 2 counts the 2,111 with footprint
samples in their own street's 3-10 m strip. One of the other 3 answered `cannot_tell`, one points at a strip
another street claims, and one has nothing in the strip. The remaining 892 Laurens views are on streets without
a scored face. They are never turned into footprints and never reach the readout.

**Ties in the data** (`tie_diagnostics` in `metrics.json`): 824 of 20,910 observed Laurens bins and 3,004 of
55,519 Columbus bins sit within 1e-12 of tau. None sits in the band (1e-12, 1e-6], so the tolerance separates
rounding noise from real values cleanly. On the face scores, 18 Laurens and 21 Columbus q75 scores are exactly
0.28, and so are 20 and 42 min-view scores.

### Primary: partial-absent vs present faces (test)

| | Laurens (41 partial / 47 present) | Columbus (70 partial / 375 present) |
|---|---|---|
| AUC, Q (q75) | 0.804 [0.719, 0.874] | 0.848 [0.780, 0.909] |
| AUC, R (readout, absent fraction) | 0.849 [0.770, 0.919] | 0.834 [0.771, 0.886] |
| **AUC, R - Q** | **+0.045 [-0.048, +0.146]** | **-0.014 [-0.087, +0.064]** |
| recall on partial, Q / R | 0.317 / 0.610 | 0.257 / 0.786 |
| **recall, R - Q** | **+0.293 [+0.167, +0.417]** | **+0.529 [+0.412, +0.647]** |
| false alarms on present, Q / R | 0.000 / 0.043 | 0.016 / 0.147 |
| **precision on this set, R** (bar 0.90) | **0.926** [0.800, 1.000] | **0.500** [0.396, 0.600] |
| precision, Q | 1.000 | 0.750 |
| Q's recall at R's precision (test-tuned, descriptive) | 0.390 (q75 <= 0.745) | 0.643 (q75 <= 0.865) |

### Guard: full-absent vs present faces (test)

| | Laurens (60 / 47) | Columbus (275 / 375) |
|---|---|---|
| AUC, Q / R | 0.977 / 0.990 | 0.975 / 0.939 |
| **AUC, R - Q** (guard: lower bound > -0.03) | +0.013 [+0.000, +0.032], passes | **-0.035 [-0.052, -0.020], fails** |
| recall Q / R | 0.783 / 0.950 | 0.720 / 0.920 |
| precision Q / R | 1.000 / 0.966 | 0.971 / 0.821 |

All absent vs present (test): Laurens AUC Q 0.907, R 0.933 (R - Q +0.026 [-0.013, +0.065]); Columbus Q 0.949, R
0.918 (**-0.031 [-0.052, -0.010]**).

### Verdict (pre-registered rule)

- **Laurens: INCONCLUSIVE.** Recall rises by 0.29 (CI wholly above 0) and precision is 0.926, over the bar. But
  the AUC gain (+0.045) has a CI that crosses 0, so the AUC clause fails.
- **Columbus: INCONCLUSIVE.** Recall rises by 0.53, but the AUC difference is -0.014 [-0.087, +0.064] and
  precision on the partial set is 0.50, far under 0.90. The full-side guard fails clearly: the readout ranks
  whole sides 0.035 worse than q75.
- **Overall: NOT SHOWN.** On real Sonnet answers, the readout at default params is not shown to beat q75 at
  ranking partial sides. It is a different operating point: it finds 2-3 times as many partial sides, and pays
  for them with false alarms. In Columbus it ranks all absent sides measurably worse than q75 under the
  registered rule, but not under `<=` (see the sensitivity below).

### Tie-rule sensitivity (unregistered; no effect on the verdict)

The same run with the readout calling a tie absent (`ratio <= tau + 1e-12`, `--tie-rule inclusive`, files
`*_inclusive`). Q and M do not change.

| test, partial vs present | Laurens: registered `<` | Laurens: `<=` | Columbus: registered `<` | Columbus: `<=` |
|---|---|---|---|---|
| AUC, R | 0.849 | 0.863 | 0.834 | 0.868 |
| AUC, R - Q | +0.045 [-0.048, +0.146] | +0.059 [-0.028, +0.157] | -0.014 [-0.087, +0.064] | +0.020 [-0.046, +0.095] |
| recall, R | 0.610 | 0.683 | 0.786 | 0.843 |
| false alarms on present, R | 0.043 | 0.085 | 0.147 | 0.176 |
| precision, R (bar 0.90) | 0.926 | 0.875 | 0.500 | 0.472 |
| full guard, AUC R - Q | +0.013 [+0.000, +0.032] | +0.011 [-0.000, +0.027] | -0.035 [-0.052, -0.020] | -0.014 [-0.025, -0.004] |
| all absent vs present, AUC R - Q | +0.026 [-0.013, +0.065] | +0.030 [-0.009, +0.072] | **-0.031 [-0.052, -0.010]** | -0.007 [-0.023, +0.010] |
| partial vs present, AUC R - M | -0.052 [-0.114, +0.007] | -0.038 [-0.100, +0.022] | **-0.061 [-0.106, -0.023]** | -0.028 [-0.061, +0.002] |
| city verdict | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |

The choice moves Laurens precision across the 0.90 bar and **flips the Columbus full-side guard**: it fails
under the registered rule and passes under `<=`. **Three secondary Columbus readings also hold only under the
registered rule:** that R ranks all absent sides worse than q75, that M ranks partial sides better than R, and
B2's "R' vs M WORSE". Under `<=` each CI crosses 0. Only against `present_clean` sides does M stay clearly
ahead under both rules (B2: R' - M -0.086 [-0.133, -0.046] registered, -0.051 [-0.086, -0.023] under `<=`). Neither changes a verdict: the guard matters only for a city
that is BETTER, and no city is BETTER under either rule because the AUC clause fails in all four columns.
`<=` is the fairer comparison with Q and M, which already count a tie as absent. With strict `<`, the readout is
one answer level stricter than both baselines on the pile of answers at exactly 0.28. A tau placed between
answer levels would make the question disappear. That belongs in its own pre-registered change, not here.

### Secondary arm M (min view <= 0.28; no effect on the verdict)

| test, partial vs present | Laurens | Columbus |
|---|---|---|
| AUC, M | 0.901 [0.821, 0.960] | 0.895 [0.863, 0.925] |
| AUC, R - M | -0.052 [-0.114, +0.007] | **-0.061 [-0.106, -0.023]** |
| recall / false alarms, M | 0.902 / 0.255 | 0.857 / 0.181 |

The simplest per-view rule ranks partial sides at least as well as the ground readout. In Columbus it ranks them
measurably better under the registered rule; under `<=` the CI just reaches 0 (-0.028 [-0.061, +0.002]). On whole sides the order changes: Laurens R - M +0.024 [+0.000, +0.066], Columbus -0.003
[-0.020, +0.015]. The readout's 10 m minimum interval and 5 m gap merge drop some short absent stretches that the
min rule keeps, so it calls fewer false alarms than M (0.147 against 0.181 in Columbus, 0.043 against 0.255 in
Laurens).

### Where the Columbus false alarms come from (descriptive)

Share of test faces called absent, by tier:

| tier | n | Q | R | M |
|---|---|---|---|---|
| full | 275 | 0.72 | 0.92 | 0.97 |
| partial | 70 | 0.26 | 0.79 | 0.86 |
| present_mixed (inventory 20-50% absent) | 85 | 0.07 | **0.55** | 0.66 |
| present_clean | 290 | 0.00 | 0.03 | 0.04 |

**47 of the readout's 55 false alarms are `present_mixed` sides.** These sides are "present" only by #221's
majority rule, and the inventory itself puts 20-50% of their length as missing sidewalk. On them, 85% of the
readout's interval bins fall on stretches the inventory marks absent (per-bin precision, table below). Against
`present_clean` alone the readout's false-alarm rate is 2.8% (8 of 290), and its precision on partial vs
present_clean is 0.87 (descriptive, not registered). The precision bar was registered against all present faces,
so it stands. But on Columbus it measures the face truth's majority rule as much as the readout.

### Interval agreement with the inventory (Columbus test, descriptive)

Bins both observed by the readout and hit by the inventory. **Per-bin precision** is the share of the readout's
interval bins that the inventory marks absent: the claim "intervals fall where the sidewalk is missing" rests on
it. Specificity is the share of inventory-present bins left outside intervals.

| faces | bins | IoU (interval vs inventory absent) | sensitivity | **per-bin precision** | specificity |
|---|---|---|---|---|---|
| all test | 38,437 | **0.719** | 0.732 | **0.975** (342 of 13,907 interval bins on inventory-present) | 0.983 |
| full | 14,259 | 0.775 | 0.776 | 0.998 | 0.884 (216 present bins) |
| partial | 3,851 | 0.624 | 0.643 | 0.956 | 0.944 |
| present_mixed | 4,919 | 0.496 | 0.543 | 0.851 | 0.944 |
| present_clean | 15,408 | 0.271 | 0.393 (150 absent bins) | **0.465** | 0.996 |

Where the readout reports an interval, it is on a stretch the inventory marks absent 97.5% of the time overall
and 85% on `present_mixed` sides. On `present_clean` sides its few interval bins (127) are mostly on
inventory-present ground, which matches those sides being its real false alarms. It misses about a quarter of
inventory-absent bins, mostly through the 10 m minimum and gaps. (The first version of this paragraph cited
specificity, 0.94 on `present_mixed`, and "387 false bins of 38,437". Both were the wrong statistics for the
claim.)

### Coverage

| test tier | Laurens: observed share of profile, median | Laurens: `unobserved` sides | Columbus: observed share, median | Columbus: `unobserved` sides |
|---|---|---|---|---|
| full | 0.82 | 6 / 60 | 0.45 | 157 / 275 |
| partial | 0.85 | 2 / 41 | **0.28** | **59 / 70** |
| present (Laurens) / present_clean | 0.87 | 1 / 47 | 0.38 | 207 / 290 |
| present_mixed | | | 0.29 | 68 / 85 |

As expected, with 2-3 views per face **the readout's verdict is `unobserved` for 491 of 720 Columbus test
sides** (68%), and for 59 of 70 partial sides. R still calls a side absent from the intervals that the readout
reports before applying the coverage rule. So on Columbus, R mostly means "some view saw at least 10 m of absent
strip", and the readout's own verdict means little at this view density. Laurens, with about 10 views per face,
sees 82-87% of each profile.

Dev (reported, decides nothing): partial vs present AUC Q / R / M = Laurens 0.725 / 0.850 / 0.884, Columbus 0.761 /
0.796 / 0.870; the same pattern as test.

### What this means for #220

- **The readout at default params is not shown to beat q75 at ranking partial sides on real teacher answers.**
  Its AUC difference is +0.045 in Laurens and -0.014 in Columbus, and neither CI excludes 0. As a classifier it
  trades precision for recall: partial recall goes from about 0.3 to 0.61-0.79, and false alarms rise to 4-15%.
- **Its intervals are in the right place.** Against the Columbus inventory, 97.5% of its interval bins are on
  inventory-absent ground, and IoU is 0.72. Most of its "false alarms" are sides that are partly missing sidewalk
  by the inventory's own account. For PS, which places NoSidewalk labels along stretches rather than per face,
  the interval output is the useful one, and face-level truth undersells it.
- **At 2-3 views per side the readout cannot cover a side.** Columbus profiles are 28-45% observed, and two thirds
  of sides fall under `min_observed_fraction`. A fair test of the readout's verdict needs denser views (Laurens
  density or more), not a re-tune here.
- **Min-view is a strong, simple baseline** for "does this side lack sidewalk anywhere". Any future readout
  claim should beat it as well as q75.
- **tau sits on an answer level.** About 4-5% of observed bins are exact ties, and the tie rule alone moves
  Laurens precision by 0.05 and flips a Columbus gate. A future evaluation should place its thresholds between
  answer levels, or pre-register one tie rule for every arm.

### Caveats

- Truth is face-level for the verdict (Laurens: expert labels, where a face with no label counts as present;
  Columbus: the inventory's majority rule per side). Columbus per-bin truth samples the inventory join at bin
  centres. That is #221's rule, not a field survey, and the inventory has no survey date.
- Footprints use flat ground, a fixed 2.6 m camera height and no pose. A view's footprint is its full frustum out
  to 25 m, whether or not parked cars or vegetation block the ground.
- The grid is centred on the bounding box of the street and its panos, not of the street alone as section 1 says.
  That only enlarges the grid.
- Columbus's sample over-represents discordant and mixed streets (PR 231's design). The numbers are unweighted.
- Laurens test has 41 partial and 47 present faces, so its CIs are wide.
- The readout's `unobserved` sides can still carry intervals: `side_intervals` computes intervals before the
  coverage verdict. This is by design, and arm R counts them as registered. A production consumer should decide
  whether an `unobserved` side's intervals are acted on.

### Superseded numbers (first run, 2026-12-12, readout at 58a3006, tie decided by Windows rounding)

| test, partial vs present | Laurens | Columbus |
|---|---|---|
| AUC R - Q | +0.070 [-0.011, +0.160] | +0.011 [-0.061, +0.084] |
| recall R / precision R | 0.659 / 0.900 | 0.800 / 0.491 |
| full guard, AUC R - Q | +0.012 [+0.000, +0.028] | -0.018 [-0.030, -0.006] |
| AUC R - M | -0.027 [-0.078, +0.029] | -0.037 [-0.071, -0.007] |
| verdict | INCONCLUSIVE | INCONCLUSIVE |

The verdicts are the same. "Precision exactly at the bar (0.900)" and "the guard fails by 0.0001" were
artefacts of rounding.

### Files and replication

`docs/overnight/data/nosidewalk_side_intervals_eval/metrics.json` (`tie_rule`, `side_intervals_sha256`,
`cities.<city>.inputs`, `.gates`, `.tie_diagnostics`, `.test.<set>.point`, `.ci95`, `.coverage`,
`.interval_agreement`, `.verdict`, `overall`) and `face_readout.csv` (one row per face: truth, tier, q75, min
view, readout verdict, interval count, observed / absent metres, full precision). The `*_inclusive` files are the
sensitivity run. The CSV has no per-view or per-label rows and no imagery.

The usage line in the script's docstring re-runs both cities (about 10 minutes on a Mac). Two inputs are not in
git:

- **PR 231's answers and faces:** `git archive 48bf12f docs/overnight/data/nosidewalk_claude_rural`.
- **Columbus's gitignored caches** from #221's `220-nosidewalk-phase0` worktree (commit 42cca71):
  - `census_cache/ps/columbus-oh/streets.geojson.gz`, sha256 `3e2bd199…875b`, recorded in `metrics.json`;
  - the inventory pages, each checked against `fetch_meta.json`, whose sha256 `metrics.json` also records.

  Both are archived, with a per-file manifest, as `/gscratch/makelab/jonf/archives/ns220_columbus_inputs_2026-12-21.tar`
  on klone.

## Amendment B1: Jon's blind stretch review (2026-12-12, after section 2, before any card is built)

**Why.** Section 2 found that 48 of the readout's 58 false alarms on Columbus test sides are `present_mixed`
sides, and that its intervals there fall where the inventory says absent. Are those stretches real missing
sidewalk, so that the side-level truth undersells the readout, or are they real false alarms? Jon rates blind
gallery cards to decide. Zero spend: no API call, no remote host. Card imagery stays out of git (it is built
in the session scratchpad), and only this amendment, the builder script and, later, aggregate results are
committed.

### Card groups (all Columbus test sides)

| group | sides | stretch shown |
|---|---|---|
| **D1** | all 48 `present_mixed` sides with >= 1 readout interval | the readout's interval |
| **D2** | all 10 `present_clean` sides with >= 1 readout interval | the readout's interval |
| **C1** (positive control) | 20 of the 56 `partial` sides with >= 1 interval, drawn at random | the readout's interval |
| **C2** (negative control) | 20 `present_clean` sides with no interval and >= 50% of the profile observed, drawn at random | a control stretch |

- **Intervals** are the default readout's, exactly as in section 2: the same code, re-run, with the per-face
  verdict and interval count checked against `face_readout.csv`. If a side has several intervals, the longest is
  shown (ties go to the smallest s0).
- **Control stretch (C2):** its length is drawn from D1's interval lengths (one draw with replacement per C2
  card). Its start is drawn uniformly among the positions in that side's profile where the stretch is fully
  observed. If no position is fully observed, the start is drawn among the positions with the largest observed
  share.
- **Randomness:** one `random.Random(20261212)`, used in this order: the C1 draw (`sample` over sorted face ids),
  the C2 draw (the same way), the C2 lengths and starts (C2 cards in sorted face-id order), then one `shuffle` of
  all 98 cards. Card ids `c001`, `c002`, ... follow the shuffled order.

### What a card shows, and what it must not

- A side label from the side's outward normal at the stretch midpoint, rounded to the nearest of north, east,
  south and west ("north side").
- The street length, the stretch's s0/s1 and its length in metres.
- The side's own views, all 2-3, in order along the street. Each view's image is downscaled to 640 px wide,
  JPEG quality 80. A view is **marked as overlapping** the stretch when any of its footprint samples falls in
  that side's 3-10 m strip with s between s0 and s1.
- A schematic in local metres: the street polyline, the stretch drawn on the side at d = 6.5 m, and each view's
  pano position and view heading. No map tiles.
- **Never on a card:** the group, any model score, the readout verdict, the inventory value, a pano id or a PS
  street id. These go only in `cards_key.json`, kept apart from `cards.json`.

### Question and answers

"Along the highlighted stretch, on the marked side of the street, is there a sidewalk?" The answers are
**present along all of it / missing along part / missing along all / can't tell**, with an optional note.

### Primary quantity and decision rule

- **Missing share** of a group: the share of its cards rated *missing along part* or *missing along all*,
  excluding *can't tell*. The 95% CI is Wilson's score interval. It is reported for D1 (primary), D2, C1 and
  C2.
- **D1 lower bound > 0.5:** the D1 sides count as correct detections. As a secondary result, the readout's and
  q75's precision on partial vs present (test) are re-scored with every reviewed side that Jon rates missing (in D1
  or D2) counted as a true detection rather than a false alarm.
- **D1 upper bound < 0.5:** they are real false alarms, and section 2 stands as read.
- Otherwise **inconclusive**.
- **Calibration check** on the point estimates: if C1's missing share is under 0.7 or C2's is over 0.3, the
  review is flagged as **unreliable**, and the D1 reading is reported with that flag.

Builder: `scripts/nosidewalk_side_intervals_cards.py` (it writes `cards.json`, `cards_key.json` and `img/`
outside the repo).

### B1 build notes (written after the cards were built, before any rating)

- **98 cards built, none dropped:** D1 48, D2 10, C1 20, C2 20. Pools were D1 48, D2 10, C1 56, C2 82. Every side
  re-ran to the same verdict and interval count as `face_readout.csv`. 87 cards have 3 views and 11 have 2.
- **C2 controls:** 3 of the 20 sides had no fully observed position for their drawn length. Their stretches are
  at the largest observed share available, 0.97, 0.91 and 0.90, as registered.
- **Card c035 (D2): none of the side's own views overlaps its stretch.** Its interval comes from the
  *opposite* side's view of a pano that stands 9.3 m off the centreline, on this side. Looking across the street,
  that view's frustum covers the strip between the pano and the centreline, which is this side's 3-10 m strip, and
  its "no sidewalk" answer (about the far side) lands there. This is an artifact of the eval's footprint design:
  one scalar answer is painted over the view's whole frustum, including near ground on the camera's own side. It
  is not a bug in `side_intervals.py`. 179 of the 1,477 Columbus panos (12%) are more than 3 m off the centreline,
  and 59 are more than 5 m off, so some of section 2's intervals (false alarms and hits alike) may have the same
  cause. The card is kept, as registered, and Jon's rating of it is read with this note.

### Exploratory, not registered: PS crowd labels inside the card stretches

This is an independent count, made by the coordinating session from cached PS Columbus labels
(`scratchpad/ns_check/crowd_in_stretches.json`, not committed). It has no per-label rows here and does not bear on
any verdict. Crowd NoSidewalk labels fall inside the shown stretch on:

| group | cards with a label in the stretch |
|---|---|
| D1 | 41 of 48 |
| D2 | 5 of 10 |
| C1 | 19 of 20 |
| C2 | 0 of 20 |

181 of those 184 labels are unvalidated. This points the same way as the inventory's per-bin agreement, but
crowd labels are not truth. Jon's blind ratings are the registered test.

**Note added 2026-12-21 (PR 234 review).** The crowd-label table above comes from a scratchpad file that was
never committed, so it cannot be reproduced from the repo. It is exploratory. The cards were built at 41099c1,
from that run's readout. Section 2's re-run flags 47 `present_mixed` and 8 `present_clean` test sides, against
48 and 10 then. The new sets are subsets of the old: the fix only dropped sides
(`columbus-oh:23225:left` from D1; `columbus-oh:2356:left` and `columbus-oh:33030:left` from D2). So every
side the fixed readout flags was rated, and the B1 re-score uses the subsets for R. For Q, the re-score
uses every rated card. All 6 of q75's `present_mixed` false alarms were in the D1 cards, including
`columbus-oh:23225:left`, which the fix dropped from R's set. So Q stays fully covered, and the comparison is not
biased toward R. Jon rated the cards on
2026-12-14; the result is with the review page on PR 236 (`docs/data/ns_stretch_220/score.json`).

## Amendment B2: side-clipped footprints (2026-12-12, before any clipped run)

**Why.** Card c035 (B1 build notes) showed that a view of one side can paint the other side's strip. This
happens when its pano stands off the centreline: the frustum covers the near ground between the camera and the
street, and 12% of Columbus panos are more than 3 m off the centreline. That near ground belongs to the side
the view was *not* asked about.

### Arm R' (the only change from R)

Each view's footprint keeps only the samples on the side of the street centreline that the view was asked
about. A sample is kept when the sign of its `d`, from a `RefSegments` holding only the view's **own** street, is
+ for a `left` view and - for a `right` view (`|d| >= 0`, so there is no minimum offset). Everything else is
unchanged from section 2:

- footprints, grids, reference streets and camera height;
- default `SideIntervalParams`;
- the call rule (>= 1 interval or verdict `absent`) and the score (absent fraction);
- faces, split, strata, and the bootstrap (2,000 reps, seed 20261127);
- the baselines Q (q75 <= 0.28) and M (min view <= 0.28), whose numbers do not change.

The clip is done in the eval script; `ground_grid.py` and `side_intervals.py` are untouched. Paired
comparisons resample the same streets for both arms.

### Primary (Columbus, test, partial-absent vs all present)

R' vs R and R' vs M, each with section 2's rule shape. "X" below stands for R or M.

- **BETTER** if all three hold:
  - the AUC(R') - AUC(X) CI lower bound is > 0;
  - the partial-recall R' - X CI lower bound is > 0;
  - R' precision on this set is >= 0.90.
- **WORSE** if the AUC difference's CI upper bound is < 0.
- Otherwise **INCONCLUSIVE**.

Section 2 already found precision on this set far under 0.90 for every flagging arm, mostly because of
`present_mixed` sides. So BETTER is unlikely by construction. The rule is kept as instructed, and the
present_clean analysis below shows what clipping changes.

### Secondary (reported; no effect on the decision)

- **Laurens:** the same comparisons, with the same rule shape.
- **Full-side guard:** on full-absent vs present sides, the AUC(R') - AUC(Q) CI lower bound must be > -0.03, as
  in section 2. R' vs R on that set is reported too.
- **False alarms by present tier (Columbus test):** how many `present_mixed` and `present_clean` sides R' flags,
  against R's 48 and 10.
- **Card c035's side:** R' verdict and intervals.
- **Present_clean only as the negative set (Columbus):** partial vs present_clean and full vs present_clean,
  with AUC, recall, false-alarm rate and precision for Q, R, R' and M, and the paired R' - R and R' - M
  differences with CIs. Section 2 did not register this set; this amendment declares it, as a secondary
  analysis.

### Decision

If R' is BETTER than R in Columbus and not WORSE than R in Laurens, **recommend that footprint feeding for
NoSidewalk clip each view to the side it was asked about.** The recommendation goes to Jon. Otherwise no
recommendation either way, and the numbers are reported as found.

### B2 results

> **Revised 2026-12-21** with section 2's re-run: the readout tie fix, the merged readout, and the bootstrap that
> resamples the whole test split. Gate 2 now reads unclipped footprints, so it can fail in this run too. It
> passes. The decision does not change. The first B2 numbers are in git at 41099c1.

**What ran.** B2 was committed and pushed in
[7c73145](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/commit/7c73145e604f8f2b5b0dd0b7201e28c69ec0c7cf)
at 22:32:13Z on 2026-12-12, before the clip was implemented. The run was `nosidewalk_side_intervals_eval.py
--clip-side`, then `nosidewalk_side_intervals_clip_compare.py`. The geometry gates pass again, and the compare
step reproduces section 2's R and Q numbers and CIs exactly, as a check on the pairing.

**Columbus, test, partial-absent vs all present (primary; 70 / 375):**

| | R | R' (clipped) | M | R' - R | R' - M |
|---|---|---|---|---|---|
| AUC | 0.834 | 0.832 | 0.895 | -0.002 [-0.005, +0.001] | **-0.063 [-0.107, -0.024]** |
| partial recall | 0.786 | 0.786 | 0.857 | 0.000 [0, 0] | -0.071 [-0.136, -0.015] |
| false alarms on present | 0.147 | 0.144 | 0.181 | -0.003 [-0.008, 0.000] | |
| precision (bar 0.90) | 0.500 | 0.505 | 0.469 | +0.005 | |

**Rule:** R' vs R is **INCONCLUSIVE**: the AUC CI crosses 0, the recall difference is exactly 0, and precision is
0.505. R' vs M is **WORSE**: the AUC upper bound is under 0.

**Secondary**

| | Columbus | Laurens |
|---|---|---|
| partial vs present: AUC R / R' / M | 0.834 / 0.832 / 0.895 | 0.849 / 0.850 / 0.901 |
| R' - R AUC | -0.002 [-0.005, +0.001] | +0.001 [0.000, +0.005] |
| R' vs R; R' vs M | INCONCLUSIVE; WORSE | INCONCLUSIVE; INCONCLUSIVE |
| precision R / R' (partial vs present) | 0.500 / 0.505 | 0.926 / 0.962 |
| full-side guard, AUC R' - Q | -0.037 [-0.054, -0.021], **fails** | +0.013 [0.000, +0.032], passes |
| present sides flagged, R to R' | present_mixed 47 to 47, present_clean 8 to 7 | 2 to 1 |
| `unobserved` sides, R to R' | 491 to 492 | 9 to 9 |
| observed share of profile, median, R to R' | 0.393 to 0.392 | 0.849 to 0.849 |

Card c035's side: R reported 1 interval and flagged it. **R' reports none and does not flag it** (verdict
`unobserved` under both). The clip removes exactly the artifact it was aimed at, a `present_clean` alarm in
Columbus. In Laurens it removes 1 present-side alarm.

**No other binary call changes:** recall on absent sides is identical on every set, and so is every other
present-side flag. The continuous outputs do move a little on other sides, though. In Columbus one more side
falls under `min_observed_fraction` (491 to 492; c035 was `unobserved` under both, so it is another side).
Absent fractions shift on some sides too, which moves the AUCs by up to 0.002. (The first version said "nothing
else changes"; that held for the calls, not for these continuous values.)

**Present_clean as the only negatives (Columbus, declared in B2):**

| test | AUC Q | AUC R | AUC R' | AUC M | R' - R | R' - M | precision R / R' / M | false alarms R / R' / M |
|---|---|---|---|---|---|---|---|---|
| partial vs present_clean (70 / 290) | 0.890 | 0.883 | 0.882 | **0.968** | -0.000 [-0.003, +0.002] | **-0.086 [-0.133, -0.046]** | 0.873 / 0.887 / 0.833 | 0.028 / 0.024 / 0.041 |
| full vs present_clean (275 / 290) | 0.987 | 0.959 | 0.957 | 0.986 | -0.001 [-0.005, +0.001] | -0.029 [-0.044, -0.015] | 0.969 / 0.973 / 0.957 | |

Against clean present sides, the readout's operating point looks good: false alarms 2-3%, precision 0.87-0.89 on
partial sides. But min view ranks partial sides clearly better (AUC 0.968 against 0.882), at a similar false-alarm
rate.

**Tie-rule sensitivity** (unregistered; `clip_compare_inclusive.json`, both arms with `<=`). R' vs R is
INCONCLUSIVE in both cities, R' vs M is INCONCLUSIVE in both (Columbus R' - M -0.028 [-0.062, +0.001]), and the
Columbus full guard passes. So B2's "R' vs M WORSE" in Columbus, like section 2's guard, depends on the tie rule.
The decision does not.

### B2 decision

R' is not BETTER than R in Columbus (INCONCLUSIVE), so the registered rule makes **no recommendation**. Side
clipping is correct in principle. It removes c035's artifact at no cost in recall. But at the 2-3 views per side
here it changes 1 flagged side per city, and it does not change any conclusion of section 2. The larger finding
stands: **min view ranks partial sides at least as well as either readout arm**. It is significantly better in
Columbus under the registered rule, and against present_clean sides under either tie rule.

Files: `metrics_clip.json`, `face_readout_clip.csv` (per face, as in section 2), `clip_compare.json` (all B2
numbers: `cities.<city>.<set>.point` / `.ci95`, `.rule`, `.flag_rate_by_tier`, `card_c035`, `decision`), and the
`*_inclusive` counterparts.

## Amendment B3: the stretch review sheet replaces B1's gallery page (2026-12-13, before the page is opened)

**Why.** B1's cards were shown on a claude.ai artifact page that confused Jon: 141 of its 283 photos did not
show the stretch, photos were shown out of their numbered order, every photo of a side used the side's average
heading, and a red band ran off the frame. `docs/nosidewalk-review-sheet-design.md` sets out the replacement, a
local page built by `scripts/ns_stretch_review.py` on the shared review-sheet module. Jon approved its decisions J1
to J9 as recommended. This amendment records what changes for B1's rule, and what does not. No card has been rated
on the new page, and no B1 score exists.

*Added 2026-12-14, after scoring:* all 98 cards have since been rated on the new page and scored. The result is in
**B1 results** below.

| B1 item | Change |
|---|---|
| Groups, draw, seed, stretches, card ids and order | **None.** The key is read as built, and pinned by sha256 (`e8724bb6...`). The builder's new `--key-only` mode reproduces it byte for byte. |
| Photos | **Replaced.** Each photo comes from a store pano near an aim point on the stretch and is aimed at it, not only at the side's own 2-3 views. There are 2 to 5 aim points per card, at d = 6.5 m, under the closest-pairs camera rule with the model-pano preference (design section 3). The overlap flag, the context photos and the strip overlay are dropped. Each end of the stretch is marked by a gate: a line across the side, a post and a letter, clipped in 3D (design section 4). |
| Schematic, question | The schematic is zoomed to the stretch, turned so the rated side is at the top with A on the left, and labelled with each photo's sight line. The question is reworded with the same meaning: "Between line A and line B, is there a sidewalk along this side of the street?" |
| Answers | The same four stored values (`present`, `missing_part`, `missing_all`, `cant_tell`). They get new labels and **rubric v1** (below), with its yardstick and its 2 m ignored beside each gate. |
| Missing share, Wilson interval, the 0.5 rule, calibration at 0.7 and 0.3, the precision re-score | **None.** `score` computes them as registered. |
| Added, descriptive (no effect on the reading) | The can't-tell count per group. Shares without flagged cards (`photo_missing`, `gate_missing`, `gate_far`, and `padded_photo`: added with the padding commit, 77377b9, on 2026-12-14, before the 98 cards were rated). Shares without the cards seen before. |

**Rubric v1** (its text and sha256, `77bba991f1e7...`, are in `RUBRIC` in the script, in `build.json` and in every export).
The hashed text, verbatim (this block replaced a paraphrase on 2026-12-13, after review 1 of PR 236; the rubric
itself did not change). A worn dirt path is "not a sidewalk" by #220's decision, and B1 set no minimum for "part":

```text
Rubric v1 (NoSidewalk stretch review, #220)
Question: between line A and line B, is there a sidewalk along this side of the street?
- A sidewalk is a paved walkway beside the street for people on foot. A shared-use path there counts.
- Not a sidewalk: grass, a worn dirt path, a paved shoulder, a bike lane, a parking lot, a driveway alone, a walk that only leads to a door. A driveway or curb ramp crossing a sidewalk does not break it.
- Short pieces are ignored: a break in the sidewalk, or a bit of sidewalk, shorter than the card's yardstick, and anything within 2 m of a gate. The yardstick, printed in the card's header, is 5 m (about a car length), or a third of the stretch, to the metre, if that is less.
- Then: only sidewalk is left: 1. Only missing ground is left: 3. Both are left, or nothing is (every piece was short): 2. So exactly one of 1, 2 and 3 fits any stretch.
- Can't tell, after looking around: the ground is hidden for most of the stretch (vehicles, plants, glare, a broken image); a surface may or may not be a sidewalk; or the photos or gates plainly do not fit the map. Say which in the note.
```

**Ratings made on the artifact page are discarded (J4).** All 98 cards are re-rated in B1's order. The cards
Jon had already opened are recorded in `build.json` as `seen_before`: **c001 and c002**. That list is the
implementing session's assumption, since Jon saw only the first few cards. Replace it with his own list if it
differs, by re-running `plan --seen-before`. `score` reports the shares with and without these cards.

*Added 2026-12-14:* Jon confirmed that he rated very little on the artifact page, so the list stands as c001 and
c002. The ratings he had started on the first new page (before the truncated store files were found, below) were
made on photos that are now replaced, and are not in the score.

**Practice first (J6).** Six stretches come from dev-split sides, which are never in B1:
`nosidewalk_side_intervals_cards.py --practice`, seed 20261213, three D1-pool sides, one D2, one C1 and one C2,
ids `p001`-`p006`. They are built by the same code into their own bundle, and `score` refuses that bundle. Jon
signs off the page and the 12 m gate limit there before the 98 cards are opened.

**Plan counts** (`docs/data/ns_stretch_220/build.json`; no imagery is read): 320 photos, and every aim point has
one. Cards have 2 / 3 / 4 / 5 photos: 8 / 63 / 20 / 7. The camera is a median 3.2 m from its aim point along
the street (p90 7.7, max 12.8). 239 look-around panoramas are needed, from 212 distinct panos. 97 cards show a
pano the model used. Both gates are drawn on 88 cards, one on 9 and none on 1. 47 cards carry a gate flag (10
`gate_missing`, 39 `gate_far`). The design's feasibility table said 46, and the difference is its other-street
test, which swaps one camera.

**Truncated store files: a new input, `--store-dims` (2026-12-13, after rating had started).** 39 of the 212 panos
above have a 13312 x 6656 store file while Project Sidewalk records them as 16384 x 8192. Such a file is the
top-left 26 x 13 tiles of the pano's 32 x 16 grid: its equator is at row 4096, not 3328, it spans 292.5 degrees,
and its left and right edges do not meet. Every photo cut from one was mis-aimed by up to 67.5 degrees and about
22 degrees low, so its gates floated above the ground. That affected 24 cards. The 15 genuine 13312 x 6656 panos
are whole and were rendered correctly. `plan` now takes a census of the store files' sizes
(`ns_stretch_render.py --census`, recorded by sha256 in `build.json` like the other inputs) and drops any pano
whose file is not its recorded size, or is not in the census. The worker refuses such a file as well. The cards
are re-planned and re-rendered, the page is rebuilt, and rating restarts. The plan counts above are those of the
first plan; `build.json` holds the current ones. B1's rule and the rubric do not change.

**Padded panos (2026-12-14, Jon's decision).** 22 of the 39 were fetched whole from Google Street View by id, and
the census of the store the worker reads lists them at full size. The other 17 are no longer served, and dropping
them left 8 cards with no photo, so such a file is kept as **padded**: the worker places it at (0, 0) of a black
frame of the pano's size, so the photos and the look-around are aimed correctly and the missing imagery shows as
black. `plan` takes a padded pano only after the full ones (each round of the camera rule runs over the full panos
first), never for a photo more than `PADDED_MAX_BLACK` = 25% black, records `source_kind` per pano in
`render_jobs.json`, flags each card with a padded photo `padded_photo`, and says in the caption and the notice that
the black is missing imagery. Every other size mismatch is still dropped.

**Plan counts of the scored bundle** (*added 2026-12-14*; the committed `docs/data/ns_stretch_220/build.json`,
planned at 77377b9 with the census and the padding): 320 aim points and 319 photos (one aim point has none). Cards
have 2 / 3 / 4 / 5 photos: 9 / 62 / 20 / 7. 235 look-around panoramas, from 209 distinct panos; 95 cards show a
pano the model used. Both gates are drawn on 84 cards, one on 13 and none on 1. 24 photos on 8 cards are padded.
55 cards carry a flag: 1 `photo_missing`, 14 `gate_missing`, 41 `gate_far`, 8 `padded_photo` (a card can carry
several); 52 carry one of the three flags registered first. The census of this plan is pinned in the script
since closing check C2 of PR 236; `build.json` was written before that pin and records it as `"pinned": false`.

## B1 results (2026-12-14, rated on the B3 sheet)

**What ran.** Jon rated all 98 cards blind, once, on the page built from the plan above (rubric v1), in B1's order.
`score` was run at 77377b9 on his export, and its output is committed as `docs/data/ns_stretch_220/score.json`
(it records the export's, `cards.json`'s, the images' and the rubric's sha256). No card was left undecided. Every
number below is read from that file. The missing share excludes can't-tell, as registered; the interval is
Wilson's 95% score interval.

| group | cards | present | missing (part / all) | can't tell | missing share | Wilson 95% |
|---|---|---|---|---|---|---|
| **D1** (primary) | 48 | 0 | 47 (8 / 39) | 1 | **47 / 47 = 1.00** | **0.924 - 1.000** |
| D2 | 10 | 3 | 6 (1 / 5) | 1 | 6 / 9 = 0.67 | 0.354 - 0.879 |
| C1 (positive control) | 20 | 0 | 20 (1 / 19) | 0 | 20 / 20 = 1.00 | 0.839 - 1.000 |
| C2 (negative control) | 20 | 20 | 0 | 0 | 0 / 20 = 0.00 | 0.000 - 0.161 |

**Calibration passes:** C1's missing share is 1.00 (needs >= 0.7) and C2's is 0.00 (needs <= 0.3), so the review is
not flagged unreliable.

**Reading (registered rule): D1's lower bound, 0.924, is above 0.5, so the D1 sides count as correct detections.**
The `present_mixed` sides where the readout reported an interval really do lack a sidewalk along that interval:
the side-level truth, not the readout, was wrong there.

**Precision re-score** (the registered secondary result; Columbus test, partial vs present): every reviewed side
Jon rated missing, in D1 or D2, counts as a true detection.

| arm | flagged | precision (section 2) | false alarms rated missing | precision re-scored |
|---|---|---|---|---|
| R (readout) | 114 | 0.4912 | 53 of 58 | **0.9561** |
| Q (q75 <= 0.28) | 24 | 0.75 | 6 of 6 | **1.00** |

The 5 alarms of R that stay false are D2's 3 rated present and the 2 can't-tell cards (one in D1, one in D2).

**Re-score on the fixed readout (2026-12-21, after PR 234).** The table above read section 2's first readout. PR 234
re-ran it with a deterministic tie rule, and the readout now flags 4 fewer sides (114 to 110). Three are present
sides: `columbus-oh:23225:left` (D1, rated missing in part), and `columbus-oh:2356:left` and
`columbus-oh:33030:left` (D2, both rated present). The fourth is a partial side, `columbus-oh:3500:right`, a true
detection that the fixed readout no longer flags (true detections 56 to 55). Jon's answers do not change, and neither do the group shares or B1's reading. Only the
precision re-score is recomputed. `ns_stretch_review.py rescore` does this from `d1d2_verdicts.json`, his 58 D1/D2
answers extracted from the scored export (sha256 `9e1c2a38...`, as `score.json` records), and writes
`rescore_pr234.json`. On the first readout, the same command reproduces 0.9561 and 1.00 exactly.

| arm, readout | flagged | precision (section 2) | false alarms rated missing | precision re-scored |
|---|---|---|---|---|
| R, registered tie rule | 110 | 0.500 | 52 of 55 | **0.9727** |
| R, `<=` (unregistered sensitivity) | 125 | 0.472 | 53 of 66 (8 never rated) | 0.896 (lower bound) |
| Q (q75 <= 0.28) | 24 | 0.75 | 6 of 6 | **1.00** |

Q's rule in `rescore_precision` now carries PR 234's tie tolerance (`q75 <= 0.28 + 1e-12`, its registered
inclusive rule), so `score` also runs it. That changes nothing here: Q flags 24 sides with or without it, on
either readout.

Under the registered rule, the 3 alarms that stay false are c035 (rated present) and the two can't-tell cards
(c017, c028). Every present side the readout flags was rated. All 6 of Q's were rated too, including
`columbus-oh:23225:left`, which R no longer flags, so Q is re-scored on every rated card. The full bundle with
Jon's export is archived on klone as `/gscratch/makelab/jonf/archives/ns_stretch_220_bundle_2026-12-21.tar`
(sha256 `2468e098...45f4`; 642 files, with a per-file manifest; its own SHA256SUMS checked 641 of 641).

**Descriptive (no effect on the reading).**

- Can't tell: 1 in D1, 1 in D2, none in C1 or C2.
- Without flagged cards (the four flags of B3's row; 55 cards left out): D1 21 / 21 missing (Wilson 0.845 -
  1.000), D2 2 / 4, C1 8 / 8, C2 0 / 10. Under the three flags registered first, 52 cards would be left out.
- Without the cards seen before (c001, c002): D1 46 / 46 (0.923 - 1.000), D2 6 / 9, C1 19 / 19, C2 0 / 20.

**Caveats.** One rater. The answers are about the stretch the readout picked, so they say the readout's intervals
are right, not that it finds every missing stretch (recall is section 2's). D2 has only 9 decided cards, and its
interval is wide.
