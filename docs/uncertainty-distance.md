# Range-aware clustering distance for point-type labels (#215)

Issue [#215](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/215). Code:
`uncertainty_distance.py` (repo root, numpy and stdlib only), `scripts/unc_distance_study.py`,
`eval_ps_clustering.unc_partition`. Outputs: `runs/_pooled/unc_distance/`. Plan by Fable 5.2,
two adversarial reviews by Opus 5.5, implementation by Claude Opus 5.5 (`claude-opus-5-5`).

**Status: Phase 1a done (fit frozen 2026-12-09).** Section 2 is the pre-registration. It was
committed and pushed as `88c606a` before the fit ran and before any new arm was run on any
real label. Since then it has changed only by dated additions after reviews 1 and 2 of PR
217 (2026-12-09): a disclosure in 2.6 (its last clause updated after review 2) and a pointer
in 2.3 to the open decisions in 3.1. Every original sentence still stands. Section 3 is the
fit, run from `27ceb8e` (a crash fix in the script's bookkeeping, no procedure change) and
re-run unchanged from `8aa2d98`. Section 4 (scores and verdict) waits for
Phase 1b, which starts only after Jon has checked this pre-registration and the frozen
constants. Any change to section 2 after the fit is a dated amendment, labelled post hoc.

## 1. Question

Project Sidewalk clusters CurbRamp labels with complete linkage over the haversine distance,
cut at 7.5 m (SidewalkWebpage `scripts/label_clustering.py`). A label's stored position comes
from a flat raycast along its pixel's bearing, so its error lies mostly **along** the ray and
grows with range. Richmond's AI labels fragment: one ramp seen from several panos becomes
several clusters (`docs/ps-clustering-eval.md`). Does a distance that stretches the tolerance
along far labels' rays, fitted on other cities, cut that fragmentation by half without losing
coverage, splitting dual ramps, or changing human-only cities' cluster counts?

## 2. Pre-registration (written 2026-12-09, before the fit and before any score)

### 2.1 The distance

Per label, from what the server holds:

- `bearing = (camera_heading − 180 + 360·pano_x/pano_width) mod 360`
- `depression = 180·pano_y/pano_height − 90`
- `r = h0 / tan(depression)`, the flat range, with `h0 = 2.341219672825709` m (the server's
  camera height)
- `J = (r² + h0²) / h0`, the exact sensitivity of the flat raycast to a pitch error
- `Σ = σ_iso²·I + (J·σθ)²·u·uᵀ`, with `u = (sin bearing, cos bearing)` and
  `σ_iso = T/(g·√2)` = 1.747 m for `T` = 7.5 m, `g = √9.21`

For labels `i`, `j` at haversine distance `hav` (the `haversine` package's formula and its
6371.0088 km radius) with unit offset direction `Δ̂` in a local east/north plane:

`d_eq = hav · sqrt( 2σ_iso² · Δ̂ᵀ(Σi + Σj)⁻¹Δ̂ )`

- `d_eq ≤ hav` always; `d_eq = hav` when `σθ = 0`, or when `Δ̂` is across both rays. No label
  is moved. `linkage(method='complete')` and `fcluster(t=0.0075)` are unchanged.
- **9.21 is only a unit conversion here.** `σ_iso` is the deployed tolerance, not a measured
  sigma, so the cut has no 99% meaning.
- **`σθ` is an effective growth coefficient on stored positions**, one per imagery source. It
  absorbs pitch error, ground slope and the estimator tail's shortfall (up to 3.3 m at 20 m);
  it is not a physical pitch error. Panoramax takes Mapillary's value; human GSV labels take
  the GSV value; any other source (infra3d) keeps the deployed rule.
- **The r² form is provisional.** In planning, `σθ` fitted by range band fell with range in
  every fit city, so along-ray error grows more slowly than r². The form stays, with no term
  linear in r; the fit uses the range band where the stretch decides merges (2.2).

**Kept from the deployed rule.** Same (user, pano): `sys.float_info.max`. A pair more than
15 m apart: `sys.float_info.max` (bounds cluster diameter, keeps blocking exact).

**Fallback: `Σ = σ_iso²·I`** (the deployed rule for that label) when any of these holds:
bearing or depression missing; the source has no fitted value; the label was not placed by the
estimator (offline proxy: created before 2020-11-13); flat range over 20 m (depression under
6.68°, including at or above the horizon). 20 m is where the fit data thin out.

### 2.2 The fit (`scripts/unc_distance_study.py fit`)

**Same-ramp pairs.** `fuse_sites.fuse` is re-run per fit city in the server frame: camera
height `h0`, flat pose, rig mask on, `min_confidence` 0.55 (so lower-confidence detections do
not shape the sites), association cap **12 m**, fusion's chi-square gate and residual check
**off**. Membership then depends only on the cap, the same-pano cannot-link and the nearest
site. One piece of circularity remains: "nearest site" is measured under fusion's own
covariance.

- Each member at or above 0.55 is placed where the server would place it (`ps_placement`, via
  `eval_ps_clustering.synthesize_labels`: its integer pixel, the estimator, rig-masked). Its
  ray is read from that pixel exactly as the module reads it at use time. So the fit and the
  use share coordinates.
- A **pair** is two members of one site (always different panos), both with flat range
  ≤ 20 m. Each pair weighs `2/n` for a site of `n` such members (a site counts `n − 1`).
- **Hold-out:** sites within 50 m of any pano in the city's RampNet benchmark bundle are
  dropped.

**Fit cities.** Richmond contributes nothing.

| source | cities | not used |
|---|---|---|
| Mapillary | Clovis, Morgantown, Annapolis | Laurens: 0 of 150 sites are 50 m from a benchmark pano |
| GSV | Paterson, Gainesville, São Paulo, Bend | Laurens-GSV: 0 of 120 sites |

**Likelihood.** Per pair: `(1 − ε)·N(Δ; 0, Σi + Σj) + ε / (π·(2·cap)²)`, with
`Σ = σ0²·I + (J·σθ)²·u·uᵀ`. `σ0` and `ε` are free per city; `σθ` is shared per source.
Cities weigh equally (each city's NLL divided by its total pair weight). Bounded L-BFGS-B
(`σθ` 0–10°, `σ0` 0.05–10 m, `ε` 1e-4–0.9), best of starts `σθ` = 0.5°, 1.5°, 3.0° (`σ0` 1 m,
`ε` 0.05).

**The frozen value uses far-band pairs only:** the longer of the two flat ranges is 12 m or
more. That is where the along-ray term is large enough to change a merge. Only `σθ` is frozen,
as `SIGMA_THETA_DEG`, rounded to 0.01°, committed in the module before any Richmond or
human-city run. `σ0` and `ε` are reported.

**Reported beside it (never frozen):**

- the site-pooled value (cities weighted by their pairs);
- each city alone; leave-one-city-out;
- the all-range fit (every in-support pair);
- the grid: caps 8, 12, 15 m × gate on (fusion's defaults: χ² 9.21, residual 3.0) and off ×
  background radius `cap` and `2·cap`, each at the far band;
- the plain Gaussian (`ε = 0`) at the primary settings;
- per city and setting: sites used and held out, pairs (far, all), the share of members beyond
  20 m, pair-distance percentiles, the share of pairs over 7.5 m.

**`unc@lo` and `unc@hi`** are the lowest and highest per-source `σθ` over the sensitivity set:
all 12 grid cells (background radius included), each city alone, each leave-one-out fit, and
the all-range fit. The site-pooled and plain-Gaussian values are not in the set.

**Known upward lean.** Wrong pairs are mostly neighbouring ramps 3–9 m away, not a uniform
background, and that pushes the fitted `σθ` up. In the synthetic test
(`tests/test_unc_distance_study.py`) the lean is about +5–7% at 15% wrong pairs (+10% at 25%)
and is pinned between 0 and +15%. It errs toward extra merges, which is the clause 3 risk.

**Phase 2 hold-out, fixed now:** each pooled-table city is scored with its
leave-that-city-out value.

### 2.3 Arms (Phase 1b; `scripts/eval_ps_clustering.py`, per region, same scorer, both frames)

| arm | role | parameters |
|---|---|---|
| `unc` | **pre-registered, decides** | frozen `σθ` per source |
| `unc@lo`, `unc@hi` | sensitivity; can only add a qualifier | 2.2 |
| `unc_core` | descriptive (the issue's "tight up close" half) | the mixture's fitted floor in place of `σ_iso`; forecast: fragmentation and human counts rise. **Open:** the fit gives `σ0` per city, and how they combine into one floor per source is not settled; Jon decides before 1b (descriptive, so it cannot change the verdict). *Added 2026-12-09: the options are in section 3.1.* |
| `unc_iso` | descriptive: does direction matter, or only range | each label's variance made isotropic (cut first) |

- Label set: live, the labels the server clustered, baseline `deployed`; offline, the
  synthesized labels, baseline `ps @ 7.5 m`.
- The partition uses only server-held fields, so it is identical in both frame runs; the
  report checks this.
- **Sanity gate before any result is read:** `unc` with `σθ = 0` reproduces `ps @ 7.5 m`
  cluster for cluster on the Richmond pull.
- New report rows: the share of merged pairs where the 15 m cap binds; merges that involve a
  label the raycast cannot place; the share of labels on the fallback, by reason.
- Runs: Richmond from the cached 2026-09-21 pull, at 2.6 m and at 2.341219672825709 m.
  Existing rows in both committed reports must not change (checked with `git diff`).

### 2.4 Human-only check (Phase 1b; six GSV cities with zero AI CurbRamp labels)

Seattle, Teaneck, Burnaby, Oradell, Columbus, Newberg.

1. One GET each of `rawLabels` and `labelClusters` (`labelType=CurbRamp&filetype=csv`) per
   city, at least 3 s apart, generic client name. Record url, fetch time, sha256, row count.
2. Keep the labels the served clusters list. Build `city:label_id` and assert it unique; every
   merge passes `validate=`.
3. Re-run the deployed rule with `epc.ps_partition` at 7.5 m per region. A city enters
   clause 4 only if at least 0.95 of served clusters are reproduced exactly.
4. Run `unc` on the same labels.
5. Report per city: count against the offline deployed-rule count (the clause), against the
   served count, the share of deployed-rule clusters reproduced exactly (churn), merges,
   splits, and the fallback share.

Descriptive columns: **stress** (Mapillary `σθ` on the human GSV labels); **post-cutoff only**
(labels created on or after 2020-11-13 re-clustered alone); **date-proxy error** (the share of
pre-cutoff labels that sit on the estimator anyway; they get the fallback, which biases
clause 4 toward passing). If `unc` changes fewer than 1% of clusters in every gated city,
clause 4 reads **"passed, barely exercised"**.

### 2.5 Adoption bar and verdict

Verbatim from #215:

> Adopt only if all of these hold. Otherwise report which one failed.
> 1. Richmond CurbRamp fragmentation falls by at least 50% against the deployed rule.
> 2. Dual-ramp separation does not fall.
> 3. Coverage does not fall by more than 0.5 points.
> 4. Cluster counts in human-only cities stay within 5% of the deployed rule.

Readings, in exact integer arithmetic:

| clause | test |
|---|---|
| 1 | Fragmentation is `frag5_with_extra / covered`. Pass if `2·extra_new·covered_dep ≤ extra_dep·covered_new`. **Plan addition, not in the issue's bar:** the 3 m figure must not rise. |
| 2 | `dual_both_new ≥ dual_both_dep`. Every pair that changes is listed. |
| 3 | `200·(covered_dep − covered_new) ≤ pool` |
| 4 | Every city that passes the reproduction gate: `|count_new − count_dep| · 20 ≤ count_dep`, against the offline deployed-rule count on the same labels |
| frames | Clauses 1–3 must pass in both frames. A split reads **NOT ESTABLISHED (frame-dependent)**. |
| baseline | `deployed` as served (identical to `ps_repro` on Richmond) |

Richmond baselines (2026-09-21 pull, scorer 106.4):

| | server frame (2.341 m) | labeler frame (2.6 m) |
|---|---|---|
| `deployed` coverage | 242/260 | 232/253 |
| clause 3 allows | 1 ramp lost | 1 ramp lost |
| `deployed` fragmentation at 5 m | 115/242 | 109/232 |
| clause 1 allows, at unchanged coverage | at most 57 | at most 54 |
| `deployed` dual pairs kept | 25/32 | 23/30 |
| `fusion`, for reference (coverage, fragmentation, dual) | 236/260, 39/236, 26 | 230/253, 36/230, 24 |
| `ps @ 12.5 m`, for reference | 235/260, 59/235, 25 | 222/253, 65/222, 22 |

**Verdict rule.**

- Only `unc` decides. "Bar met" needs clauses 1–3 in both frames and clause 4 in every gated
  city.
- **Scope of a pass:** an adoption candidate for **Mapillary** labels only. Richmond tests the
  Mapillary value on AI labels; the human cities test the GSV value on human labels. For GSV a
  pass shows only that human-label counts are safe; GSV benefit waits for Phase 2.
- If `unc@lo` or `unc@hi` gives a different outcome on any clause, the verdict adds
  **"parameter-sensitive"** and names the clause. Descriptive arms never decide.
- **If it fails,** the report gives each clause, frame and arm with its margin and which
  failed; the ramps that lost their cluster and the dual pairs that changed; human-city churn
  split into merges and splits; the `fusion`, `fusion_server` and `ps @ 12.5 m` rows beside it;
  and the recommendation: no server change, and
  [SidewalkWebpage#5887](https://github.com/ProjectSidewalk/SidewalkWebpage/issues/5887) stays
  parked.

**Forecasts (the planner's, written before any run):** `unc` most likely fails clause 1 or
clause 3 on Richmond (the bar allows one lost ramp per frame, and neither `fusion` nor an
isotropic 12.5 m cut meets it); clause 4 passes with a few percent fewer clusters.

### 2.6 Limits, stated in advance

- **"Same ramp" is borrowed from fusion's sites.** There is no distance-independent truth to
  fit on. The mixture and the cap grid bound the damage; they do not remove it.
- **The r² form over-predicts growth.** The far-band fit corrects it where it matters; under
  12 m the model then stretches less than the data would allow.
- **Human GSV labels use a value fitted on AI detections.** There is no same-object truth for
  human labels.
- **GSV cities disagree** (in planning about 1.2° for Bend and São Paulo against 1.5–2.0° for
  Paterson and Gainesville, in the labeler frame). One GSV value is a compromise; `unc@lo` and
  `unc@hi` span the city-to-city spread.
- **Complete linkage is not monotone.** "Never tighter" does not guarantee "only merges".
- **Labels beyond 20 m are untested either way.** They keep the deployed rule.
- **What was seen before this was written:** planning fits on the seven fit cities in the
  labeler frame (indicative `σθ`, mixture, cap 12, far band: Clovis 1.96°, Morgantown 1.74°,
  Annapolis 2.09°, Paterson 1.61°, Bend 1.20°, Gainesville 1.96°, São Paulo 1.17°), and
  Richmond's held-out residuals (no ground truth). They shaped the form. Nothing was scored
  against ground truth, and the new distance was run on no real labels. The implementer ran
  one plumbing check (pair counts only, no fit) on Clovis and Bend before this commit.
- **Added 2026-12-09, after review 1 of PR 217 (disclosure, nothing changed):** after this
  section was pushed (`88c606a`), the fit crashed on its first city, before any fusion. With
  the one-line fix applied but not yet committed, one complete fit was run into a scratch
  directory (`git_head` `88c606a`, `git_clean: false`). The fix was then committed as
  `27ceb8e` and the fit re-run from the clean checkout. The two outputs
  are equal in every fitted value, and the only code difference is that bookkeeping line.
  *Updated 2026-12-09, after review 2:* the committed `fit.json` is a third run, from
  `8aa2d98`, made only to record relative input paths; its fitted values are identical again
  (section 3).

### 2.7 Provisional decisions (the plan's recommendations, taken unless Jon says otherwise)

1. Primary arm: the deployed tolerance plus the measured along-ray growth.
2. The "stay apart up close" half is dropped as a decision arm; `unc_core` is descriptive.
3. Labels beyond 20 m keep the deployed rule (not a clamp at the 20 m value).
4. Verdict per source: a Phase 1 pass is a Mapillary candidate only.
5. The bar readings in 2.5, including "the 3 m figure must not rise".
6. The bar as written, knowing `fusion` fails clause 3 and a 12.5 m cut misses clause 1.
7. Leave-Richmond-out now, leave-one-city-out in Phase 2.
8. Human pulls: commit slim gzip snapshots (about 7 MB), since the servers re-cluster nightly.
9. Jon checks this pre-registration and the frozen constants between Phase 1a and 1b.
10. Phase 2: the 9-city pooled table, Vancouver count-only, NoCurbRamp counts.
11. If it passes: a SidewalkWebpage issue for the payload fields, and a side-by-side run under
    a clustering version
    ([SidewalkWebpage#5055](https://github.com/ProjectSidewalk/SidewalkWebpage/issues/5055)).
12. The r² form, fitted on the far band, with no term linear in r.

Also provisional: cap 12 m, gate off, background radius `2·cap`; city-equal weighting; the
20 m support limit; the date proxy for depth-placed rows.

### 2.8 Deviation from the plan, made before the fit

The plan's synthetic test said that with a 12 m cap and 15% uniform wrong pairs "the plain
Gaussian estimate is off by more than 25%". On synthetic pairs from the model (server frame,
ranges 4–20 m, 20,000 pairs, four seeds) the plain Gaussian's `σθ` is off by 6–10%, not 25%;
what it gets wrong is the floor (`σ0` 3.2–3.3 m against a true 0.4 m). The planning finding
that a plain Gaussian collapses `σθ` to 0 came from real pairs at a 15 m cap, where wrong pairs
are neighbouring ramps, not a uniform background. The test therefore asserts that the plain
Gaussian's `σ0` is off by more than 25% and that its `σθ` is further from the truth than the
mixture's. The mixture assertions are as planned. No fitted value or rule depends on this.

## 3. The fit (Phase 1a, commit 3)

Run 2026-12-09 from `27ceb8e` (clean checkout), exactly as pre-registered (an earlier,
identical run is disclosed in 2.6). Re-run the same day from `8aa2d98`, after review 1, only
so that `fit.json` records input paths relative to `--runs-root` / `--benchmark-root`
instead of local absolute paths. Every fitted value, every input sha256 and every earlier
setting is identical; only `git_head`, the timestamp and those paths differ, and `settings`
gained one key (`paths_relative_to`). Every fit converged, but in four gate-on GSV cells
(cap 8 and 12 at background `2·cap`, cap 15 at both) Paterson's or São Paulo's `ε` sits on its
lower bound (1e-4); one of them, cap 15 / gate on / `2·cap`, sets GSV's `unc@lo`. Numbers
from `runs/_pooled/unc_distance/fit.json`.

> **Frozen:** `SIGMA_THETA_DEG = {'gsv': 1.44, 'mapillary': 1.74}` (Panoramax takes 1.74).
> **`unc@lo` / `unc@hi`:** Mapillary 1.50° (grid: cap 8, gate off, background `cap`) /
> 1.91° (Annapolis alone); GSV 1.24° (grid: cap 15, gate on, background `2·cap`) / 1.68°
> (São Paulo alone).

**Per city, primary settings** (cap 12 m, gate off, far band; `σ0` and `ε` from the joint
fit):

| source | city | sites used | sites held out | far pairs | `σ0` (m) | `ε` | `σθ` alone | `σθ` leave-out |
|---|---|---|---|---|---|---|---|---|
| Mapillary | Clovis | 1,229 | 295 | 11,284 | 0.62 | 0.08 | 1.72° | 1.76° |
| Mapillary | Morgantown | 849 | 447 | 14,505 | 0.40 | 0.16 | 1.53° | 1.84° |
| Mapillary | Annapolis | 2,309 | 607 | 57,364 | 0.43 | 0.11 | 1.91° | 1.61° |
| GSV | Paterson | 5,354 | 581 | 33,201 | 0.63 | 0.08 | 1.31° | 1.51° |
| GSV | Gainesville | 2,858 | 434 | 18,130 | 0.62 | 0.13 | 1.46° | 1.43° |
| GSV | São Paulo | 2,457 | 568 | 21,223 | 1.63 | 0.09 | 1.68° | 1.41° |
| GSV | Bend | 10,997 | 561 | 60,740 | 0.48 | 0.20 | 1.48° | 1.42° |

"Leave-out" is the source's joint fit without that city (the Phase 2 hold-out value).

**Beside the frozen value** (per source, Mapillary / GSV):

| fit | Mapillary | GSV |
|---|---|---|
| **primary (frozen)** | **1.745°** | **1.441°** |
| site-pooled | 1.83° | 1.43° |
| all ranges (not the far band) | 1.89° | 1.53° |
| plain Gaussian (`ε = 0`) | 1.40° | 1.12° |
| grid, gate off, background `2·cap`: cap 8 / 12 / 15 | 1.63° / 1.75° / 1.79° | 1.37° / 1.44° / 1.46° |
| grid, gate on, background `2·cap`: cap 8 / 12 / 15 | 1.63° / 1.75° / 1.80° | 1.25° / 1.24° / 1.24° |
| grid, background `cap` (gate off): cap 8 / 12 / 15 | 1.50° / 1.61° / 1.64° | 1.29° / 1.37° / 1.40° |

**Reading the fit** (descriptive; nothing here changes a frozen value):

- **The far band reads lower than all ranges** (1.74° against 1.89° on Mapillary, 1.44°
  against 1.53° on GSV), as the planning range-band check predicted: along-ray error grows
  more slowly than r².
- **Fusion's gate binds on GSV, not Mapillary.** With the gate on, GSV reads 1.24° at every
  cap (the sites do not change with the cap). Mapillary moves by under 0.01° at background
  `2·cap`, and by up to 0.05° at background `cap` (cap 15: 1.635° to 1.681°). This reproduces
  the planning finding.
- **The narrower background (`cap`) reads 0.06–0.16° lower** than `2·cap` in the gate-off
  cells (and the same on Mapillary with the gate on; GSV gate-on cells barely move).
- **The server frame reorders the GSV cities.** In planning (labeler frame, pure raycast)
  Bend and São Paulo were near 1.2° and Paterson and Gainesville 1.6–2.0°. Here São Paulo is
  highest (1.68°) and Paterson lowest (1.31°). The GSV spread is now 1.31–1.68° alone. The
  Mapillary cities all read lower than in planning (1.53–1.91° against 1.74–2.09°).
- **São Paulo's fitted floor is 1.63 m**, against 0.40–0.63 m elsewhere. Review 1 of PR 217
  showed it is a real optimum (45 starts agree) but not a floor: São Paulo has a heavier
  shoulder of pairs 4–12 m apart (48% of its far-band weight against 30–38% elsewhere), and
  the mixture puts that shoulder in the Gaussian at background `2·cap` (`σ0` 1.24–3.10 m,
  `ε` 0.01–0.09) and in the background at `cap` (`σ0` 0.52–0.79 m, `ε` 0.34–0.41). Its
  "ordinary" `ε` of 0.09 is the same effect. The gate-on cells give 0.69–0.75 m, the best
  reading of its real floor. It does not enter `unc`, whose floor is the deployed tolerance;
  the frozen GSV value is 1.41° without São Paulo against 1.44° with it. It does matter for
  `unc_core` (3.1).
- **Members beyond 20 m:** 0.00–0.05% of in-tier members of fit sites, except Annapolis
  (4.8%). That 4.8% is one detector row: AI labels sit on the detector's rows, and the
  outermost row lands at 19.97–20.05 m depending on pano height, so the 20.000 m limit splits
  it by city (3.1).
- **The plain Gaussian reads 0.3° lower on both sources**, the direction the planning
  real-data fits showed (wrong pairs pull it into the floor), though far from collapsing.

**Indicative reach of `unc`** along the far label's ray, near label at 5 m on the same ray
(across the ray it stays 7.5 m):

| far label's flat range | 5 m | 10 m | 15 m | 20 m |
|---|---|---|---|---|
| Mapillary, 1.74° | 7.7 m | 8.7 m | 11.8 m | 15 m (capped from 17.7 m) |
| GSV, 1.44° | 7.6 m | 8.3 m | 10.7 m | 15 m (capped from 15.2 m) |

### 3.1 Open decisions before Phase 1b (added 2026-12-09, after review 1 of PR 217)

Both are Jon's. Nothing is scored until he picks; the frozen constants and the pre-registered
20 m limit stand unchanged until then. Moving the support limit would be a dated amendment to
section 2 and a refit; the `unc_core` floor needs no refit (it reads the fitted `σ0` values),
only a dated note in 2.3. Either is made before any score.

**1. The 20 m support limit cuts through the outermost detector row.** AI labels sit on the
detector's rows, so their depressions take a few fixed values. The outermost row lands at
19.967 m (Clovis, 3.2% of in-tier members), 19.991 m (Morgantown and the four GSV cities,
4.0–9.0%) or 20.051 m (Annapolis, 4.7%) of flat range, depending on pano height. In
Richmond (input fields only, no clustering), 393 AI labels (4.1%, pano height 5500) sit at
20.001 m and fall back by 1 mm, while 181 (1.9%) sit at 19.967–19.991 m and get the longest
stretch. 2.1 says the fit data thin out at 20 m; in fact they stop there, at this row (no fit site
has an in-tier member past 22.4 m). The far band itself is four rows (13.5, 14.0, 19.0 and
20.0 m).

| option | Mapillary `σθ` | GSV `σθ` | note |
|---|---|---|---|
| (a) keep 20 m, state the split | 1.74° (frozen) | 1.44° (frozen) | the row is in for six fit cities, out for Annapolis and for most Richmond labels on it |
| (b) 20.5 m: the row in everywhere | 1.707° (Annapolis alone 1.83°, which sets `unc@hi` today at 1.91°) | 1.441° (unchanged: the row is already in for every GSV city) | review 1's recommendation |
| (c) 19.5 m: the row out everywhere | 1.772° | 1.396° | drops the far band's outermost cluster |

Numbers for (b) and (c) are the primary fit at that limit. Review 1 ran them at 20.1 m and
19.9 m, and review 2 re-ran them at 20.5 m and 19.5 m with identical results (no fit member
lies between 19.5 and 19.9 m or between 20.1 and 20.5 m). `unc@lo` and `unc@hi` under (b) or
(c) need the full refit.

**2. The `unc_core` floor** (2.3). The fit gives `σ0` per city; the arm needs one per source.

| option | Mapillary | GSV | note |
|---|---|---|---|
| (a) median of the per-city floors at the primary cell | 0.43 m | 0.63 m | review 1's recommendation |
| (b) mean of the same | 0.48 m | 0.84 m | GSV set by São Paulo's 1.63 m, which is not a floor (section 3) |

`unc_core` is descriptive, so this cannot change the verdict.

## 4. Results and verdict (Phase 1b)

Not run.

## 5. Where each number lives

| Number | File and key |
|---|---|
| Frozen `σθ` per source | `uncertainty_distance.SIGMA_THETA_DEG`; `runs/_pooled/unc_distance/fit.json` `frozen_sigma_theta_deg` (a test pins the two) |
| `unc@lo`, `unc@hi` and which fit set each | `fit.json` `unc_lo_deg`, `unc_hi_deg`; `fits.<source>.unc_lo`, `.unc_hi` |
| Primary fit (`σθ`, per-city `σ0` and `ε`, convergence) | `fit.json` `fits.<source>.primary` |
| Site-pooled, city alone, leave-one-out, all-range, plain Gaussian | `fit.json` `fits.<source>.site_pooled`, `.city_alone.<city>`, `.leave_one_out.<city>`, `.all_range`, `.plain_gaussian` |
| Cap × gate × background grid | `fit.json` `fits.<source>.grid.cap<c>_gate<on|off>_bg<1|2>` |
| Sites, pairs, hold-out, share beyond 20 m, pair distances, per city and setting | `fit.json` `cities.<city>.settings.cap<c>_gate<on|off>` |
| Inputs (results and benchmark sha256), fusion params, git HEAD | `fit.json` `cities.<city>`, `settings`, `git_head` |

## 6. Replication

```bash
# Phase 1a: the fit (read-only on runs/ and the benchmark; about 7 minutes on 8 cores).
# fit.json records input paths relative to --runs-root / --benchmark-root, plus each sha256.
python scripts/unc_distance_study.py fit --runs-root runs \
    --benchmark-root ../RampNet/benchmark --out runs/_pooled/unc_distance
pytest tests/test_uncertainty_distance.py tests/test_eval_ps_clustering_unc.py \
    tests/test_unc_distance_study.py
```
