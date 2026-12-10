# Corner pre-rater (issue #185): Stage 0, does the #169 rule need the inventory? Stage 1, can Gemini pre-rate absent corners?

Tool: `scripts/corner_prerater.py` (`gate`, `figures`, `gate --check`; Stage 1 `export`,
`score`), with Stage 1 logic in `scripts/corner_prerater_s1.py` and the paid calls in
`scripts/corner_vlm.py`. Tests: `tests/test_corner_prerater.py`,
`tests/test_corner_prerater_s1.py`. Output: `runs/vancouver/corner_prerater185/gate.json` and
`stage1/`. Figure: `docs/figures/corner-prerater-185/stage0_pfree.png`. Plan:
`corner-prerater-absence-2026-11-15.md` (Claude Fable 5.2, reviewed by Claude Opus 5.5), Stages
0 and 1. The plan file is not in this repo; the frozen rule is checkable against freeze commit
`8292305` (see "What was frozen"). Issues: [#185](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/185),
[#169](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/169).

**Result (2026-11-15): PASS.** If the city inventory were not there to remove corners, the
#169 NoCurbRamp rule would still clear its 0.90 bar in Vancouver: worst case **0.929**, point
estimate **0.981**. Under the plan, the stand-in question is closed for Vancouver. A VLM
standing in for the inventory would add about one point of precision.

**Stage 1 result (2026-11-16): KILL.** Gemini cannot pre-rate absent corners from this prompt.
Every one of the four kill arms catches only 1 of the 6 blind-present units, and the
pre-registered rule needs at least 3. On Jon's final (post-reveal) verdicts it is 1 of 4. Spend:
$27.42 logged; billing matched it when checked, but only the smoke test's billing snapshot is
archived. Stage 1b and Stage 2 do not run. See "Stage 1" below.

## The question and the gate

The #169 rule proposes a NoCurbRamp label at each corner the detector calls absent, unless the
city inventory holds a point there (the `discount` read) or no sidewalk reaches it. On the split
table, the rule makes 3,070 proposals, and the inventory removes 283 corners. In a city without
an inventory those 283 would be proposed too. So the question is what precision the rule would
have with them added back:

    P_free = (3,070 * p + 283 * (1 - v)) / 3,353

- **p** is the rated absence precision of the proposals: gallery 169 (split table), blind
  reads, 96 absent of 97 decided = 0.990, Wilson 95% [0.944, 0.998].
- **v** is the share of inventory-removed corners that show a ramp: gallery 243, the
  fusion-absent corners holding an `Available` point, blind reads, 5 present of 45 decided
  (1 can't tell) = 0.111, Wilson 95% [0.048, 0.235].

**Gate (fixed by the plan before this run):** the worst case, with p at its Wilson lower bound
and v at its Wilson upper bound, must be at least 0.90.

| reading | p | v | P_free | clears 0.90 |
|---|---:|---:|---:|:---:|
| **gate: worst case** | 0.9439 | 0.2350 | **0.9288** | yes |
| point estimates | 0.9897 | 0.1111 | 0.9812 | yes |

The script recomputes every input and refuses to run if one does not round to the plan's
value. The 283 is recounted from `corners_full.jsonl` and must equal both `counts.csv` and the
`reason=inventory` rows of `unlabeled.csv`. The 3,070 is recounted through the sidewalk layer.

![P_free against v](figures/corner-prerater-185/stage0_pfree.png)

*P_free as a function of v. Blue uses p's point estimate, orange its Wilson lower bound, and
grey dashed the lower bound with the 3 can't-tell corners counted as present. The shaded band is
v's Wilson interval and the dot is the gate. Data: `figures/corner-prerater-185/data/stage0_pfree.csv`.*

## How robust the pass is

| reading (not gates; reported for Jon) | P_free | clears 0.90 |
|---|---:|:---:|
| p point estimate, every removed corner a ramp (v = 1) | 0.9062 | yes |
| break-even v at p's lower bound | v = 0.576 | - |
| break-even v at p's point estimate | above 1 (holds at any v) | - |
| the 22 removed corners with no `Available` point at v = 1, the other 261 at v's upper bound | 0.9238 | yes |
| over-merge filter applied (below) | 0.9296 | yes |
| only the 250 removed corners the sidewalk rule would keep | 0.9304 | yes |
| **can't tell counted against the rule in both galleries** (p = 96/100, lower bound 0.902; v = 6/46, upper bound 0.257) | **0.8883** | **no** |

The last row is the one reading that falls under the bar, and it stacks three pessimistic
choices: every can't-tell corner taken as a miss in both galleries, and both interval ends at
once. At the point estimates of that reading (p = 0.960, v = 0.130), P_free is 0.952. The #169
pass itself survived the same can't-tell reading (Wilson lower bound 0.902 against its 0.85
clause). This reading does not change the gate. It does mean the margin is about three
points, not ten.

**Two of the readings change N, not v.** Of the 283, 22 are removed by a class other than
`Available` (RMV, a typed `NA`, expired or other), so v, measured only on `Available` corners,
is extrapolated to them; the table puts them at v = 1. The inventory check runs before the
sidewalk check, so 33 of the 283 have no sidewalk within 10 m and would be dropped anyway. That
makes the plan's 283 conservative.

## The over-merge filter

The plan asks for v with and without the filter: "an `Available` point nearer to a present
neighbour's fused site is reassigned to it". Amendment A1 of `docs/corner-inventory.md` is why:
merged legs move sector bounds, so the detector can find a ramp in one sector while the city's
point for it falls in the next. As implemented, an `Available` point leaves an absent corner
when it lies strictly nearer to a fused site of a present **adjacent** corner (the sectors either
side) than to its own corner point. The corner leaves the removed set when all of its `Available`
points leave and no other excluding class holds it.

- **Judged corners (v): no change.** None of the 35 gallery-243 units behind the 46 corners holds
  a present corner. They are the census of wholly fusion-absent target units, so the filter
  cannot reassign anything there. v is 5/45 with and without it.
- **Split-table pool:** 200 of the 261 removed corners with an `Available` point have a present
  adjacent corner, 16 have at least one point that moves, and **15 leave**. Their keys are in
  `gate.json` (`over_merge_filter.split_pool.leave_keys`). If they are counted at p instead
  of 1 - v, the worst case moves from 0.9288 to 0.9296.

This bears on review finding F2. The judged corners come from wholly absent units, while 200
of the 261 in the split pool sit beside a present corner. The filter moves only 15 of those, so
it does not explain the gap. v remains measured on a population unlike most of the pool, and
that is the main caveat on this result. Because the gate takes v at its upper bound, and the
break-even v is 0.576, the pool would need five times the measured rate to fail.

## Amendments

1. **Which gallery-243 verdicts.** `corner-labels-169`, the branch this one is cut from, carries
   the partial export of 50 units (sha256 `0d36ebb4…`). The plan's figure of 5 of 45 is the
   complete export of 95 units (`30a5008d…`, branch `corner-gallery-243-verdicts`, scored in PR
   [#180](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/pull/180)). As the plan's
   Files section says, the script reads that export by path from the gallery 243 worktree, with
   a sha256 pin.
2. **The filter's undefined terms.** The plan does not define "neighbour", "nearer than what" or
   what happens to a corner with several points. I took adjacent sectors, the corner's own
   corner point, and "all `Available` points and no other excluding class". Any reading gives
   the same v here, because the judged units hold no present corner at all.
3. **Inventory positions.** `corners_full.jsonl` stores each inventory point's record but not its
   position, and `UNITID` is not unique in the city file. The script finds each point by its id
   and full record among the features within the unit window, and refuses unless the match is
   unique. All 261 pool corners, and all 46 judged ones, matched uniquely.
4. **Population of the 283.** The formula applies v to all 283, as written. The 22 corners
   without an `Available` point and the 33 without a sidewalk are reported as sensitivity
   readings, not folded into the gate.

## Replication

Run from the repo root of this worktree, which sits beside `corner169`, `posdetect241` and
`gallery243` under `D:\Git\labeler-wt\` and below `D:\Git\sal-vancouver`. The sidewalk reading
needs shapely ≥ 2, so use the conda env:

```bash
P=/c/Users/jonf/anaconda3/envs/sidewalk-auto-labeler/python.exe
$P scripts/corner_prerater.py gate            # writes runs/vancouver/corner_prerater185/gate.json
$P scripts/corner_prerater.py gate --check    # CHECK OK: ... reproduces (PASS, worst case 0.9288)
$P scripts/corner_prerater.py figures         # docs/figures/corner-prerater-185/
$P -m pytest tests/test_corner_prerater.py tests/test_corner_prerater_s1.py \
    --doctest-modules scripts/corner_prerater.py scripts/corner_prerater_s1.py
```

The tool commit is `82b47cd` on branch `corner-prerater-185`, recorded as `tool_git_sha` in `gate.json`. `--check` ignores only that field
and `built_at`. Inputs, all sha256-pinned in the script (`PINS`) and recorded in `gate.json`:

| input | path (relative to this worktree) | sha256 |
|---|---|---|
| split corner table | `../corner169/runs/vancouver/corner_inventory169_split/corners_full.jsonl` | `b50da32e…` |
| old corner table | `../posdetect241/runs/vancouver/corner_inventory_posdetect241/corners_full.jsonl` | `ec206060…` |
| fused sites | `../../sal-vancouver/runs/vancouver/sites.jsonl` (+ the two posdetect241 runs) | `9d1fc51a…`, `d38c6fa0…`, `df0dec5c…` |
| city inventory | `../../sal-vancouver/runs/vancouver/inventory_oracle/inventory.geojson` | `c4d24979…` |
| gallery 243 items, verdicts | `../gallery243/runs/vancouver/corner_gallery243/` | `bbed3d6d…`, `30a5008d…` |
| gallery 169 split items, verdicts | `runs/vancouver/corner_gallery169_split/` | `e7648a48…`, `da3f0114…` |
| #169 sample, counts, unlabeled | `runs/vancouver/corner_labels169_split/na_discount_sw/` | `14911083…`, `790e379b…`, `b0a73c10…` |
| sidewalk layer | `../corner169/runs/vancouver/corner_labels169/sidewalks/cov_sidewalks.geojson` | `11503ed4…` |

## Where each number lives

| number | where |
|---|---|
| 3,070 proposals, 283 removed (261 with `Available`, 22 without) | `gate.json` `counts`; `na_discount_sw/counts.csv` |
| p = 96/97 = 0.990 [0.944, 0.998] | `gate.json` `p`; `na_discount_sw/score_gallery169.json` |
| v = 5/45 = 0.111 [0.048, 0.235]; 40 / 5 / 1 blind | `gate.json` `v` |
| worst case 0.9288, point 0.9812, PASS | `gate.json` `gate` |
| every sensitivity reading | `gate.json` `readings` |
| break-even v 0.576 / 1.073 | `gate.json` `breakeven_v` |
| can't-tell-against bounds 0.902 / 0.257 | `gate.json` `cant_tell_against` |
| filter: judged 0 of 35 units with a present corner, split 200 / 16 / 15 | `gate.json` `over_merge_filter` |
| 250 of 283 with a sidewalk; 3,070 recounted | `gate.json` `sidewalk` |
| figure curves | `docs/figures/corner-prerater-185/data/stage0_pfree.csv` |

## Stage 1 (approved 2026-11-15, run 2026-11-16): KILL

Jon approved Stage 1 on 2026-11-15, relayed by the coordinating session. The 20-corner smoke
test ran that night. Claude Code's auto-mode permission classifier then refused the full legs
twice, and nothing was done to get around it. On 2026-11-16 Jon told the session to finish
Stage 1 ("do all of the above"). The full legs then ran in one chain from 17:10 to 19:00
local, in the order and with the budgets listed under "Commands" below.

### Result

The kill rule was declared before any call:
- An arm **fails** if it catches 2 or fewer of the 6 blind-present units, or if it flags more
  than 10% of the 365 blind-absent corners.
- Stage 1 is **killed** if every one of the four kill arms fails.

A flag means the model answered present or can't tell. All 4,092 calls ended
`STOP`, every answer parsed, and there were no `no_answer` results and no errors.

| arm | role | answers (absent / can't tell / present) | units caught (of 6) | corners caught (of 9) | flag rate on 365 absent | kappa vs blind | verdict |
|---|---|---|---:|---:|---:|---:|---|
| argon_multi_r1 | kill | 340 / 30 / 11 | 1 | 1 | **0.104** (38) | 0.05 | fail: catches, flag rate |
| flash_multi | kill | 352 / 27 / 2 | 1 | 2 | 0.074 (27) | 0.05 | fail: catches |
| argon_single (nearest) | kill | 340 / 18 / 23 | 1 | 2 | 0.099 (36) | 0.10 | fail: catches |
| flash_single (nearest) | kill | 346 / 32 / 3 | 1 | 1 | 0.088 (32) | 0.08 | fail: catches |
| argon_multi_r2 | measure | 340 / 29 / 12 | 1 | 1 | 0.104 (38) | 0.05 | — |
| argon_noaerial | measure | 353 / 13 / 15 | 3 | 3 | 0.060 (22) | 0.19 | — |

**Verdict: KILL (every kill arm fails).** Every arm but no-aerial catches the same unit,
`g243:vancouver:res:n47231852`, and only that unit. For five of the six arms most flags on
absent corners are can't-tell answers rather than false presents: 29 of 38 for Argon
multi-view r1 (28 of 38 for r2), all 27 for Flash multi-view, 30 of 32 for Flash single view
and 12 of 22 for no-aerial. The exception is Argon single view, whose 36 flags are 19 false
presents and 17 can't tell (`flag_present`, `flag_cant_tell`). So the models mostly agree that
the corners are absent, and they miss most of the corners Jon rated present. Agreement with the blind verdicts beyond chance is close
to zero (kappa 0.05–0.10).

**Three of the six present units are contestable; without them every kill arm still catches 1
of 3.** The rule was fixed on blind verdicts, which is what a pre-rater replaces, so the KILL
above is the pre-registered result. But three units are weaker evidence than the rest:

- `g243:vancouver:res:n47237304` #0 and #1: blind present, both revised to absent after the
  reveal (note: an alley where the sidewalk slopes down, so no ramp is needed).
- `g169:vancouver:res:n47255336` #2: blind present, revised to can't tell.
- `g243:vancouver:res:n47287760` #2: present blind and final, but judged from live imagery the
  model cannot see (the plan's `LIVE_IMAGERY_KEY`). Its source is gallery 243's hand-recorded
  sidecar `live_imagery__jonf.json` (unit note: "I went into PS and explored area"). The unit was
  rated before the page had its `used_live_imagery` flag, so the verdict file's flag, and the
  `truth.used_live_imagery` copied from it into `requests.jsonl`, read false for it. The constant
  is right and the field is stale. The field is recorded only and never scored, and
  `requests.jsonl` is frozen, so neither changes.

The plan's sensitivity reads (all in `score.json` `scores.<arm>.present_*`):

| arm | blind, 6 units | blind without live, 5 | final, 4 units | final without live, 3 |
|---|---:|---:|---:|---:|
| argon_multi_r1, flash_multi, argon_single, flash_single, argon_multi_r2 (each) | 1 | 1 | 1 | 1 |
| argon_noaerial | 3 | 3 | 2 | 2 |
| Wilson 95% for 1 caught | 0.03–0.56 | 0.04–0.62 | 0.05–0.70 | 0.06–0.79 |

On final verdicts every kill arm still catches 1 unit, `res:n47231852`. Two units,
`g243:vancouver:art:n47270030` (3 present corners) and `g243:vancouver:art:n47337266`, are
present on both reads and were not judged from live imagery, and all four kill arms miss both
(flash_multi calls one of n47270030's three corners present, which does not catch the unit).
One of no-aerial's three blind catches is `g169:vancouver:res:n47255336`, whose final verdict is
can't tell.

**Repeatability.** The two Argon multi-view replicates differ on 6 of 381 corners (1.6%). Their
catches and flag rate are identical. The noise is far too small to have moved the verdict.

**Exploratory, not a rescue.** Argon *without* the aerial (`argon_noaerial`) would have passed
the rule: 3 of 6 units caught, flag rate 0.060, kappa 0.19.
- It was declared measure-only before any call.
- It is the best of six arms, picked after the fact.
- 3 of 6 has a Wilson 95% interval of 0.19–0.81. Without the live-imagery unit it is 3 of 5,
  0.23–0.88. On final verdicts it is 2 of 4 (0.15–0.85), because one of its catches is the g169
  corner Jon revised to can't tell.

So it does not reverse the kill. It suggests the aerial and overlay panel may confuse the model
more than they help. A test of that would need its own pre-registration and fresh present
corners, because these 9 have now been used. That test is not proposed here.

**Kind of absence.** `absent_kind_agreement` (the plan's secondary measure) counts agreement on
`no_sidewalk` only, among corners the rater (blind) and the arm both call absent. Its
`model_only` means the model said no sidewalk and the rater did not; `rater_only` is the
reverse. The two agree on no sidewalk at 141–146 corners per arm. Most of the 54–97
`model_only` corners are not disagreements: 72 of the 365 blind-absent corners carry no kind
from the rater at all (70 of them in gallery 243), and 48–53 of each arm's `model_only` are
those. The real disagreements are in the middle columns below (`absent_kind_crosstab`):

| arm | both no sidewalk | model no sidewalk, rater gave no kind | model no sidewalk, rater curb_no_ramp | rater no sidewalk, model curb_no_ramp (`rater_only`) |
|---|---:|---:|---:|---:|
| argon_multi_r1 | 141 | 48 | 6 | 3 |
| flash_multi | 145 | 53 | 44 | 0 |
| argon_single | 146 | 48 | 10 | 2 |
| flash_single | 144 | 50 | 30 | 3 |
| argon_multi_r2 | 141 | 48 | 8 | 3 |
| argon_noaerial | 145 | 48 | 9 | 4 |

Where both give a kind, the models lean toward "no sidewalk" over "curb, no ramp": slightly for
Argon (6–10 against 2–4) and clearly for Flash (30–44 against 0–3). Neither the rater nor any
model used `unspecified`, and no model left the kind empty on an absent answer.

**Per gallery and per stratum.** The plan reports per gallery and never pools the two rubric
versions as a headline. The kill pools them (declared amendment 4 below), so here is the split
(`score.json` `per_gallery`):

| arm | gallery | answers (absent / can't tell / present) | units caught | corners caught | flags on absent (rate) | kappa |
|---|---|---|---:|---:|---:|---:|
| argon_multi_r1 | g243 (rubric v1) | 249 / 26 / 6 | 1 of 5 | 1 of 8 | 30 of 269 (0.112) | 0.05 |
| argon_multi_r1 | g169 (rubric v2) | 91 / 4 / 5 | 0 of 1 | 0 of 1 | 8 of 96 (0.083) | 0.04 |
| flash_multi | g243 | 258 / 21 / 2 | 1 of 5 | 2 of 8 | 21 of 269 (0.078) | 0.08 |
| flash_multi | g169 | 94 / 6 / 0 | 0 of 1 | 0 of 1 | 6 of 96 (0.062) | -0.04 |
| argon_single | g243 | 257 / 15 / 9 | 1 of 5 | 2 of 8 | 21 of 269 (0.078) | 0.13 |
| argon_single | g169 | 83 / 3 / 14 | 0 of 1 | 0 of 1 | 15 of 96 (0.156) | 0.05 |
| flash_single | g243 | 259 / 21 / 1 | 1 of 5 | 1 of 8 | 20 of 269 (0.074) | 0.08 |
| flash_single | g169 | 87 / 11 / 2 | 0 of 1 | 0 of 1 | 12 of 96 (0.125) | 0.07 |
| argon_multi_r2 | g243 | 251 / 25 / 5 | 1 of 5 | 1 of 8 | 28 of 269 (0.104) | 0.06 |
| argon_multi_r2 | g169 | 89 / 4 / 7 | 0 of 1 | 0 of 1 | 10 of 96 (0.104) | 0.03 |
| argon_noaerial | g243 | 263 / 10 / 8 | 2 of 5 | 2 of 8 | 15 of 269 (0.056) | 0.17 |
| argon_noaerial | g169 | 90 / 3 / 7 | 1 of 1 | 1 of 1 | 7 of 96 (0.073) | 0.26 |

Gallery 169 holds one present unit, so its catches say little. The Argon arms with an aerial or
a single view (r1, r2, single) flag 8–15 of its 96 absent corners against 21–30 of gallery 243's
269; no-aerial flags 7 and 15. The flags also differ in kind: in gallery 169 every Argon arm's
flags are about half or more false presents (argon_single 12 of 15), while in gallery 243 every
arm's flags are mostly can't tell (`flag_present`, `flag_cant_tell`).

By stratum (the unit type in the key: `art`erial, `res`idential, `sig`nal), flags on
blind-absent corners, with the rate (`score.json` `per_stratum`):

| gallery:stratum (absent corners; present units) | argon_multi_r1 | flash_multi | argon_single | flash_single | argon_multi_r2 | argon_noaerial |
|---|---:|---:|---:|---:|---:|---:|
| g169:art (33; 0) | 5 (0.15) | 4 (0.12) | 4 (0.12) | 4 (0.12) | 5 (0.15) | 2 (0.06) |
| g169:res (63; 1) | 3 (0.05) | 2 (0.03) | 11 (0.17) | 8 (0.13) | 5 (0.08) | 5 (0.08) |
| g243:art (76; 2) | 21 (0.28) | 14 (0.18) | 10 (0.13) | 9 (0.12) | 19 (0.25) | 8 (0.11) |
| g243:res (191; 3) | 7 (0.04) | 5 (0.03) | 9 (0.05) | 9 (0.05) | 7 (0.04) | 7 (0.04) |
| g243:sig (2; 0) | 2 | 2 | 2 | 2 | 2 | 0 |

Units caught per stratum: every arm but no-aerial catches 0 of 2 in g243:art, 1 of 3 in
g243:res and 0 of 1 in g169:res; no-aerial catches 1 of each. In gallery 243 the flags
concentrate in arterial units: the Argon multi-view arms flag a quarter of its absent arterial
corners and 4% of its residential ones.

**Single view on the other crops.** The `--views rest` legs (Argon $4.87, Flash $2.78) record
an answer for each of the 903 non-nearest crops. Under the declared rule, the single-view arm's
answer is the nearest crop's, so these legs do not enter the kill. They are kept for any later
analysis of crop choice.

**Spend.**

| leg | logged $ |
|---|---:|
| smoke, 4 arms × 20 | 0.58 |
| argon_multi_r1 | 4.72 |
| flash_multi | 2.52 |
| argon_single nearest | 1.87 |
| flash_single nearest | 1.07 |
| argon_multi_r2 | 4.97 |
| argon_noaerial | 4.03 |
| argon_single rest | 4.87 |
| flash_single rest | 2.78 |
| **total** | **27.42** (cap 40) |

Cloud Monitoring confirmed the full legs when `vertex_usage.py --days 1 --reconcile` ran right
after the chain (one daily bucket, the UTC day 2026-11-17, window ending 2026-11-18; the full
legs ran about 01:10–03:00 UTC that day, with ledger rows stamped 01:19–02:59 in
`usage_log.jsonl`, and the smoke test, stamped 04:06–04:08 UTC on 2026-11-16, falls in the day
before and was reconciled separately):

| model | billed tokens in | logged tokens in | $ (~, logged) |
|---|---:|---:|---:|
| gemini-4-argon | 8,662,662 (unarchived) | 8,662,662 | 20.47 |
| gemini-3.8-flash | 4,384,808 (unarchived) | 4,454,763 | 6.37 |

`vertex_usage.py --reconcile` reported every billed model "ok": Argon to the token, and the Flash
ledger 1.6% above billing, within the tool's tolerance. **The billed column is unarchived.** The
reconcile ran without `--save-rows`, so no snapshot of it exists in this repo, in RampNet, or in
any local worktree (searched 2026-12-07), and re-fetching it would need a new Cloud Monitoring
query. Those two billed numbers, and "matches to the token", rest on the run log only. The
logged column, and the $ column, reproduce from `stage1/usage_log.jsonl` (sum the rows whose
`run_options.keys` is not `smoke`). The smoke test's billing does have a committed snapshot
(below).

### What was frozen

Before the first call, commit `8292305` froze the prompt
(sha256 `f3fd9e7b…`, in `stage1/requests.json`) and the 381 requests. Each prompt is the
bundle's own rubric verbatim (v1 for gallery 243, v2 for gallery 169), a fixed task sentence,
the images, and a JSON schema (`verdict` = present / absent / cant_tell, plus `absent_kind`).
Temperature is 0, no inventory or filename reaches the model, and the prompt has not been
tuned. The multi-view arms send the aerial with the page's overlay, drawn for that corner (legs,
dashed phantom legs, the window, numbered corner markers with the target outlined in blue, and
the crop cameras), followed by every crop with its capture date and distance. Single-view sends
one crop and no aerial; the arm's answer is the nearest crop's. Counts: 381 corners (365
blind-absent, 9 present in 6 units, 7 can't tell) and 1,284 crops. All crops match their
bundle's `images.sha256`.

`requests.json` records `tool_git_sha` `8857a42`, the commit before the freeze, because the
export ran from the uncommitted tree that `8292305` then committed; the frozen texts themselves
are in `requests.json` and their digest is pinned in the tests.

**What the archive does not hold (review 1, item 8; documented, not fixed).**
- `corner_vlm.py` does not re-check the aerial and crop sha256 in `requests.jsonl` before it
  sends. The crops were checked at export against the bundles' `images.sha256`.
- The rendered aerials (`stage1/aerial/`) are git-ignored and regenerable, but their pixels
  depend on `arialbd.ttf` being installed, with a silent fall-back to PIL's default font. The
  exact aerial bytes sent are not archived; their sha256 at export is in `requests.jsonl`.
- `requests.jsonl` holds absolute local paths, so `requests_sha256` is specific to this machine's
  layout. A re-export elsewhere gives a different digest with the same content otherwise.

### Smoke test

Seeded 20 corners (`random.Random(185)`; by chance all 20 are blind-absent):

| arm | calls | tokens in / out (thinking) | logged $ | $ per call | answers on 20 absent |
|---|---:|---|---:|---:|---|
| flash_multi | 20 | 118,035 / 12,885 (12,384) | 0.1368 | 0.0068 | 18 absent, 2 can't tell |
| argon_multi_r1 | 20 | 120,777 / 4,161 (3,465) | 0.2832 | 0.0142 | 18 absent, 2 can't tell |
| flash_single (nearest) | 20 | 37,782 / 7,488 (7,023) | 0.0564 | 0.0028 | 20 absent |
| argon_single (nearest) | 20 | 40,382 / 2,213 (1,515) | 0.1029 | 0.0051 | 20 absent |

All 80 calls ended `STOP`, every answer parsed, and there were no errors. **Spend: $0.58
logged, $0.58 billed.** Cloud Monitoring for 2026-11-16 UTC matches the ledger to the token for
both models (`vertex_usage.py --reconcile`; snapshot in `stage1/billed_2026-11-16_smoke.json`).
Projected cost of the whole stage from these rates: about $28.5. That is Argon multi-view
three times at about $5.4 each, Flash multi-view $2.6, and single view on all 1,284 crops at
$6.5 (Argon) and $3.6 (Flash). With the 25% margin that is about $36, under the $40 cap.

The smoke rows are part of each arm's response file and were not billed again by the full legs.

### Commands (as run 2026-11-16; a re-run skips answered calls and costs nothing)

```bash
R=/d/Git/RampNet/.venv/Scripts/python.exe     # RampNet's venv has google-genai; Vertex + ADC
# kill arms first, then the measure-only runs
$R scripts/corner_vlm.py run --arm argon_multi_r1 --keys all --budget-usd 7
$R scripts/corner_vlm.py run --arm flash_multi    --keys all --budget-usd 4
$R scripts/corner_vlm.py run --arm argon_single   --keys all --views nearest --budget-usd 3
$R scripts/corner_vlm.py run --arm flash_single   --keys all --views nearest --budget-usd 2
$R scripts/corner_prerater.py score               # -> stage1/score.json, prints the kill verdict
$R scripts/corner_vlm.py run --arm argon_multi_r2 --keys all --budget-usd 7
$R scripts/corner_vlm.py run --arm argon_noaerial --keys all --budget-usd 7
$R scripts/corner_vlm.py run --arm argon_single   --keys all --views rest --budget-usd 6
$R scripts/corner_vlm.py run --arm flash_single   --keys all --views rest --budget-usd 4
$R scripts/corner_prerater.py score               # re-score with the measure-only arms
(cd /d/Git/RampNet && .venv/Scripts/python.exe scripts/analysis/vertex_usage.py --days 1 --reconcile)
```

Each leg appends a ledger row tagged `corner-prerater-185` to RampNet's shared ledger and to
`stage1/usage_log.jsonl`. A re-run skips answered calls, and a leg stops at its own budget.

**Declared before any call (amendments to the plan's wording):** (1) the runner lives in this
repo (`scripts/corner_vlm.py`) and imports RampNet's harness read-only, instead of a new file on
a RampNet branch; (2) a call that answers but does not parse is `no_answer`: never a catch, a
flag on an absent corner, and not retried; (3) the kill uses the four arms argon_multi_r1,
flash_multi, argon_single and flash_single, while r2 and no-aerial only measure; (4) the kill
counts pool both galleries, as the plan's 6 units and 365 corners do, and every count is also
reported per gallery.

| Stage 1 number | where |
|---|---|
| 381 corners, 1,284 crops, blind counts, smoke keys, prompt sha256 | `stage1/requests.json` |
| every answer (call id, verdict, kind, tokens, finish reason, model build) | `stage1/responses/<arm>.jsonl` |
| per-leg tokens and $ | `stage1/usage_log.jsonl` (same rows in RampNet `analysis_out/usage_log.jsonl`) |
| billed tokens, smoke test, 2026-11-16 UTC | `stage1/billed_2026-11-16_smoke.json` |
| billed tokens, full legs | **unarchived**: this doc's Spend table only (`vertex_usage.py --days 1 --reconcile`, run right after the chain without `--save-rows`) |
| logged tokens and $, full legs and smoke | `stage1/usage_log.jsonl` |
| per-arm catches, flag rates, kappa, kill verdict | `stage1/score.json` `scores`, `per_arm`, `kill_verdict` |
| final-verdict and no-live reads (1 of 4, 1 of 3, 1 of 5) | `stage1/score.json` `scores.<arm>.present_final`, `present_final_no_live`, `present_blind_no_live` |
| live-imagery corner | gallery 243's `live_imagery__jonf.json` (read-only, sibling worktree, sha256 `af850906c2e702ee9f9543a5157a88be79d237c106cd75dc37a6d3330da41284`); `LIVE_IMAGERY_KEY` in `scripts/corner_prerater_s1.py` |
| per-gallery table | `stage1/score.json` `per_gallery` |
| per-stratum table | `stage1/score.json` `per_stratum` (keys `<gallery>:<art\|res\|sig>`) |
| absent-kind agreement, cross-tab, 72 rater-null corners | `stage1/score.json` `absent_kind_agreement`, `absent_kind_crosstab`; the 72 from `requests.jsonl` `truth.blind_kind` |
| r1 vs r2 differences (6 keys) | `stage1/score.json` `replicate_change` |

## What happens next (from the plan)

**The stand-in half** stops here for Vancouver. That decision is Jon's: he can accept this
reading, or ask for a city where the inventory removes more (plan section 8, decision 1).

**The pre-rater half** is killed by Stage 1, so ratings of absent corners stay manual, with the
smaller-n measures from the GT-burden plan. Stage 1b and Stage 2 do not run. Reopening it would
take a new pre-registered plan, for example the no-aerial arm on fresh present corners.
