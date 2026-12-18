# Plan under review: multi-city whole-face ground truth for NoSidewalk (issue 246 follow-up)

Author: Claude Opus 5.5 (claude-opus-5-5), 2026-12-18. Not yet approved; nothing built.

## Context (what just happened)

The whole-face study (docs/whole-face.md, included below in full) pre-registered and ran a
comparison of a baseline NoSidewalk face score (`share`, q75 over views) against 8 configs on
dev (Seattle dev + Laurens dev), selected `al15_strip_q75` (a "parallel strip" feature: closed
walkway runs 0.75-3.0 m wide that run along the street at a constant setback), then ran the
held-out test once:

- Ranking (full-face AUC) improved on every held-out set: Laurens test GSV 0.918 -> 0.966 (CI of
  gain -0.014..+0.112), Laurens test Mapillary 0.875 -> 0.972 (CI +0.019..+0.189), fresh Seattle
  hold-out GSV 0.939 -> 0.962 (CI +0.002..+0.046).
- Operating point failed: each config's tau is set on Seattle-dev GSV to a fixed weighted
  specificity (0.9958) and transferred unchanged to Laurens GSV and Mapillary. The arm's tau is
  stricter; Seattle hold-out recall fell 0.762 -> 0.652 (CI -0.152..-0.069), failing bar 4, and
  Laurens recall rose only +0.017 / +0.067 (bar 2 needs +0.10). Verdict: not adopted, both sources.
- Calibration (reported, not a bar): with each source's own Laurens-dev tau, the arm matches or
  beats the baseline on every clause on Laurens test (GSV spec 0.936 -> 0.979 at equal recall
  0.817; Mapillary recall 0.833 -> 0.917, spec 0.638 -> 0.894). Those taus were fit on Laurens dev.
- Power (computed before the held-out run): MDE at 80% power 0.115 (GSV) and 0.083 (Mapillary),
  above the dev gains 0.097 / 0.053.

Jon (the PI and the single ground-truth rater for this project) then observed that the faces he
rated in Seattle and Laurens "felt more rural and suburban", so nothing tests dense urban streets.
He offered to provide more ground truth in other cities.

## Claude's conclusion that motivates the plan

"The strip feature is a real ranking improvement; the open question is the threshold rule, i.e.
whether one tau per imagery source transfers across cities." More cities would (1) let a
follow-up set tau on some cities and test on an unseen city, and (2) add power ("to halve the CI
you need ~4x the street sides").

## Candidate cities and why

Source: streetscape-tracker's published `cities.json.gz` (grid sampling at 20 m steps over a
city bounding box; coverage_rate = share of grid points with a pano within 50 m (GSV) or
Mapillary 360 coverage), joined by name to Project Sidewalk's public city list; PS NoSidewalk
label counts from each city's `/v3/api/rawLabels?labelType=NoSidewalk`.

| PS city | kind (Claude's characterisation, not measured) | GSV cov | Mapillary 360 cov | PS NoSidewalk labels |
|---|---|---|---|---|
| Detroit | dense urban | 75% | 25% (best of any PS city) | 23 |
| Houston | large, mixed; suburbs with ditches | 63% | 12% | 399 |
| Newport, KY | small, old, dense river town | 74% | 17% | 119 |
| Washington, DC | dense urban | 75% | 13% | 45,216 |
| Evansdale, IA | small Iowa town (near-copy of Laurens) | 40% | 10% | 159 (all Mapillary) |
| Rio Linda | (excluded: its blind audit waits for prod launch) | 45% | 12% | - |
| Amsterdam | (excluded: shared streets make "sidewalk" ambiguous) | 50% | 17% | 4,006 |
| Richmond, VA | (excluded: thin) | 62% | 6% | 8 |

Every other PS city has <= 6% Mapillary 360 coverage. Laurens (the existing test city) reads 52% /
20% on the same metric; Seattle 49% / 5.6%.

Pick: Detroit, Houston, Newport (Evansdale optional). Rationale: dense urban + mixed + small dense
beside Seattle (big city, but rated faces felt suburban) and Laurens (rural small town).

## The plan (as proposed to Jon)

1. Street data (Mac, small API pulls): each city's PS streets (`/v3/api/streets`) and NoSidewalk
   labels, with sha256 recorded.
2. Candidate streets (new `whole_face.py city-candidates`, seeded): same eligibility as Seattle
   (way_type residential/tertiary/secondary/primary, status open, >= 40 m). About 120 random
   streets per city, plus up to 40 streets near a PS NoSidewalk label (so cities with few
   no-sidewalk sides still get some). Both sides of each street. Sampling weights recorded.
3. Coverage check + imagery: run the existing #201 view pipeline (`nosidewalk_zeroshot.py
   gsv-views` on klone; `mly-views` — NOTE: that code's header says Mapillary views run on the Mac
   because the token never leaves it, and the Mac is currently on a phone tether; Claude's plan
   text to Jon said klone for both, which is wrong for Mapillary) on those streets. Per street:
   up to 5 mid-block panos per source (>12 m from either end, <= 10 m cross-track, >= 8 m apart,
   newest first), two 90-degree views per pano (one toward each face), pitch -30.
4. Final sample (`city-select`): keep streets with >= 2 views from each source on both sides,
   then draw ~40 streets (80 sides) per city, seeded.
5. Rating sheet, one card per side: up to 3 GSV + 3 Mapillary views of that side at different
   points along the street; answers whole side / none / part / can't tell. No labels, scores or
   segmentation; shuffled order; same occlusion convention as before ("answer yes when cars or
   trees hide part of a sidewalk that runs on behind them"). Previous sheets used one card per
   view with per-view answers (yes/no/some/can't tell) and a derivation rule (`truth_overrides.json`:
   'some' counts as yes only when Jon's note blames occlusion or a crossing; all yes = present, all
   no = absent, anything else = partial; < 2 determinate views = undetermined). Claude proposes
   per-side answers for speed (~80 cards vs ~500 per city) and argues "part" covers the lost detail.
6. Doc: a section saying these ratings are collected before any follow-up pre-registration and no
   new city is scored until that plan is frozen.

Detroit first; Houston and Newport after Jon tries the sheet.

## Things the reviewer should know

- Jon is the only ground-truth rater (a second rater only when absolutely necessary, small seeded
  samples). He rates in about the time it takes; the previous two sheets were 45 and ~60 views.
- Seattle truth came from SDOT's sidewalk inventory (built_frac per face), not from Jon; Laurens
  truth came from expert PS labels (Jon's and others') audited street by street; Jon's own checks
  so far corrected 5 of 16 dev faces chosen as the likeliest errors.
- The sealed Laurens confirmation set (~49 streets) is still unspent.
- Seattle's own Mapillary tau was ~15x off Laurens' scale and was not used; Mapillary in Seattle is
  sparse.
- The views the score uses and the views Jon would rate are the same rendered crops (90 deg FOV,
  pitch -30, 1024 px), which see the 3-15 m lateral band within +-15 m along the street.
