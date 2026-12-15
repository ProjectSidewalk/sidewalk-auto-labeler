# Blind spot check of the Sonnet teacher labels (#220 Phase 1)

Written and committed **before the sample is drawn** (2026-12-15). Code:
`scripts/ns_teacher_spotcheck.py` (`design`, `sample`, `build`, `score`); tests:
`tests/test_ns_teacher_spotcheck.py`. The teacher batch itself is `docs/ns-teacher-220.md`.

## Goal

An estimate of how often Sonnet 5.5's teacher label is wrong on the cities that have no human truth,
per region group and pooled, with design weights so the estimates are unbiased for the population of
sent views, and Sonnet's precision and recall for "no sidewalk" with Jon as truth.

## The question Jon answers

The page asks the teacher prompt's question word for word (`ng.PROMPTS['p1']`, #203's frozen P1;
a test pins it): *"This photo looks sideways from a vehicle on the road, toward one side of the street.
Is there a sidewalk (a walkway for pedestrians running along this side of the street) in view?"*,
with the same three answers: **yes / no / cannot tell** (values `yes`, `no`, `cannot_tell`). Only the
output instruction (JSON and a confidence) is left out; it is the model's, not the rater's. The image
on each card is the exact JPEG Sonnet was sent (its sha256 is checked against `answers.csv`).

**Blind:** the page shows no city, no Sonnet answer, no confidence, no stratum and no base rate. Cards
are in a seeded random order with neutral ids (`c001`...) and neutral image names; `build` refuses a
page whose text contains a view id or a city id. The card-to-view key stays in the git-ignored bundle.

## Frame

`runs/_teacher/main/answers.csv`, the 40,000 sent views, pinned by sha256
(`0aa895a7...cfcc6`; `sample` refuses another file). Exclusions, in order:

| rule | views removed |
|---|---|
| Columbus OH and Seattle WA (human truth: PR 231, #203) | 3,205 |
| `bench` street or benchmark pano (`ns_teacher.benchmark_panos`) | 0 (all of them are in Columbus and Seattle) |
| 64-character pano id (third-party photospheres, 18 Knox + 2 Pittsburgh) | 20 |
| **frame** | **36,775 views, 30 cities** (25,294 yes, 11,335 no, 146 `cannot_tell`) |

Thirty cities, not 29: the batch covered 32 US cities, and only Columbus and Seattle have human truth
among them (Laurens's truth is from #209, but Laurens is not in this GSV batch).

## Strata

Sonnet gives a yes/no answer **and** a 0-100 confidence (P1's output instruction asks for it). The
design stratifies on the answer only; the confidence is kept in the key for a descriptive table
(errors by confidence band), not used for selection.

Six region groups (all 30 cities, each in one group):

| group | cities | Sonnet no: N_h | Sonnet yes: N_h |
|---|---|---|---|
| `nj_bergen_passaic` | Cliffside Park, Clifton, Hackensack, Maywood, Oradell, Paterson, Teaneck | 1,819 | 5,616 |
| `northeast_other` | Niagara Falls, Pittsburgh, Waltham, Washington DC, West Chester | 1,582 | 5,730 |
| `midwest_cities` | Chicago, Detroit, Fort Wayne, Madison, Newport KY, St. Louis | 995 | 4,541 |
| `midwest_small_towns` | Blackhawk Hills, Danville, Knox OH, Mendota, Virden | 3,347 | 2,711 |
| `south` | Gainesville FL, Houston | 1,258 | 1,653 |
| `west` | Los Angeles, Newberg, Tucson, Vancouver WA, Walla Walla | 2,334 | 5,043 |

Strata: group x Sonnet answer (12 strata), plus one descriptive stratum of Sonnet's `cannot_tell`
answers, all groups pooled (N = 146).

## Allocation and selection

- **n = 12 per group x answer stratum, 6 in the `cannot_tell` stratum: 150 views.** Equal allocation
  gives every group the same precision and oversamples Sonnet's "no" (the minority, and the class that
  matters for NoSidewalk): 50% of the yes/no sample against 31% of the frame.
- **Within a stratum:** the views are sorted by (city, sha256 of `20261215:<view_id>`) and sampled
  systematically with interval N_h/n_h from a seeded start (`random.Random('20261215:<stratum>')`).
  Every view of the stratum has inclusion probability exactly **pi = n_h / N_h**, and the sample spreads
  over the stratum's cities in proportion to their views (implicit stratification by city). Seed
  **20261215**; the draw does not depend on row order.
- **Weights:** w = N_h / n_h (from 82.9 for `midwest_cities:no` to 477.5 for `northeast_other:yes`);
  the key records N_h, n_h and pi per view, and `build.json` and `docs/data/ns_teacher_spot_220/build.json`
  record every stratum's N_h, n_h, pi and weight.
- **Card order:** a seeded shuffle (`random.Random('20261215:order')`) of the sorted view ids.

## Scoring (`score`)

- **Error** = Sonnet's yes/no differs from Jon's yes/no. A Jon `cannot_tell` is treated as missing at
  random within its stratum: the stratum's weight is re-spread over its rated views (w = N_h / r_h,
  r_h = views Jon rated yes or no), and the `cannot_tell` counts are reported per stratum. A group or
  pooled estimate with an unrated stratum is reported as none, never as a silently smaller population.
- **Per stratum:** error rate with a Wilson 95% interval (equal probability within a stratum).
- **Per group and pooled:** the weighted error sum(N_h p_h) / sum(N_h), with a Wilson 95% interval on
  Kish's effective n (n_rated / deff, deff = n sum w^2 / (sum w)^2). Also pooled over Sonnet-no strata
  only (1 - NPV-like: how often a teacher "no" is wrong) and Sonnet-yes strata only.
- **Precision and recall** of Sonnet for "no sidewalk" (and for "yes"), Jon as truth, from the weighted
  confusion matrix (each cell an estimated count of views in the frame), with stratified-bootstrap 95%
  percentile intervals (2,000 reps, rated views resampled within each stratum). Recall of "no" depends
  on the yes-strata misses, each of which stands for 200-480 views: the weighting matters most there.
- **Descriptive only:** Jon's answers on the `cannot_tell` stratum, and unweighted errors by Sonnet
  answer x confidence band (< 80, 80-89, >= 90).
- Variance treats the systematic draw as a simple random sample within each stratum (usually
  conservative under implicit stratification).

## Expected precision

Planning values (assumptions, not estimates): Sonnet wrong on 20% of its "no" answers and 5% of its
"yes" answers. With 12 + 12 per group, the expected 95% half-widths (normal approximation, finite
population corrected; `ns_teacher_spotcheck.py design` prints them):

| estimate | half-width |
|---|---|
| pooled teacher error (all 30 cities) | **+/- 4.8 points** |
| pooled error of Sonnet "no" answers | +/- 10.0 points |
| pooled error of Sonnet "yes" answers | +/- 5.4 points |
| one region group's error | +/- 10.8 to 13.6 points |
| pooled error, worst case (p = 0.5 in every stratum) | +/- 9.3 points |

So the pooled estimate is useful (about a 10-point-wide interval); a single group's is a coarse check
(about 22-27 points wide), good for catching a group where the teacher is badly off, not for ranking
groups. Per-city estimates are not attempted: 150 views over 30 cities is 5 per city.

## Data handling

Everything per view (the key, card-to-view map, images, the page, Jon's export) lives in the
git-ignored bundle `runs/_review/ns_teacher_spot_220/`. `build.json` and `score.json` hold counts and
hashes only; the default bundle copies them to `docs/data/ns_teacher_spot_220/` after checking they
name no view or pano id. The page binds rater, question, sample key, cards and images (sha256) into
its storage key and export (`review_sheet.build_card_sheet(bind=...)`, PR 236), and `score` refuses an
export whose meta or items hash differs from the page `build.json` recorded.

## The draw (added after it, 2026-12-15)

`sample` ran at commit `0a06784` (this design's commit): 150 views, 12 in every group x answer stratum
and 6 `cannot_tell`, from **29 of the 30 cities**; Clifton NJ (108 frame views, 1.5% of its group)
drew none, as proportional spread allows. Sample key sha256 `73ef635b...3eb88`; the counts are in
`docs/data/ns_teacher_spot_220/build.json`. The page (`index__jonf.html`, 150 cards) was built from it
at the same commit.
