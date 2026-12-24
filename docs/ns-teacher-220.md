# NoSidewalk teacher labels for option B (#220 Phase 1), and the Columbus re-frame fix

Status: written 2026-12-14, before any Part 2 batch returned. Results are appended below.

Approval: Jon Froehlich (2026-12-14), up to **$100 of a Claude subscription's monthly API credit**
(used before it expired). This task's hard cap is **$87 of measured spend**, Part 1 included, for everything but the
reserve run, which has its own $16 cap (total spent: $88.99): $95 less the $7.23 another session
spent of the same credit on a calibration batch. (The cap changed several times on 2026-12-14 while that
spend was being established; nothing but Part 1 had been sent meanwhile.)
Claude is a teacher here, never part of the shipped pipeline (#220, #227).

Code: `scripts/ns_teacher.py` (plan, batch, collect, scoring) and `scripts/ns_teacher_render.py`
(the recycle worker). Tests: `tests/test_ns_teacher.py`.

## Part 1: PR 231's mis-framed Columbus views

Some lab-store files are truncated: the JPEG is 13312 x 6656 while Project Sidewalk records the
pano as 16384 x 8192. The file is the top-left 26 x 13 tiles of the 32 x 16 grid (equator at row
4096, 292.5 deg wide, the nadir below -56.25 deg missing). PR 231's renderer read such a file as
a whole sphere, so its views were mis-aimed and about 22 deg too high (PR 236 found this).

- **Affected:** 632 of PR 231's 2,980 Columbus views (312 of 1,477 panos): the store file's header
  size (PR 231's `render_log.csv`) differs from the recorded size (`views_spec_columbus.csv`).
  186 more views come from panos recorded at 13312 x 6656 whose file matches; they are correct.
- **Fix:** a full-size copy of the pano fetched for PR 236 is used where one exists (13 panos, 26
  views). Otherwise the store file is placed at (0, 0) of a black 16384 x 8192 frame (PR 236's
  rule, only for that exact 13/16 case), then the PR 231 path runs unchanged (`normalize_image`,
  1024 px, 90 deg FOV, pitch -30 deg, JPEG q95). A padded view is skipped when more than 25% of it
  is black. At pitch -30 deg the missing nadir alone blacks about 14% of every padded view.
- **Re-asked:** the same frozen request as PR 231 (`nosidewalk_claude.request_params('sonnet')`,
  #203's P1, effort low, structured output) through the Message Batches API.
- **Laurens and Seattle are not affected:** none of their teacher views were cut from the lab
  store. Seattle's #203 views and Laurens's #209 views were fetched live from Google at 4096 x 2048
  (`gsv_views_summary.json`, `fetched_gsv.csv`: 739 of 740 ok, all 4096 x 2048); the Laurens pilot's
  326 local views came from local copies 16,384, 5,760 or (the 64 views of its low-resolution arm)
  2,048 px wide, none 13,312.

Results: see "Part 1 results" below.

## Part 2: the teacher batch

### Views

Identical to PR 231's, so labels are comparable: `nosidewalk_zeroshot.select_panos` (mid-block,
more than 12 m from either end, within 10 m of the centreline, at least 8 m apart), **max 3 panos
per street, at least 2**, both sides of every street, each view aimed along its side's outward
normal (`view_rows_for_pano`); 1024 px, 90 deg FOV, pitch -30 deg, `normalize_image`, JPEG q95;
the same prompt, model (`claude-sonnet-5-5`), settings and answer format.

- **Panos:** each deployment's public `/adminapi/panos` (GSV, a heading, recorded width >= 4,096 px)
  that has a file in the lab store (`/projects/makeabilitylab/sidewalk_panos/Panoramas/<city>`, read
  on recycle).
- **Streets:** #221's `census_cache/ps/<city>/streets.geojson.gz` where it exists (Columbus, Knox,
  Laurens, Mendota, Seattle, Teaneck, DC), else the same public `/v3/api/streets?filetype=geojson`
  call, fetched 2026-12-14 PST (2026-12-15 00:42-00:45 UTC; url, sha256 and time beside each copy). Open streets of way type
  residential, tertiary, secondary or primary, at least 40 m long.
- **Store files:** the header size is checked against the recorded size, as in Part 1. Truncated
  13/16 files are padded; a padded view more than 25% black is skipped; any other size mismatch is
  skipped. A full-size pano whose normalized image has more than 5% exact black in its bottom or
  right 5% band loses its views (PR 231's rule).

### Cities

US Project Sidewalk deployments with GSV panos in the lab store. **Excluded entirely:** Columbia SC
(held-out test city), Rio Linda CA, Worcester MA (no deployment yet), all Taiwan and Zurich/Infra3D
deployments, every non-US city, and the two private Seattle study deployments (`validation-study`,
`crowdstudy`: no street file, and their streets are Seattle's, so one street could land in two
splits under two city keys). Evansdale IA has no panos. Store directories with no deployment in
`cities.json` (Cambridge MA, Kaysville UT, Sacramento CA) are not used.

### Sampling

- Per city, every eligible street (at least 2 selected panos) is put in a random order with
  `random.Random("20261214:<city>")`, and whole streets are taken in that order until the city's
  quota is reached.
- **Quotas:** water-filling over the views each city can give: every city gets min(available, q),
  with q as large as the target allows, and no city above 25% of the planned views.
- **Pool and target:** about 48,000 views planned and rendered (a 40,000 target with 20% headroom for
  skipped views). About **40,000** are sent: whole streets of the rendered pool in a seeded order
  (`random.Random(20261214)` over sorted `(city, street_edge_id)`), up to 40,000 views or until the budget
  rule below stops, whichever comes first. The pilot is the first ~500 views of that same order. Views not sent keep their split and
  can be sent later on another credit.

### Split rule (fixed before any Part 2 answer)

Per street, deterministic, the same for every city:

    u = int(sha256("ns-teacher-220:<city>:<street_edge_id>").hexdigest()[:8], 16) / 2**32
    split = train if u < 0.80, val if u < 0.90, else test

`<city>` is the store/census city id (e.g. `seattle-wa`): PS street ids are per city. Every view of a
street gets that street's split, so no street is in two splits. The split is recorded with every
view and answer (`split` column). A `bench` column marks streets that are in #203's Seattle sample,
#209's Laurens study or PR 231's Columbus sample, so a consumer can keep the existing benchmarks'
streets out of training; this file does not decide that (Jon's call).

### One panorama, one split (review 1 of PR 240, B1; added 2026-12-14, after the batch)

The split is per street, and one pano can be selected for two streets (parallel or duplicated edges
within 10 m of it), so a street-level split does not give a pano-level one. **15 sent panos (60 views:
30 train, 18 val, 12 test) serve streets in two splits** (9 train and val, 6 train and test); in the
rendered pool, 28 panos (112 views: 56 train, 24 val, 32 test). The split rule and every view's
`split` stay as registered. The fix is downstream, in the bake-off's training-set build:
`docs/nosidewalk-phase1-bakeoff.md` (branch `220-phase1-bakeoff`), section 4, "Exclusions from train
and val", rule 3: a pano keeps only the views of its highest-priority split, test, then val, then
train. `ns_teacher.one_pano_one_split_drops` implements that rule; on the sent views it drops **30 train
views and nothing else** (the same 30 whether it runs before or after the bench and `cannot_tell`
exclusions), on the pool 56 train views. `export` writes it as two derived columns,
`pano_multi_split` and `drop_one_pano_one_split`; the existing columns are unchanged.

**Sent views or the rendered pool (review 2 of PR 240, should-fix 1).** As registered, the rule reads
a pano's splits from the sent views only. For 8 more pool panos the train views were sent and the val
or test views were not: **16 sent train views** the rule keeps, on panos whose 16 unsent views are
10 test and 6 val (for 7 of the 8 panos the unsent views point within 20 degrees of a sent train
view). If those unsent views are labelled in a later round, they are near-copies of images this
round's students trained on, and the sent-view column changes for 16 rows after the train list was
pinned. `one_pano_one_split_drops(rows, pool=views)` reads the splits from the rendered pool
(`views.csv`) instead; `export` writes it as a fourth derived column,
`drop_one_pano_one_split_pool`. On the main run:

| rule 3 evaluated on | sent views dropped | of which train |
|---|---|---|
| sent views (default, as registered) | 30 | 30 |
| rendered pool (`pool=views`) | 46 | 46 |

The 46 include the 30. The helper's default is unchanged; which column the training set uses is the
bake-off's decision (D19 in `docs/nosidewalk-phase1-bakeoff.md`), not this file's.

### Bench views: the consumer must filter them (review 1 of PR 240, S1)

Nothing here removes `bench` views: **632 sent views are on bench streets (521 train, 41 val, 70 test)**,
550 in Columbus (all of them the same pano, street and side as a PR 231 view, 482 byte-identical) and
82 in Seattle. A consumer that ignores the column trains on the benchmarks' own streets, test streets
included. The bake-off drops every bench view from train and val (its section 4, exclusion rule 1;
provisional decision D1) and keeps the 70 test ones for teacher agreement only.

`bench` is per street. Two sent views (4 in the pool), both Columbus train, are on a non-bench street
but cut from a pano of PR 231's sample (it serves a PR 231 test street too). `export` adds a derived
`bench_pano` column: True for a view on a bench street or on any pano with a view in #203's Seattle
sample, #209's Laurens views or PR 231's Columbus sample (`ns_teacher.benchmark_panos`): 634 sent
views. `bench` itself is unchanged. The bake-off's 30 m buffer (rule 4) also removes those 2 views,
since a human-truth pano is at 0 m from itself.

### Budget and batches

- Spend is computed from each answer's `usage` at Sonnet 5.5 batch prices ($1 per M input tokens,
  $5 per M output tokens, half of list). The batch-level ledger is
  `docs/data/ns_teacher_220/batch_ledger.jsonl` (batch id, requests, tokens, USD).
- Before each batch is submitted: measured spend + in-flight batches at the measured USD per view
  x 1.15 + this batch's estimate must stay under the cap ($87).
- A pilot of about 500 views goes first; the rest is sized from its measured cost.

### Where the data lives

Private and per-pano data never enter the repo: views, per-view answers with pano ids, pano lists,
batch state and the call cache are under `runs/_teacher/` (gitignored) on JONFHOME, and the renders
under `/scratch/jonf/ns_teacher/` on recycle (not backed up). The repo holds code, this doc and
aggregates (`docs/data/ns_teacher_220/`).

## Part 1 results (2026-12-14)

Re-rendered: **332 of the 632 mis-framed views** (26 from full-size copies, 306 padded); **300 padded
views were skipped** as more than 25% black (most aim into the missing 112.5-180 deg band). One batch
(`msgbatch_01QY1oQUR9SLGjNi2ggfy5o6`, 332 succeeded, 0 errors), **$0.613**. Metrics are PR 231's,
recomputed by `ns_teacher.py fix-score` (2,000 street-bootstrap reps), Columbus test split.
`old` = PR 231 as published; `old_matched` = PR 231's answers on the corrected view set (the 300
skipped views removed), so `old_matched` vs `new` isolates the re-framing; `new` = corrected.

| test, Columbus | old | old_matched | new |
|---|---|---|---|
| faces / views | 720 / 2,073 | 645 / 1,855 | 645 / 1,855 |
| face AUC, primary (q75) | 0.949 [0.929, 0.965] | 0.940 [0.918, 0.960] | 0.941 [0.918, 0.960] |
| P / R at 0.28, primary | 0.973 / 0.626 | 0.959 / 0.630 | 0.961 / 0.650 |
| verdict, primary | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| face AUC, full vs present | 0.975 (FIT) | 0.968 (FIT) | 0.970 (FIT) |
| face AUC, partial vs present | 0.848 (UNFIT) | 0.837 (UNFIT) | 0.831 (UNFIT) |
| view AUC vs local truth | 0.978 [0.968, 0.985] (n 1,974) | 0.976 [0.966, 0.985] (n 1,766) | 0.977 [0.967, 0.985] (n 1,766) |
| view P / R at 0.28, local truth | 0.977 / 0.874 | 0.973 / 0.876 | 0.971 / 0.884 |
| #234 B2 min view: partial vs present | 0.895 | 0.876 | 0.873 |
| #234 B2 min view: partial vs present_clean | 0.968 | 0.945 | 0.940 |
| #234 B2 min view: full vs present_clean | 0.986 | 0.985 | 0.985 |

On the 303 re-rendered views with a local truth, view AUC is 0.985 (old framing) vs 0.986 (corrected).
**Reading:** re-framing moved nothing beyond noise (`old_matched` vs `new`: every AUC difference <= 0.006,
inside the CIs; the recalls at 0.28 moved up by 0.020 for faces and 0.008 for views). The visible drop from `old` comes from losing the 300 skipped views (fewer views per
face), not from the fix: Sonnet answered the mis-aimed, 22 deg-high views about as well, because they
still show the same side of the street. No PR 231 or #234 conclusion changes. The B2 min-view numbers
are point estimates, re-computed here from #234's definition (a side's lowest view score), not by #234's
script.

## Part 2 results (2026-12-14)

All dates are Pacific time; every batch ran 2026-12-14 16:41-20:15 PST (2026-12-15 00:41-04:15 UTC).

**Rendered** (recycle, 16 workers under `nice`, about 65 min): 47,824 views from 23,934 panos of 32 US
cities (planned: 48,034 views from 23,942 panos). 47,626 views from full-size store files, 198 padded and kept, 194 padded and skipped (> 25%
black), 14 skipped for another size mismatch, 2 for PR 231's edge-band rule. Truncated store files:
179 of Columbus's 1,028 planned panos (17.4%), 17 of the other 22,914 (0.07%, all Pittsburgh); 196 of
23,942 (0.8%) overall.

**Not in the batch:** Laurens IA, Juneau AK and Richmond VA, whose PS imagery is Mapillary (this batch is
GSV only, as PR 231 was; Laurens's GSV teacher views already exist from #209), and Evansdale IA (no panos).

**Sent:** 40,000 views, the first 40,000 of the seeded street order (whole streets except the last, cut by
view count: 2 of its 6 views were sent; the ~500-view pilot is its start): 123 batches including Part 1, every request `succeeded`, every `stop_reason` `end_turn`.
Answers: 27,639 yes, 12,204 no, 157 `cannot_tell` (83 of them in Teaneck). Splits of the sent views:
train 32,150, val 3,978, test 3,872; 632 sent views are on `bench` streets. Largest city share 4.5%:
17 cities sent 1,581-1,786 views each, ten 600-1,498 and five 84-274. The sent test split has no view in
2 of the 32 cities (Clifton NJ, Newport KY).

**Third-party photospheres:** 20 sent views (10 panos: 18 Knox, 2 Pittsburgh; 64-character pano ids,
7,680 or 6,720 px wide) are user-contributed photospheres, not Google's car imagery: 17 no, 2
`cannot_tell`, 1 yes. They are the only such views in the pool. No flag column marks them yet; a consumer
can find them by pano id length (64) and decide.

**Spend:** pilot (500 views) $0.924 measured, $0.00185 per view (PR 231's rate). **Total measured, Part 1
included: $74.534** (measured = each answer's `usage` at list batch prices, not a Console reading) (70.5 M input tokens, 0.80 M output tokens, at batch prices), against the $87 cap.
Per-city counts are in `docs/data/ns_teacher_220/teacher_summary.json`; the batch-level ledger is
`batch_ledger.jsonl`.

**Not sent:** 7,824 rendered views (the end of the street order). They keep their splits. They
were labelled the next day as a run of their own, `reserve` (below). Don't send them with `batch --run main`:
that would pay twice and rewrite main's pinned `answers.csv`, so it refuses once the reserve has batches.

## Reserve (D12, 2026-12-15)

Jon (D12): label the 7,824 rendered-but-unsent views with the same frozen request, as a reserve for a later
round, without touching the 40,000-view pool. `ns_teacher.py reserve-plan` takes main's `views.csv` minus
main's answered and sent views (split column unchanged); `batch --run reserve` sends them from
`runs/_teacher/reserve/` (own `batches.json`, cache, `answers.csv` and `batch_ledger.jsonl`, cap $16),
reading the JPEGs from main's `views/`.

- **Answered:** 7,824 of 7,824 (train 6,435, val 562, test 827): 5,422 yes, 2,368 no, 34 `cannot_tell`;
  every request succeeded, every `stop_reason` `end_turn`. 24 batches, listed in
  `docs/data/ns_teacher_220/reserve_batch_ledger.jsonl`.
- **Spend:** **$14.458** measured (13.7 M input, 0.15 M output tokens, batch prices). With main's ledger
  ($74.534), this task's total is **$88.992**, inside the approved $100.
- **Main unchanged:** sha256 of `main/answers.csv` (`0aa895a7…cfcc6`, the pinned value), `main/batches.json`,
  `main/views.csv` and main's `batch_ledger.jsonl` are identical before and after the reserve run.
- **Re-export the reserve before using it (correction, 2026-12-24).** Its `answers.csv` was written with
  `drop_one_pano_one_split_pool` read from the reserve's own 7,824 views, which misses a pano whose other views
  are in main. `export --run reserve` now reads main's `views.csv` (the full pool) and costs nothing. The other
  two split columns, `pano_multi_split` and `drop_one_pano_one_split`, still describe one run only: any
  training set that joins the two runs must apply rule 3 to the joined table. Nothing has used the reserve yet.
