# NoSidewalk teacher labels for option B (#220 Phase 1), and the Columbus re-frame fix

Status: written 2026-12-14, before any Part 2 batch returned. Results are appended below.

Approval: Jon Froehlich (2026-12-14), up to **$100 of the claude20 Console org's API credit** (grant
expires 2026-12-18 00:00 UTC). This task's hard cap is **$60 of measured spend** (lowered from $95 on 2026-12-14 so the credit can be shared with the crosswalk work), Part 1 included.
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
  326 local views came from full-width local copies (16,384 or 5,760 px wide, none 13,312).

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
  call, fetched 2026-12-15 (url, sha256 and time beside each copy). Open streets of way type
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
  skipped views). After the cap fell to $60, about **27,000** are sent: whole streets of the rendered pool
  in a seeded order (`random.Random(20261214)` over sorted `(city, street_edge_id)`), until the budget rule
  below stops. The pilot is the first ~500 views of that same order. Views not sent keep their split and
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

### Budget and batches

- Spend is computed from each answer's `usage` at Sonnet 5.5 batch prices ($1 per M input tokens,
  $5 per M output tokens, half of list). The batch-level ledger is
  `docs/data/ns_teacher_220/batch_ledger.jsonl` (batch id, requests, tokens, USD).
- Before each batch is submitted: measured spend + in-flight batches at the measured USD per view
  x 1.15 + this batch's estimate must stay under the cap ($60).
- A pilot of about 500 views goes first; the rest is sized from its measured cost.

### Where the data lives

Private and per-pano data never enter the repo: views, per-view answers with pano ids, pano lists,
batch state and the call cache are under `runs/_teacher/` (gitignored) on JONFHOME, and the renders
under `/scratch/jonf/ns_teacher/` on recycle (not backed up). The repo holds code, this doc and
aggregates (`docs/data/ns_teacher_220/`).
