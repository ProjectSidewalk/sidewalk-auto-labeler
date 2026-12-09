# Crosswalk send gate

`crosswalk_s4` fires on anything that looks like zebra paint. On Mapillary that includes the
capture vehicle's own roof, brick and paver sidewalks, stop text and stop lines, shadows and
parking stripes. The send gate is a second, independent model in front of submission: a
Crosswalk label goes to Project Sidewalk only when a semantic segmenter also sees crosswalk
paint where the label sits. CurbRamp is untouched.

Code: `crosswalk_gate.py` (torch-free: rule, gate file, verdicts),
`scripts/build_crosswalk_gate.py` (the GPU build step), `send_to_ps.py` (applies it and records
it), `DetectorSpec.send_gate` (`detectors/registry.py`). Tests:
`tests/test_crosswalk_gate.py`. Commands: [commands.md](commands.md#crosswalk-send-gate).

## The rule (`crosswalk_gate_v1`)

Frozen on Juneau on 2026-12-08 (overnight E1), then applied unchanged to the Rio Linda and
Richmond rating pages before Jon rated them.

- **Segmenter:** Mask2Former swin-large Mapillary Vistas,
  `facebook/mask2former-swin-large-mapillary-vistas-semantic` at revision
  `4772b6bf101d91f2534c106dc524d906aeb3c68a`. Crosswalk = Vistas classes 8 ("Crosswalk - Plain")
  and 23 ("Lane Marking - Crosswalk").
- **Views:** six 90° × 90° views at yaws 0, 60, …, 300, pitched −30°, 1024 × 1024 each, from the
  pano capped at 4096 px wide. Every crosswalk pixel of every view is projected into one
  2048 × 1024 pano-frame mask.
- **Keep** a Crosswalk detection iff a mask pixel lies within **0.02**, Euclidean in normalized
  (x, y), with x wrapped at the 360° seam.
- **No pixels** (the pano could not be fetched or read, after the build step's retries): the
  detection is **dropped**, on every source (Jon, 2026-12-08). The gate file lists every such
  pano, and the send refuses the gate until it is rebuilt or `--drop-ungated` is given (below).

The overnight E2 static rule (a capture-vehicle part fixed in the camera frame across a
sequence) is not part of the send path: once the segmenter has run it adds nothing, and Jon
chose to drop labels without pixels rather than fall back to it.

## The contract

- `scripts/build_crosswalk_gate.py runs/<name>` writes `crosswalk_gate.json` beside
  `results.jsonl` (`<stem>.crosswalk_gate.json` beside any other file). It holds one verdict per
  Crosswalk candidate (every stored Crosswalk detection at or above 0.23), plus the rule, the
  segmenter revision, the results file's sha256 and byte length, the software and device the
  distances came from (`environments`: torch, transformers, CUDA, GPU, dtype), and `no_pixels`:
  every pano it could not judge, with the reason. A retryable fetch failure is retried
  (`--fetch-retries`, default 3, with backoff) before a pano is listed there; the run ends by
  saying how many panos and sendable labels it could not gate. A pano without pixels is never
  reused from the build cache, so every re-run tries it again (fetching, or a completed
  `--store`). Retry before the first send: see "one set of verdicts" below.
- The gate file is **tracked in git** (whitelisted in `.gitignore`, like `position_check.json`):
  it is the record of which detections a gated campaign sent. Its build cache
  (`*.crosswalk_gate.json.cache.jsonl`) is not.
- `send_to_ps.py` refuses a Crosswalk send whose gate is missing, unreadable, malformed, built
  from another version of the file, built under another rule, or built at a higher floor than
  the send's `--min-confidence`. It drops every detection the gate drops, after the confidence,
  rig-mask and range-gate filters, and prints "Held back by the send gate" with the count. A
  detection the gate holds no verdict for (or holds one for another point) stops the run with
  an error; nothing of that line is sent or marked.
- **Panos without pixels.** A gate that lists any is refused unless `--drop-ungated` is given.
  With it, their labels are dropped, and the record's `crosswalk_gate.ungated_dropped` keeps
  the flag, the number of labels the sent lines lost (at the campaign's own floor, rig mask and
  range gate, recounted like `labels_submitted`), and those panos' ids. It is carried over when
  a later gate judges those panos after all. PS is insert-only, so a
  label dropped from a sent line is not sent later; rebuilding the gate first is the default.
- The submission record's campaign entry (the endpoint entry of a Crosswalk-only file,
  `types.Crosswalk` of a multi-type one) gains `crosswalk_gate`: the rule, radius, segmenter
  (id, revision, classes, views), the no-pixels policy, the gate file name and sha256, a digest
  of the keep/drop verdicts on the lines the record covers (`verdicts_sha256`,
  `verdicts_lines`), and the gate's counts. Labels are recounted through the same gate.
- **One campaign, one rule, one set of verdicts.** Resuming a campaign under another rule is
  refused, like a changed `--min-confidence`. A campaign is also bound to its gate's verdicts on
  **every line the results file had when the record was last written, sent or not**
  (`verdicts_sha256` over `verdicts_lines`). A gate file other than the recorded one (rebuilt
  after a gap-fill append, a retried fetch, or on another machine) resumes the campaign only if
  it judges all of those lines exactly as the recorded gate did; lines appended since the last
  write are free. A record without a digest, or without `crosswalk_gate` at all (sent before
  the gate existed, which reads as ungated), refuses a rebuilt gate. This whole-file binding is
  decision 10.
- **After a partial send** (a `--limit` canary, an interrupt) a rebuild must reproduce every
  verdict in the file, including on lines not yet sent. So retry fetches before the first send.
  When a resume is refused: if the results file is unchanged, restore the gate file the
  campaign was sent under (it is tracked in git) and resume with it, with `--drop-ungated` if
  it lists panos without pixels. After a gap-fill append, rebuild on the machine whose
  `crosswalk_gate.json.cache.jsonl` holds the earlier distances, so only the new panos are
  measured. A pano that has gained pixels since changes its verdict either way. Otherwise start a
  new campaign under a new name, or hand-check and use `--ignore-submission-guard`.
- `--no-crosswalk-gate` sends Crosswalk ungated and records `{overridden, reason}`. That is how
  a campaign sent before the gate (Juneau's -test campaign) is finished.
- A dry run applies a gate that loads (dropping its no-pixel labels) and otherwise previews
  ungated. Wherever a real run would refuse (no gate, no-pixel panos without the flag, another
  rule or other verdicts than the record's), it says so.
- A CurbRamp-only file is byte-identical to before (`tests/test_multitype_submit.py`'s pin).

## Evidence

### Juneau: where the rule was frozen (Jon's votes)

From the overnight E1 run: 79-label stratified random sample weighted to the 3,579 labels as
sent, bootstrap 95% intervals.

| Rule | Weighted precision [95%] | Real crosswalks kept | Labels kept |
|---|---|---|---|
| s4 as sent (≥ 0.23, rig mask, 5.625° range gate) | 0.722 [0.644, 0.785] | 1.00 | 3,579 |
| Gate, radius 0.02 | 0.958 [0.893, 1.0] | 0.967 [0.912, 1.0] | 2,411 |

The gate removed every voted capture-car roof (52), brick sidewalk (40), shadow (11), stair (6)
and parking stripe (5) label. The 0.02 radius was set on this city.

### Prospective: Rio Linda and Richmond (blind ratings, 2026-12-08)

The gate's verdict on every card of the two pages was committed before any rating (commit
`172c2ea` on `crosswalk-overnight-2026-12-08`; the freeze file is copied here, sha256
`0cd9d7f9…`). Jon rated the pages blind. "Unsure" cards are left out.

**Rio Linda** (Mapillary, Labpano truck; 90 cards stratified static / non-static, 89 decided):

| Rule | Precision [95%] | Cards | Real crosswalks kept | Labels kept (est.) |
|---|---|---|---|---|
| As sent | 0.049 [0.03, 0.30] | static 0/10, non-static 25/79 | 1.00 [0.87, 1.00] | 12,595 |
| **Gate** | **0.767 [0.59, 0.88]** | 23/30 kept are crosswalks | **0.92 [0.75, 0.98]** | ~747 |
| Mapillary-detection gate (reference) | 0.789 [0.57, 0.92] | 15/19 | 0.60 [0.41, 0.77] | ~473 |

Intervals are 95% Wilson, per stratum, combined by stratum weight (the scorer's docstring). The
as-sent interval is wide because the static stratum, 84% of the labels, is 0/10.

**The gate's precision here is measured on the non-static stratum only.** The gate kept none of
the 10 static cards, so the static stratum adds nothing to the estimate. The city-wide count of
labels the gate keeps, computed from every label rather than estimated from the page, is 1,018
(6.2 per 100 panos) against the page's ~747, so some kept labels do fall in the static
stratum, and their precision is unmeasured. The page's strata come from the sampling script's static rule
(tolerance 0.015, at least 3 frames, 15 m apart, in `sample_rio_linda_strat.json`), not from any
rule the send path applies. The 7 kept non-crosswalks are real road paint that looks like a crosswalk: two
striped speed bumps, a stop line, a stop line with STOP text, a green bike-lane crossing, YIELD
triangles and lane lines (Jon's notes in the ratings CSV). Every capture-car roof was dropped.

**Richmond** (Mapillary, several rigs; 80 cards, 74 decided):

| Rule | Precision [95%] | Cards | Real crosswalks kept | Labels kept (est.) |
|---|---|---|---|---|
| As sent | 0.635 [0.52, 0.74] | 47/74 | 1.00 [0.92, 1.00] | 34,947 |
| **Gate** | **1.00 [0.92, 1.00]** | 42/42 | **0.89 [0.77, 0.95]** | ~19,835 |
| Mapillary-detection gate (reference) | 1.00 [0.89, 1.00] | 30/30 | 0.64 [0.49, 0.76] | ~14,168 |

Intervals are 95% Wilson (one stratum). Of the 6 cards rated "unsure" (left out above), the
gate kept 1. All 27 false alarms on the page (capture-car roofs, brick and cobblestone roads, a bike lane, a
turn lane, driveway entrances, parking stripes) were dropped. 5 of 47 crosswalks were dropped
too; 4 of them sit just outside the radius (0.021 to 0.030). City-wide the gate keeps 19,213
labels (197.6 per 100 panos).

### Effect, city-wide (counts only)

Labels as sent → kept, labels per 100 panos in brackets (day 2 of the overnight run; no ratings
outside Juneau, Rio Linda and Richmond).

| City (rig) | As sent | Gate |
|---|---|---|
| Juneau (Trimble MX7, GoPro Max) | 3,579 (67.1) | 2,411 (45.2) |
| Rio Linda (Labpano truck) | 12,595 (76.5) | 1,018 (6.2) |
| Richmond (iSTAR, GoPro Max, others) | 34,947 (359.4) | 19,213 (197.6) |
| Honolulu (hmhtb) | 18,480 (160.7) | 9,473 (82.4) |
| Delavan WI (Ladybug) | 1,303 (29.4) | 955 (21.5) |
| Petersburg VA (TimmonsPavement) | 5,149 (42.6) | 3,759 (31.1) |

### This code reproduces the frozen gate

`scripts/build_crosswalk_gate.py` ported `vistas_pano_gate.py` (the script behind every number
above) and was run on 3 Rio Linda panos on an RTX 3070 (transformers 5.12.1, fp16), reading the
rating page's 4096-px JPEGs. It reproduced the frozen verdict on all 3 rated cards (2 kept, 1
dropped). Two distances matched to the 5th decimal; one moved from 0.01019 to 0.00847, both
inside 0.02. That is too few panos to bound how often a verdict can flip between machines; the
klone run that builds a real gate file is the larger check.

That check read the page's JPEGs (`--store`). The default path fetches each pano from its
source (`sources.<name>.fetch_pano`) and skips the frozen run's JPEG round trip. On the same 3
panos (all 21 Crosswalk candidates at or above 0.23, torch 2.8.0+cu126, transformers 5.12.1) it
flipped none of the 21 verdicts against the store path; where both distances were in reach they
differed by at most 0.0005. It has not been run on a whole city: that happens when klone builds
the first real gate file. The gate
file records the stack each distance came from, so a later rebuild elsewhere can be compared.

## Decisions

Numbered as in the PR description. Decided by Jon, 2026-12-08:

1. **No pixels: drop, on every source**, Mapillary included; no static-rule fallback. The build
   step retries failed fetches and reports how many labels it could not gate; the send refuses
   a gate with any such pano unless `--drop-ungated`, which is recorded. No pano lacked pixels
   in any city measured so far.
2. **Live cities:** the gate applies to new campaigns. Juneau's ungated -test campaign resumes
   only under `--no-crosswalk-gate`.
3. **The Mapillary-detection probe file stays out of the repo** (archived on the lab share); the
   reference rows reproduce only with `--probe`.
4. **The gate is required for Crosswalk on every source.** The segmenter step is
   source-agnostic, but all the evidence is Mapillary.

Still provisional:

5. **Adopt the gate** on the strength of the two prospective pages above.
6. **Radius 0.02**, as frozen on Juneau and applied unchanged to the prospective pages.
7. **The breaker** (a sequence-level quarantine flag from the overnight E2) is not built: as
   frozen on Juneau it trips 12–35% of sequences elsewhere.
8. **Where the build step runs:** klone GPU. Fetched pixels are not kept.
9. Every send remains per-operation and Jon's.

Decided by Jon after the closing check, 2026-12-08:

10. **A campaign is bound to the verdicts of the whole file** as of its last record write, not
    only of the lines it sent: a rebuilt gate must match on every label. It fails closed and is
    simple to state; the cost is that a rebuild after a partial send must reproduce every
    verdict (see "After a partial send"). The alternative, not built: bind only the sent lines
    (the sidecar's line set, which is what the recount reads), so a canary followed by a
    rebuild that changes unsent lines resumes.

## Not done

- `coverage_check.py`, `review_order.py` and `position_check.campaigns_for` replay a campaign
  without its send gate, so for a gated Crosswalk campaign they count the labels before the gate.
  Their "is the pano live" answers are unaffected (a gated pano is still sent, with fewer labels).
- No gate file has been built for a whole city with this code yet (klone is down until the
  evening of 2026-12-08), so the default fetch path is verified only when klone first builds one.

## Replication

```bash
# The two prospective tables (as sent and gate rows) from the committed evidence:
python scripts/crosswalk_gate_score.py --page rio_linda_strat --notes
python scripts/crosswalk_gate_score.py --page richmond --notes
# ...the Mapillary-detection reference rows need the per-card probe file (not committed;
# archived on the lab share, sha256 da69dd10...):
python scripts/crosswalk_gate_score.py --page richmond --probe <probe.json>

# Build a gate (GPU; re-run to retry panos it could not fetch) and preview the send:
python scripts/build_crosswalk_gate.py runs/<city>_crosswalk
python send_to_ps.py runs/<city>_crosswalk/results.jsonl --dry-run
```

## Where each number lives

| Number | Source |
|---|---|
| Rio Linda and Richmond precision, labels kept, real crosswalks kept, their intervals | `scripts/crosswalk_gate_score.py` over `docs/figures/crosswalk-send-gate/data/` |
| Jon's verdicts and notes | `data/ratings_rio_linda_strat.csv`, `data/ratings_richmond.csv` |
| Cards, strata, population counts | `data/sample_rio_linda_strat.json` (sha256 `d95cad20…`), `data/sample_richmond.json` (`6b4c15bc…`) |
| Gate verdicts frozen before rating | `data/e1_freeze_rating_pages_2026-12-08.json` (sha256 `0cd9d7f9…`; first committed as `172c2ea` on branch `crosswalk-overnight-2026-12-08`) |
| Mapillary-detection reference rows | per-card probe file, not committed; archived on the lab share (sha256 `da69dd10…`) |
| Juneau table, FP classes | branch `crosswalk-overnight-2026-12-08`: `docs/overnight_crosswalk_20261208/RESULTS.md` (E1), `e1_score.json`, `scripts/overnight_20261208/e1_score.py` |
| City-wide effect table | same branch: `docs/overnight_crosswalk_20261208/day2_city_table.json` (`S0` as sent, `S2` gate), `scripts/overnight_20261208/day2_city_table.py` |
| The rule's parameters | `crosswalk_gate.py` (`SEGMENTER`, `RADIUS`, `NO_PIXELS`); the freeze file's `rule` block |
| Richmond "unsure" card kept | `ratings_richmond.csv` + the freeze file (`e1_keep`) |
| 3070 parity (3 cards) | this PR's description; `scripts/build_crosswalk_gate.py` on 3 panos of the Rio Linda page |
