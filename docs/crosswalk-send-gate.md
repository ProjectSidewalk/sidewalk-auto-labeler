# Crosswalk send gate

`crosswalk_s4` fires on anything that looks like zebra paint. On Mapillary that includes the
capture vehicle's own roof, brick and paver sidewalks, stop text and stop lines, shadows and
parking stripes. The send gate is a second, independent model in front of submission: a
Crosswalk label goes to Project Sidewalk only when a semantic segmenter also sees crosswalk
paint where the label sits. CurbRamp is untouched.

Code: `crosswalk_gate.py` (torch-free: rule, static flags, gate file, verdicts),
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
- **No pixels** (the pano could not be fetched or read): on Mapillary, keep the detection unless
  it is **static**; on any other source, drop it.
- **Static** (a capture-vehicle part, fixed in the camera frame): across the detection's
  sequence, thinned to frames 20 m apart in capture order, at least 3 other frames, and at least
  10% of them, hold a stored Crosswalk detection within 0.010 of the same (x, y).

Once the segmenter has run, the static rule adds nothing: a static label the segmenter
corroborates passes, and one it does not is already dropped. The static rule only decides
panos without pixels.

## The contract

- `scripts/build_crosswalk_gate.py runs/<name>` writes `crosswalk_gate.json` beside
  `results.jsonl` (`<stem>.crosswalk_gate.json` beside any other file). It holds one verdict per
  Crosswalk candidate (every stored Crosswalk detection at or above 0.23), plus the rule, the
  segmenter revision, and the results file's sha256 and byte length.
- `send_to_ps.py` refuses a Crosswalk send whose gate is missing, unreadable, built from
  another version of the file, built under another rule, or built at a higher floor than the
  send's `--min-confidence`. It drops every detection the gate drops, after the confidence,
  rig-mask and range-gate filters. It prints "Held back by the send gate" with the count.
- The submission record's campaign entry (the endpoint entry of a Crosswalk-only file,
  `types.Crosswalk` of a multi-type one) gains `crosswalk_gate`: the rule, radius, segmenter
  (id, revision, classes, views), static fallback, gate file name and sha256, and the gate's
  counts. Labels are recounted through the same gate.
- **One campaign, one rule.** Resuming a campaign under another rule is refused, like a changed
  `--min-confidence`. The rule's identity is compared, not the gate file's hash. A record
  without `crosswalk_gate` (sent before the gate existed) reads as ungated.
- `--no-crosswalk-gate` sends Crosswalk ungated and records `{overridden, reason}`. That is how
  a campaign sent before the gate (Juneau, live on prod) is finished.
- A dry run applies a gate that loads; otherwise it previews ungated and says a real run would
  refuse.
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
| As sent | 0.049 [0.033, 0.066] | static 0/10, non-static 25/79 | 1.00 | 12,595 |
| **Gate** | **0.767 [0.613, 0.921]** | 23/30 kept are crosswalks | **0.92** | ~747 |
| Mapillary-detection gate (reference) | 0.789 [0.601, 0.978] | 15/19 | 0.60 | ~473 |

The city-wide count of labels the gate keeps, computed from every label rather than estimated
from the page, is 1,018 (6.2 per 100 panos). The page's estimate is lower because its 10 static
cards kept none. The 7 kept non-crosswalks are real road paint that looks like a crosswalk: two
striped speed bumps, a stop line, a stop line with STOP text, a green bike-lane crossing, YIELD
triangles and lane lines (Jon's notes in the ratings CSV). Every capture-car roof was dropped.

**Richmond** (Mapillary, several rigs; 80 cards, 74 decided):

| Rule | Precision [95%] | Cards | Real crosswalks kept | Labels kept (est.) |
|---|---|---|---|---|
| As sent | 0.635 [0.525, 0.746] | 47/74 | 1.00 | 34,947 |
| **Gate** | **1.00, Wilson [0.92, 1.0]** | 42/42 | **0.89** | ~19,835 |
| Mapillary-detection gate (reference) | 1.00, Wilson [0.89, 1.0] | 30/30 | 0.64 | ~14,168 |

All 27 false alarms on the page (capture-car roofs, brick and cobblestone roads, a bike lane, a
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

## Provisional choices (Jon's to confirm)

1. **Adopt the gate** on the strength of the two prospective pages above.
2. **No pixels:** static-only fallback on Mapillary (the plan's proposal); **drop** on GSV and
   Panoramax, where no static flag exists. No pano lacked pixels in any city measured so far.
3. **The static rule runs on Mapillary only.** It was frozen and checked on Mapillary rigs.
4. **The gate is required for Crosswalk on every source.** The segmenter step is
   source-agnostic, but all the evidence is Mapillary.
5. **Live cities:** the gate applies to new campaigns. Juneau stays as sent and resumes only
   under `--no-crosswalk-gate`.
6. **The breaker** (a sequence-level quarantine flag from the overnight E2) is not built: as
   frozen on Juneau it trips 12–35% of sequences elsewhere.

## Not done

- `coverage_check.py`, `review_order.py` and `position_check.campaigns_for` replay a campaign
  without its send gate, so for a gated Crosswalk campaign they count the labels before the gate.
  Their "is the pano live" answers are unaffected (a gated pano is still sent, with fewer labels).
- No gate file has been built for a whole city with this code yet (klone is down until the
  evening of 2026-12-08).
- The gate file is not tracked in git (it is per-run state under `runs/`). The submission record
  keeps its sha256.

## Replication

```bash
# The two prospective tables (as sent and gate rows) from the committed evidence:
python scripts/crosswalk_gate_score.py --page rio_linda_strat --notes
python scripts/crosswalk_gate_score.py --page richmond --notes
# ...the Mapillary-detection reference rows need the per-card probe file, which is not committed
# (whether Mapillary-derived outputs go into this repo is open):
python scripts/crosswalk_gate_score.py --page richmond --probe <probe.json>

# Build a gate (GPU) and preview the send:
python scripts/build_crosswalk_gate.py runs/<city>_crosswalk
python send_to_ps.py runs/<city>_crosswalk/results.jsonl --dry-run
```

## Where each number lives

| Number | Source |
|---|---|
| Rio Linda and Richmond precision, labels kept, real crosswalks kept | `scripts/crosswalk_gate_score.py` over `docs/figures/crosswalk-send-gate/data/` |
| Jon's verdicts and notes | `data/ratings_rio_linda_strat.csv`, `data/ratings_richmond.csv` |
| Cards, strata, population counts | `data/sample_rio_linda_strat.json` (sha256 `d95cad20…`), `data/sample_richmond.json` (`6b4c15bc…`) |
| Gate verdicts frozen before rating | `data/e1_freeze_rating_pages_2026-12-08.json` (sha256 `0cd9d7f9…`; first committed as `172c2ea` on branch `crosswalk-overnight-2026-12-08`) |
| Mapillary-detection reference rows | per-card probe file, not committed (sha256 `da69dd10…`) |
| Juneau table, FP classes | branch `crosswalk-overnight-2026-12-08`: `docs/overnight_crosswalk_20261208/RESULTS.md` (E1), `e1_score.json`, `scripts/overnight_20261208/e1_score.py` |
| City-wide effect table | same branch: `docs/overnight_crosswalk_20261208/day2_city_table.json` (`S0` as sent, `S2` gate), `scripts/overnight_20261208/day2_city_table.py` |
| The rule's parameters | `crosswalk_gate.py` (`SEGMENTER`, `RADIUS`, `STATIC`); the freeze file's `rule` block |
| 3070 parity (3 cards) | this PR's description; `scripts/build_crosswalk_gate.py` on 3 panos of the Rio Linda page |
