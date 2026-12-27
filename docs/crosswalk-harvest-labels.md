# Crosswalk harvest: training labels (#244)

`scripts/harvest_labels.py` builds crosswalk training labels for the training split of the
multi-rig Mapillary crosswalk harvest. `scripts/harvest_review_sheet.py` makes Jon's two rating
sheets. Commands: [commands.md](commands.md#crosswalk-harvest-training-labels).

The harvest hashed its plan (`PLAN.md`) before any scan or fetch. Section 4 of that plan gives the
positive, negative and empty rules. Everything marked **(dated decision)** below was set on
2026-12-16 after seeing count tables, never an image or a per-card outcome. These are implementation
decisions where the hashed rule is silent. Any later change is a dated amendment.

## Inputs

All inputs are read-only. Each is hashed into `MANIFEST.json`:

- Opus `cards.csv` and `panos.csv`;
- the Opus results (one verdict and one reason category per card);
- the training `records.jsonl` and `dets_s4.jsonl`;
- each area's `inventory.geojson`;
- `selection/sealed_ids.txt`;
- `PLAN.md`;
- the ratings export, when one is given.

The 512 x 1024 Vistas grids are listed in `VISTAS_SHA256SUMS`, and that file's hash goes in the
manifest.

The builder reads nothing in the sealed split. It refuses on any of these:

- a path with a `sealed` component;
- a record whose split is not `train`;
- a pano in the sealed id list.

## Rules as implemented

Constants:

- The sendable band is `GATE = 0.5 + 5.625/180` to `RIG = 0.5 + 49/180`, grid rows 272 to 395. These
  are the literals the cards were frozen with.
- Crosswalk paint is Vistas classes 1 and 2.
- Distances are in pano widths on both axes (y counts half) and wrap at the seam. These are also
  the trainer's matcher units.

### Positives

Positive = inventory feature AND (Vistas paint within 0.02 OR Opus `crosswalk`), localised by the
largest Vistas paint piece near the projection. Vistas-blank positives stay ignore in this stage.

- **Projections** are recomputed as the card builder made them: centroids within 25 m,
  `geo.ground_point_to_pano`, flat ground, 2.6 m, kept in the band. The builder refuses if the
  per-pano count differs from `panos.csv`, or if a carded projection's (x, y) differs from its card
  by more than 1e-9. The x difference wraps the seam (Jon, 2026-12-16), so 0.0 and 0.9999999999
  match.
  Projections that lost their card to the separation cap become ignore discs and seeds.
- **Paint within 0.02** means a paint cell centre within 20.48 grid px, on any row, as the frozen
  `vistas_xw_002` flag was computed. The builder recomputes the flag for every card and refuses on
  any mismatch.
- **Components** *(dated decision)*: 8-connected over all paint, joined across the seam (diagonals
  included), labelled before any clipping.
- **Largest:** among the components with a cell inside the 0.02 disc, the one with the most in-band
  cells. Ties go to the nearer component, then to the lower first cell.
- **Split** *(dated decision)*: the chosen component is split among every projection near it,
  carded or not. The split is a flat-cost watershed: a multi-source breadth-first flood,
  8-connected, wrapping the seam, from each projection's nearest component cell. Ties go to the
  earlier projection.
  - `scipy.ndimage.watershed_ift` is not used: with a flat cost it gives the whole component to the
    last marker.
  - The DINOv3 pilot's click-seeded split made that same call (`prep_gpu.paint_pieces`), so its
    multi-click components were probably not split. This is unchecked on its data.
- **Cap** *(dated decision)*: cells within 9 m of the projection on flat ground. The distance is
  closed-form in the image frame (range `2.6 / tan(dip)`, azimuth `(x - 0.5) * 360 deg`), so no pose
  enters. When the cap would empty the piece, the whole piece is kept. The manifest counts these as
  `diagnostics.cap_fallback_pieces`. The cap comes before the clip. A piece is a partial
  localisation of a crosswalk, not its extent: the Vistas paint usually covers only part of it.
- **Sliver fallback** *(dated amendment, Jon, 2026-12-16, after a blind image rating; under the
  earlier cap rule these cards were dropped)*: when the cap leaves 1 to 15 in-band cells of a
  share that has at least 16, the whole band-clipped share is kept instead, as for an emptied piece.
  The manifest counts these as `diagnostics.cap_sliver_fallback_pieces`. The blind rating covered
  54 of 88 cards across both fallbacks: emptied cap, whole piece kept, 38 of 38 on the same
  crosswalk; 1 to 15 cell in-band sliver, 16 of 16. A cap that keeps cells but none in the band was
  not rated and still gives no piece.
- **Clip:** the piece is clipped to the band last. Under 16 in-band cells, it is not a positive
  (`paint_no_piece`). The manifest splits these by where the cells were lost:
  `paint_no_piece_component_lt16` (the whole component has under 16 in-band cells),
  `paint_no_piece_share_lt16` (the split share has) and `paint_no_piece_cap_out_of_band` (the cap
  kept no in-band cell; replaces `paint_no_piece_cap_lt16`, which the sliver fallback retired).
- **Point** *(dated decision)*: the circular mean in x and mean in y of the piece's cell centres.
  When that point is off the piece, it snaps to the nearest piece cell. Every piece point x and
  ignore-box x edge is in [0, 1), also after rounding to 6 places. A card's own x is written as the
  card builder gave it, so one within 5e-7 of the seam can round to 1.0 (the trainer clamps it).

Known differences from the piece Jon rated in the blind side-by-side (20 to 10 for the Vistas piece
over SAM):

- a different Vistas map;
- seeds from inventory projections instead of clicks;
- "largest" in place of "nearest";
- the 16 px cut;
- the split above.

His lean supports a split, capped Vistas piece in general, not this exact piece.

### Outcomes

| Item | Condition | Outcome (`why`) |
|---|---|---|
| inv card | flag 1, qualifying piece, Opus crosswalk or unsure | positive (`inventory_paint`) |
| inv card | flag 1, qualifying piece, Opus not_crosswalk | ignore (`pending_review`) until Jon rates it: `crosswalk` makes a positive (`jon_review`); `not_crosswalk` gives `jon_not_crosswalk`, `cant_tell` gives `jon_cant_tell`, and an unrated card stays `pending_review` |
| inv card | flag 1, no qualifying piece | ignore (`paint_no_piece`) |
| inv card | flag 0, Opus crosswalk | ignore (`vistas_blank_positive`), listed for the next stage |
| inv card | flag 0, otherwise | ignore (`inventory_unconfirmed`) |
| uncarded projection | any | ignore (`uncarded_projection`); its share of a component is other paint |
| det / vis card | Opus not_crosswalk, not lane_marking or stop_line, flag 0 | negative (`opus_not_crosswalk`) unless demoted |
| det / vis card | Opus not_crosswalk with lane_marking or stop_line | ignore (`lane_or_stop`) |
| det / vis card | Opus not_crosswalk, flag 1 | ignore (`not_crosswalk_on_paint`) |
| det / vis card | Opus crosswalk | ignore (`crosswalk_no_inventory`), listed for the next stage |
| det / vis card | Opus unsure | ignore (`unsure`) |

An inv card never becomes a negative. The hashed rule names both det and vis cards as negative
candidates. Every vis card sits on paint, so in practice vis cards yield no negatives.

A det or vis card whose 0.02 disc touches a positive's component is marked
`on_positive_component`. It adds no RampNet ignore point, so it cannot carve into that positive's
disc.

**Negative demotions** *(dated decisions)*. These are checked in order; the first that holds turns
the negative into an ignore:

1. `negative_near_positive`: the negative is within 0.05 of a positive point, or its trainer disc
   (30 heatmap px, rounded centre, no wrap) touches a positive piece.
2. `negative_near_unresolved`: it is within 0.05 of any card that is not a final negative, or of
   any projection. *(Dated amendment, Jon, 2026-12-16: the strict reading.)* A candidate that one of
   these three rules demotes counts as "not a negative", so it demotes its own neighbours in turn.
   The builder repeats this in rounds until nothing changes. Each round tests every remaining
   candidate against the cards demoted before that round, so card order never matters, and the
   result is the one fixpoint. A cascaded demotion carries `demotion_round` (1, 2, ...).
3. `negative_disc_on_paint`: its trainer disc touches any paint.

"Within 0.05" is compared with a 2e-6 margin (rounding moves the metric by up to about 1.12e-6). Without it, a negative just outside 0.05 on raw floats
could round to just inside at 6 places and stop the export.

The builder re-asserts that every det and vis card is more than 0.03 from every projection, using
the full recomputed list. It uses the card builder's metric, which counts y in heights.

### Pano supervision

- **`empty`**: `empty_ok` (no paint below the horizon, E strata), no Opus `crosswalk` card and no
  in-band projection. In RampNet this is `dense_ignore`, with these ignore boxes:
  - one box for everything above the gate *(dated decision)*: `[0, 1, 0, 0.529296]`. The trainer boxes
    rows `floor(y_top * 512)` to `ceil(y_bottom * 512)`, so a `y_bottom` of the gate itself would also
    ignore row 272, the first in-band row. 271/512 rounds up to 0.529297 at 6 places, which reads as
    row 272 too, so `y_bottom` is 271/512 rounded down (amendment, PR 245 review 2);
  - a box of half-size 0.05 widths (so 0.1 in heights) around each unsure, lane or stop card;
  - the same box around each uncarded in-band crosswalk_s4 detection at conf >= 0.23 *(dated
    decision)*.

  Other ignores on an empty pano get no box. Their count is `diagnostics.empty_unboxed_ignores` in
  the manifest.

  A negative's disc overrides any box in the trainer. So a negative near an uncarded detection
  trains background over that detection too. Opus's 0.05 circle around the negative card covers it.
- **Demoted** *(dated decision)*: an `empty_ok` pano with an Opus `crosswalk` card or a projection
  becomes `sparse`, or `none` when it has no positive or negative.
- **`sparse`**: every other pano with a positive or a negative. Only the discs around its points
  train.
- **`none`**: teaches nothing. It is listed in `labels.jsonl` and not exported.

## Outputs (`--out`, never overwritten)

| File | What |
|---|---|
| `labels.jsonl` | Canonical. One line per training pano, sorted, sorted keys, floats to 6 dp. Fields: `pano_id`, `area`, `stratum`, `empty_ok`, `supervision`, `positives[]`, `negatives[]`, `ignores[]`. Card entries carry `card_id`, `kind`, `x`, `y`, `why`, Opus `verdict` and `reason_category`. Positives also carry `piece` and `piece_px`, plus the card's own point as `x_card` / `y_card`. Boxes carry `box`. |
| `pieces/<pano>.png` | uint8, 512 x 1024. 0 is nothing, 1..n is positive piece n, 255 is other paint. One per exported pano. |
| `held/<card>.png` | The candidate piece of each held card, 0 or 255, for sheet A. |
| `rampnet/<pano>.json` | RampNet#274 schema, mapped as in the table below. `pano_coord`, `capture_date`, `supervision.city`, `label_type`, `sources`, `point_ids` (`mlyh:<card_id>`) and `negative_ids` are metadata. |
| `items_mlyh.jsonl` | The DINOv3 pilot's items rows: `key` = `mlyh:<pano>`, `source` = `mly_harvest`, `role` = `harvest_pos` / `harvest_empty` / `harvest_neg`, `n_merged` = 1 per positive. `role` takes the first that holds: any positive, then empty, then neg. It does not partition panos by content: `harvest_pos` and `harvest_empty` panos can carry negatives too, so read the `neg` list and never filter negatives on `role`. |
| `next_stage_candidates.csv` | The `crosswalk_no_inventory` and `vistas_blank_positive` cards. |
| `VISTAS_SHA256SUMS`, `MANIFEST.json`, `SHA256SUMS` | Grid hashes. The manifest holds the builder's sha256, the sha256 of every repo file that decides the output (`builder.code_sha256`: the builder, `geo.py`, `detectors/`, `review_sheet.py`; recorded even outside git, where `commit` is null), constants, input hashes, library versions, the trainer gate, the held pieces' hash and the count table. `SHA256SUMS` covers every other output. `--check` refuses a changed, missing or unlisted file. |

RampNet field mapping:

| Class | `sparse` pano | `empty` pano |
|---|---|---|
| positive | `curb_ramp_points_normalized` | none |
| negative | `supervision.negative_points` | `supervision.negative_points` |
| ignore | `supervision.ignore_points`, only within 60 px of a positive point | `supervision.ignore_boxes` |

**60 px, not 30** *(dated amendment, 2026-12-16; the plan said 30 px)*. The trainer zeroes the cells of an
ignore point's 30 px disc that are nearer it than every positive. An ignore up to twice the disc radius
from a positive therefore still reaches into that positive's disc, and listing it costs nothing elsewhere.

`x_left > x_right` means a box wraps the seam. The trainer's discs do not wrap, so a point within
0.03 of x = 0 or 1 gets a truncated disc. Nothing special is done about this.

## Jon's rating sheets

Both sheets are offline pages built on the shared review-sheet module, with no look-around.

- **Sheet A, `harvest_j2_244`**: the held inventory cards. Each card shows the candidate piece
  outlined in magenta beside the same crop unmarked, with Opus's answer hidden. The crop is centred on
  the piece and widened to hold all of it. Each sheet id is `<card_id>.<piece hash>` (12 hex characters
  over the mask's bits). So the export's items hash, and every verdict's key, names the exact piece that
  was shown. The export feeds `--ratings`, and the builder refuses it unless its sheet slug and items
  hash match this build's held pieces (`counts.held_pieces_sha256_16`). A rating can therefore never
  apply to a piece that changed after the sheet was made. `sheet-a` on a rated build lists the same
  cards.
- **Sheet B, `harvest_j4_244`**: a simple random 50 of the `crosswalk_no_inventory` cards, seed
  `20261216-j4`, with the ids written before rendering. Each card shows the Opus card and its wide
  view. It estimates Opus precision on that stratum, with a Wilson 95% interval, and changes no
  label. `score` counts precision over `crosswalk` and `not_crosswalk` only; `cant_tell` is reported
  apart.

## Counts

From the two builds' `MANIFEST.json` `counts`. Both read the same 3,608 training panos, 7,532 cards
and 3,445 in-band projections. Build 2 differs from build 1 only by the sheet A ratings (`--ratings`).

**Supervision:**

| Mode | Build 1 | Build 2 |
|---|---|---|
| `sparse` | 1,344 | 1,375 |
| `empty` | 1,264 | 1,264 |
| `none` | 1,000 | 969 |

The `empty_ok` panos demoted to `sparse` or `none` (an Opus `crosswalk` card or a projection): 5.

**Positives:** build 1 has 1,850 (`inventory_paint`) on 1,142 panos. Build 2 has 1,926 (1,850
`inventory_paint` plus 76 `jon_review`) on 1,186 panos.

**Outcomes by `why` and kind (build 2):**

| Kind | Outcome | Count |
|---|---|---|
| inv | positive `inventory_paint` | 1,850 |
| inv | positive `jon_review` | 76 |
| inv | ignore `inventory_unconfirmed` | 796 |
| inv | ignore `vistas_blank_positive` | 447 |
| inv | ignore `paint_no_piece` | 255 |
| inv | ignore `jon_cant_tell` | 5 |
| inv | ignore `jon_not_crosswalk` | 2 |
| det | negative `opus_not_crosswalk` | 955 |
| det | ignore `crosswalk_no_inventory` | 1,824 |
| det | ignore `lane_or_stop` | 315 |
| det | ignore `unsure` | 89 |
| det | ignore `negative_near_unresolved` | 34 |
| det | ignore `not_crosswalk_on_paint` | 11 |
| det | ignore `negative_near_positive` | 2 |
| det | ignore `negative_disc_on_paint` | 2 |
| vis | ignore `crosswalk_no_inventory` | 689 |
| vis | ignore `lane_or_stop` | 81 |
| vis | ignore `not_crosswalk_on_paint` | 52 |
| vis | ignore `unsure` | 47 |
| uncarded projection | ignore `uncarded_projection` | 14 |
| uncarded detection | ignore `uncarded_detection` | 57 |
| band | ignore `far_band` | 1,264 |

In build 1 the 83 held inventory cards were `pending_review`; build 2's 76 + 5 + 2 replace them.

**Pieces:** `paint_no_piece` splits into `component_lt16` 240 and `share_lt16` 15
(`cap_out_of_band` 0). The emptied-cap fallback kept 60 pieces whole and the sliver fallback 28. Of
the flag-0 inventory cards, 563 have paint between 0.02 and 0.05 widths
(`diagnostics.inv_paint_002_005`). No ignore on an empty pano went unboxed.

**Held cards:** 83 inventory cards kept a qualifying piece under an Opus `not_crosswalk`.

**Negatives (955):**

- By reason: car roof 742, brick sidewalk 94, other 81, shadow 22, curb ramp 8, driveway 8.
- By rig (make and model): Point Grey Research Ladybug 517, GoPro Max 223, GoPro MAX2 138, Garmin
  VIRB 360 23, unknown 23, LG Electronics LG-R105 9, NCTECH iSTAR Pulsar 9, Trimble mx50 9, GoPro
  Fusion 2, MADV QJXJ01FJ 2.
- By sequence: 401 sequences, at most 20 negatives in one; the top five hold 20, 17, 16, 12 and 12.

**Trainer gate** (build 2): the pinned `train.py` validators accepted all 2,639 exported JSONs
(1,375 sparse, 1,264 `dense_ignore`).

## Hashes

| What | sha256 |
|---|---|
| `PLAN.md` | `06b37a9ab02c05513c9c8063d617edfdc545ece04ae13d60f71bc13f8db406ee` |
| `scripts/harvest_labels.py` (commit 19d7e79, merged as 15aa053) | `10636e89b679dc620b9052d0cc887c27b935af4da11b12fef379dea8d4d7a2ef` |
| Pinned RampNet `stage_two/train.py` | `476c56f77514735ac2a9d78faf40492378d24fda799e0dd4c723af5db501e7a6` |
| Build 1 `SHA256SUMS` | `cb7e272dcfd49f5e66dcbcebc22c02c56f8eb69033b4430a200278927783ca8a` |
| Build 2 `SHA256SUMS` | `d9c9f63501d907a389f455cb2ffa09075ec749624fa941d48989490cd097ee69` |
| Grids (`VISTAS_SHA256SUMS`, 3,608 grids) | `e088967bb7c96d0bd4a582e89309d3f7fbb2d04ac8041cfc76729d6eb6dd08cb` |
| Sheet A export (`harvest_j2_244`, items `f939ef72bef38545`) | `cc474dd6fe65416fd4b2b37a83b79cdbde70aef3f0423b92249843673ae0bc9b` |
| Sheet B export (`harvest_j4_244`, items `406e245835a5e8fc`) | `fb587b7306cae8abc09e066d2afaf9a37a005737b8d4ea2315158c9d906e8209` |
| Sheet B draw (`draw_j4.json`, pool `840f6e3d01f09c36`) | `ee33529a52b1cb5451a9e8169dfd18b6fba2b14853c8cf6c596c15e00428c74a` |

The builds ran from a `git archive` of 19d7e79, so each manifest's `builder.commit` is null; the
builder's sha256 and `builder.code_sha256` identify the code. `PLAN.md` was pinned on the command
line (`--expect-sha256 plan=...`). The input hashes (cards, panos, Opus results, records,
detections, each area's inventory, the sealed id list) are in each `MANIFEST.json`.

Archive: the lab file server, `crosswalk_gt/labels_244_2026-12-16`.

## Ratings

**Sheet A** (`harvest_j2_244`, the 83 held cards): crosswalk 76, not a crosswalk 2, can't tell 5. The
76 became positives (`jon_review`) in build 2.

**Sheet B** (`harvest_j4_244`, a seeded 50 of the 2,513 `crosswalk_no_inventory` cards): crosswalk
46, not a crosswalk 3, can't tell 1. Opus precision on that stratum is 46 / 49 = **0.939, Wilson 95%
[0.835, 0.979]**, with can't tell left out.

## Amendment L2 (dated 2026-12-16): promoting the paint-backed `crosswalk_no_inventory` cards (#247)

`scripts/harvest_promote.py` is a post-pass over a finished build. It writes label set **L2** = L1 plus
the cards it promotes. **L1** is build 2, unchanged. L2 is a second set, never a replacement, so the
two can be compared on the same held-out data. The rule was written down and hashed before any
promoted build existed. The clarifications below were settled after a review of the first spec and of
count tables only (no image, no per-card outcome). Commands:
[commands.md](commands.md#crosswalk-harvest-label-set-l2).

**Why a post-pass.** The builder's `MANIFEST.json` records the builder's own sha256 and `SHA256SUMS`
lists the manifest, so any edit to `harvest_labels.py` fails `--check` on every existing build. The
post-pass imports the builder's geometry and leaves it byte-identical. It refuses to run if any file in
the base's `builder.code_sha256` (the builder, `geo.py`, `detectors/`, `review_sheet.py`) differs from
the one that made the base build, or if the builder's constants differ from the base manifest's.

### Rule

A det or vis card is promoted (`why` `opus_no_inventory`) when all of these hold:

- (a) its L1 outcome is ignore `crosswalk_no_inventory`;
- (b) its frozen `vistas_xw_002` is 1 (paint within 0.02 widths of the card point);
- (c) it is not `on_positive_component` in L1 (read from the build, never recomputed);
- (d) the rater did not answer `not_crosswalk` or `cant_tell` for it on sheet B;
- (e) it yields a qualifying piece (below);
- (f) its piece is not near an L1 negative (below).

The detector's peak is never the label, and a detection is never required (a vis card has none).

**Localisation** is the builder's positive rule with the card point in place of the projection: the
component with the most in-band cells among those touching the card's 0.02 disc, split by the same
flat-cost watershed, the 9 m cap with both fallbacks, the band clip and the 16-cell floor. The positive
point is the piece's circular-mean centre, snapped onto the piece.

**Clarifications** (dated, before any promoted build):

- **Seeds.** A component's seeds are every L1 projection whose 0.02 disc touches it (as in L1), then
  every card meeting (a) to (c) whose disc touches it, the rater's rejected cards included. Projections
  come first in the builder's order, then cards by id; the order only breaks watershed ties. The
  shares of seeds that are not promoted are discarded, so no card inherits paint the rater rejected.
  (e) is evaluated after the split.
- **Near a negative.** A card whose piece point is within 0.05 (plus the builder's 2e-6 margin,
  seam-wrapped) of an L1 negative, or whose piece an L1 negative's trainer disc touches (tested with
  and without the seam wrap), stays ignore and is counted as `promotion_near_negative`. L1's
  separation tests the card point, not the piece centre, and the trainer disc (0.0293 widths) is
  smaller than 0.05, so without this an L1 negative could end up within the trainer's distance of a
  new positive. With it, the builder's `negative_near_positive` rule re-run over the L2 positives
  demotes nothing, which the post-pass asserts.
- **Order.** Promoted positives follow all L1 positives, in card id order. L1 positives keep their
  index, piece number and mask.
- **`on_promoted_component`.** `on_positive_component` keeps its L1 value. The new field marks det
  and vis ignores on a touched pano whose 0.02 disc touches a promoted piece's component; the RampNet
  export lists no ignore point for them, so an `unsure` card on a promoted crosswalk cannot carve into
  its disc.
- **Window.** The pre-registered 900 to 1,208 counts promoted cards, not merged positives. Outside it
  the build stops.
- **Labels file.** A card that is not promoted keeps every L1 field, `why` included (only
  `on_promoted_component` is added on touched panos). Its post-pass outcome is a row in
  `promotion_outcomes.csv`. So L2's `next_stage_candidates.csv` still lists the rejected and
  `paint_no_piece` candidates; a later stage joins it with `promotion_outcomes.csv`.
- **Sheet B.** Every drawn card must be rated; an unrated verdict refuses.

**Duplicates on one crosswalk: rule pending.** Measured on card points before the post-pass existed,
177 pairs of promotable cards lay within 0.05 of each other and 44 cards within 0.05 of an L1 positive.
On piece points (the `--counts-only` run below) these are 182 pairs (136 on one component) and 48
cards. The proposal sits behind two flags:

- `--merge-radius 0.05`: promoted cards on one component whose piece points chain within 0.05 become
  one positive (the union of their pieces, its point, `merged_card_ids` listing all; `n_merged` in
  the items row);
- `--l1-positive-radius 0.05`: a card whose piece point is within 0.05 of an L1 positive point stays
  ignore (`promotion_near_l1_positive`).

A build (`--out`) refuses unless both are given explicitly (`0 0` is the plain split), so no L2 is
made under a default while the rule is pending. `--counts-only` reads a missing radius as 0 and
reports the counts under both readings (`counts.promotion.scenarios` `plain` and `proposed`), plus four
diagnostics: promoted pairs within 0.05 (and how many share a component), promoted points within 0.05
of an L1 positive, components split among two or more candidate seeds, and candidates sharing a
component with a rejected seed. A merged point can move: one that lands within 0.05 (+2e-6) of an L1
negative, or within the L1-positive radius of an L1 positive, is counted
(`merged_points_near_negative`, `merged_points_near_l1_positive`), and a build refuses on either,
because the rule does not settle those cases.

`--counts-only` on build 2 (post-pass at commit 052fbce; every count was identical at 2204b43, which
lacked `merged_points_near_l1_positive`): 1,191 eligible cards, 35 `paint_no_piece` (28 component, 7 share), 0
`promotion_near_negative`, 0 candidates sharing a component with a rejected seed, 206 components split
among two or more candidate seeds.

| | Plain split | Proposed (0.05 / 0.05) |
|---|---|---|
| Promoted cards | 1,156 (716 det, 440 vis) | 1,108 |
| Promoted positives | 1,156 | 991 |
| Merged groups | 0 | 91 (208 cards) |
| `promotion_near_l1_positive` | 0 | 48 |
| Merged points near a negative | 0 | 0 |
| Merged points near an L1 positive | 0 | 0 |
| Panos touched | 595 | 581 |

Neither merged-point refusal would fire on build 2 under either reading.

### New outcomes

| Item | Condition | Outcome |
|---|---|---|
| det / vis card | (a) to (f) hold | positive (`opus_no_inventory`), appended after the L1 positives |
| det / vis card | (a) to (c), rated not a crosswalk / can't tell on sheet B | stays ignore; `jon_not_crosswalk` / `jon_cant_tell` in `promotion_outcomes.csv` |
| det / vis card | (a) to (d), no qualifying piece | stays ignore; `paint_no_piece` |
| det / vis card | (a) to (e), piece near an L1 negative | stays ignore; `promotion_near_negative` |
| det / vis card | (a) to (f), within the L1-positive radius (pending rule) | stays ignore; `promotion_near_l1_positive` |
| det / vis card | Opus `unsure`, `lane_or_stop`, `not_crosswalk_on_paint`, flag 0, or on an L1 positive's component | unchanged |
| pano | `none` with a promoted card | `sparse` |

### Inputs and assertions

Every input is pinned with `--expect-sha256` and recorded in L2's `MANIFEST.json`:

- the base build, by its `SHA256SUMS`, verified file by file before anything else is read;
- the sheet B export (file sha256) and its draw. The export must be `harvest_j4_244`, its items hash
  must equal its own ids' and the draw's, the draw's pool hash must equal the base build's own
  `crosswalk_no_inventory` ids, and its ids must be the seeded draw from that pool. A rated id outside
  the pool refuses;
- the dated amendment and clarification texts;
- `cards.csv`, `records.jsonl` and the sealed id list, which must hash to what the base build read;
  the grids are checked against the base build's `VISTAS_SHA256SUMS`.

The builder's sealed-split refusals stay. The post-pass refuses on any of these:

- an untouched pano whose labels line, piece map or RampNet JSON is not byte-identical to the base;
- an L1 positive whose fields, position in the list or piece mask changed;
- negatives that changed, or a negative the `negative_near_positive` rule would demote;
- a non-promoted card whose L1 fields changed beyond `on_promoted_component`;
- a supervision change other than `none` to `sparse` on a pano with a promoted card, or a changed
  `empty` set;
- a merged point near an L1 negative or an L1 positive;
- an existing `--out` (a dangling link included) or `<out>.partial`. The run claims `<out>.partial`
  with its own `mkdir` before reading anything, and on failure removes only that directory;
- a changed held-piece hash (sheet A would no longer bind);
- a `next_stage_candidates.csv` that is not the base's minus exactly the promoted cards;
- promoted cards outside the window.

Outputs are the builder's, plus `promotion_outcomes.csv`, `BASE_MANIFEST.json` and `BASE_SHA256SUMS`.
The manifest has `label_set: "L2"`, the post-pass's sha256 and `code_sha256` (itself plus every file the
builder lists), the base build's hashes, the rule constants in their own block and
`counts.promotion` (by kind, area and rig make and model). `--check` rebuilds and compares.

### Base build counts (build 2)

- `crosswalk_no_inventory` cards: 2,513.
- Promotable under (a) to (c): 1,195 (750 det, 445 vis) on 610 panos (416 `sparse`, 194 `none`); 1,191
  after the rater's 4 sheet B rejections.
- Not promotable: 1,148 on an L1 positive's component (904 det, 244 vis), 170 det cards with no paint.
- L1 has 1,926 positives.

### Sheet B by stratum

Split after the verdicts were seen (post hoc, small n):

| Stratum | Rated | Crosswalk | Not | Can't tell | Precision |
|---|---|---|---|---|---|
| Promotable, det | 16 | 14 | 2 | 0 | |
| Promotable, vis | 8 | 6 | 1 | 1 | |
| Promotable, total | 24 | 20 | 3 | 1 | 20 / 23 = 0.870, Wilson 95% [0.679, 0.955] |
| On an L1 positive's component | 25 | 25 | 0 | 0 | 1.0 |
| No paint (flag 0) | 1 | 1 | 0 | 0 | |

The amendment file's sha256 is `bac8ed6d1009a572037538b4138cc24c289e1fc8b0c14b6cf1112601ae517794`. The
clarification text is pinned at build time and recorded in L2's manifest.

> **TODO (after build 3):** the duplicate rule as decided, the promoted counts, L2's `SHA256SUMS`
> sha256 and its archive.
