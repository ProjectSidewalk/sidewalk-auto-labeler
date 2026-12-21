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

> **TODO (after the klone run, plan section 8):** fill from build 1's and build 2's
> `MANIFEST.json` `counts`.
> - Supervision per mode.
> - Positives and the panos that carry them.
> - Outcomes by `why` per kind, including each negative demotion's count and `paint_no_piece`.
> - The held cards that keep a qualifying piece.
> - Negatives by reason, by rig (make and model only) and by sequence concentration.
> - Unboxed ignores on empty panos.
> - The 0.02 to 0.05 paint diagnostic for flag-0 inventory cards.

## Hashes

> **TODO (after the klone run):**
> - `PLAN.md` sha256 and the `PLAN_HASHES.txt` entry for this builder.
> - Builder sha256 and repo commit.
> - Pinned `train.py` sha256.
> - `SHA256SUMS` sha256 for build 1 and build 2.
> - Sheet export sha256s.
> - Where the archive lives.

## Ratings

> **TODO (after Jon rates):**
> - Sheet A: verdict counts, and how many held cards became positives.
> - Sheet B: crosswalk / not / can't tell, and Opus precision with its Wilson 95% interval.
