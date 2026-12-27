# NoSidewalk stretch review sheet: design (#220)

**Status: built (PR 236): `scripts/ns_stretch_review.py`, `scripts/ns_stretch_render.py`; all 98 cards rated
and scored on 2026-12-14 (`docs/data/ns_stretch_220/score.json`; the result is "B1 results" in
`docs/nosidewalk-side-intervals-eval.md`).** The sections below are the design as approved. Written by Claude Fable 5.2
(`claude-fable-5-2`) on 2026-12-13, and revised that day after an independent review (Gemini 4 Neon; all 11
findings acted on). Section 14 lists the decisions that are Jon's.

This replaces the claude.ai artifact page that showed the 98 blind cards of **amendment B1** in
`docs/nosidewalk-side-intervals-eval.md` (branch `220-side-intervals-eval`, commit af685e0). B1 asks Jon whether
the stretches that the side-interval readout (`side_intervals.py`, PR 233) reports on Columbus sides really lack
a sidewalk. The artifact page confused him. The new tool is local HTML built by a script, loads nothing from
claude.ai, is a client of the shared review-sheet module (`scripts/review_sheet.py`, #222, PR 224), and follows
the local gallery of `docs/corner-gallery-243.md`.

## 1. What went wrong, and the fix for each

| # | Problem on the artifact page (98 cards, 283 photos) | Fix |
|---|---|---|
| 1 | 141 photos did not show the stretch (median 50 m from it, up to 405 m), yet looked like evidence. On 60 cards only one photo showed it. | Every photo is aimed at a point of the stretch. No context photos. |
| 2 | Photos were numbered along the street but shown stretch-first, so "Photo 2" came first. | One order: photos run from end A to end B, left to right, and are numbered in that order. |
| 3 | Every photo of a side used the side's average outward normal. In 47 of the 142 stretch photos the stretch's midpoint was more than 45° off the view axis: at the edge of the frame or outside it. | Each photo's heading is the bearing from its camera to its own aim point on the stretch. |
| 4 | The red band (the 3-10 m strip) ran off both edges of the frame, so it read as a stripe on the picture. | The strip is never drawn. Only its two ends are, as short lines across the side. |
| 5 | No way to look around. | The module's look-around, from the equirect of each photo's camera. |

## 2. The question and the unit

The unit stays the stretch, with one answer per card: **Between line A and line B, is there a sidewalk along
this side of the street?** Having the rater mark where the sidewalk starts and ends is not recommended (J1):
- B1's rule needs one thing per card: missing (part or all), present, or can't tell. Marked ends add nothing to it.
- A rater can place an end only as well as the photos locate it. A median of two cameras lie inside a stretch,
  and the marks are good to 2 m at best (sections 3, 4): too coarse to add to the eval's per-bin inventory comparison.
- More to do on each card means more to misread, which is how the first page failed.

Jon read card 1 photo by photo ("Photo 1 ... clearly has no sidewalk ... Photo 3: Clearly a sidewalk. So, what
option do I put"). With every photo on the stretch, the intro's answer is short: **some sidewalk, some missing**.

## 3. Photos: which panos, and how they are aimed

**Aim points first, then cameras.** A stretch of length L gets `n = clamp(1 + ceil(L / 12), 2, 5)` aim points on
the rated side at d = 6.5 m (the middle of the readout's 3-10 m strip, placed with `side_intervals.point_at`),
evenly spaced from `e` inside one end to `e` inside the other, `e = min(4 m, L / 4)`. Each aim point gets one
photo; the median stretch (21 m) gets 3. A card has no other photo, because any photo on it reads as evidence.

**Camera for an aim point.** The corner gallery's rule (a crop centred on the target, from the nearest panos),
carried from a point to a line:
- **Candidates** are the store panos that PR 231 counts as usable (in the store, with a heading, at least 4,096 px
  wide) and that were taken on this street: within 10 m of its centreline, projecting inside the segment, at most
  4 m toward the rated side (farther out it would stand in the strip), and not more than 3 m nearer to another
  street of `ground_grid.RefSegments` (a pano inside a junction is near both streets, and still counts).
- **Closest pairs first.** Repeatedly take the closest pair of an aim point without a photo and a candidate not
  yet used on the card, measured along the street, while a pair within 12 m remains. A pano that the model's
  views used counts as 3 m closer, so the rater sees the imagery the model saw wherever it is as good a vantage.
- **Leftovers.** An aim point still without a photo takes its nearest candidate, used or not, if that is within
  30 m of it; otherwise it gets none and the card is flagged. Photos that share a camera say so in the caption.
- **No newest-capture slot**, which the corner gallery has: the pano list has no capture dates (PR 231), and the
  model-pano preference stands in (J3). The rule reads no group and no model output, so it cannot unblind a card.

**Aim, order and names.** The heading is the bearing from the camera to its aim point, so that point lies on the
photo's vertical centre line. (For a camera within 4 m of the d = 6.5 m line, the point moves out to 4 m beyond
the camera: d = 8 m at most.) Every photo is square, 1,536 px, 90° wide, pitched -20°, with a flat pose, as
fusion uses. A is the end on the rater's left when facing the side: s0 on a left side (`RefSegments` side +1),
s1 on a right side. Photos are numbered 1 to n from A to B and shown in that order.

**Feasibility** (2026-12-13: scratch scripts over the pano and store lists that PR 231 pinned, sha256
`9f958be2...` and `412413d6...`; `plan` must recount). They hold each card's own street only, so the other-street
test is not applied; a stand-in (drop panos nearer to a perpendicular street at a segment end) moves 3 at most.
- 320 photos. Every aim point gets one, and 8 / 63 / 20 / 7 cards have 2 / 3 / 4 / 5. The camera is a median 3.2 m
  from its aim point along the street (p90 7.7, max 12.8) and 7.7 m in a straight line (max 17.7).
- 21 cards have one camera (each photo is that camera, turned), 28 have two, 49 more: 239 equirects in all. 97
  cards show a pano the model used. Both gates (section 4) are drawn on 88 cards, one on 9, none on 1.

## 4. Marking the stretch so that it reads as ground

**Two gates, never a band.** Gate A and gate B are the ends of the stretch. Each is a line on the ground across
the side, from d = 3 m to d = 12 m, with a 1.5 m post on it at d = 6.5 m, the letter at the post's top, and a
short arrow at its foot pointing into the stretch. A line across the kerb zone converges with the scene's own
perspective, as kerb joints and crosswalk stripes do, and it ends inside the frame. The old band did neither, nor
would a polygon over the strip (beside a 20 m stretch it is wider than the frame). A ring marks a point.

A gate is drawn in a photo only if the camera is within 12 m of it along the street, the gate is within 20 m of
the camera, and its post is in the frame. Its line is clipped in 3D to what lies in front of the camera, never
joined up from projected end points. A gate not drawn is left out, not clamped, and the caption says where it is.

**When the ground model is wrong.** The projection assumes a 2.6 m camera (`geo.DEFAULT_CAMERA_HEIGHT_M`, as the
eval; per-rig heights need a capture year) over flat ground in the rig's frame. That frame follows the road, so a
steady grade costs nothing. The ground model sets how far along its line of sight a mark sits and hardly touches
its bearing: a 3° tilt moves a mark sideways by camera height x tilt, about 0.15 m. So an error slides a mark
toward or away from the camera, and only the part of that slide that runs along the street misplaces a gate:

| What is wrong | The gate moves along the street by |
|---|---|
| A 2.0 m rig drawn as 2.6 m | 23% of the camera's along-street offset from the gate: nothing from beside it, 1.8 m from 8 m, 2.8 m from 12 m. |
| Ground at the gate out of the plane the car stands on (a crest or dip, camber, a banked verge) | An amount that grows with the square of the distance. For ground 2° off that plane as seen from the camera: 1.0-1.4 m from 8 m and 1.9-2.8 m from 12 m. At 3° from 12 m: up to 4.7 m. The post and line also float or sink. |
| Pano position or heading (a metre or two, a degree or two) | 1-2 m, and two cameras may disagree. |
| No camera near a gate | No mark. The caption says so, and the card is flagged `gate_missing`. |

So each cause alone keeps a gate within about 2 m when it is drawn from within 8 m along the street (138 of the
185 gates drawn) and within 3-5 m near the 12 m limit. The rubric's 2 m beside each gate covers the first case
only, so a card with a gate drawn only from beyond 8 m is flagged `gate_far` (46 cards carry a gate flag, and
`score` reports the shares without them). The limit stays at 12 m because at 8 m both gates would be drawn on 52
cards, not 88, and because the answer survives more error than the mark: a gate that is off adds or hides that
much ground at its own end. A stretch with no sidewalk cannot read as present that way, and a full sidewalk
reads as broken only if a gate is 5-7 m too far out (the 2 m plus the yardstick of section 7).
A **Show marks** box (key `m`) hides every mark. Marks have letters and a dark casing, not colour alone.

## 5. The minimap

Jon liked it, so it stays: an abstract diagram in local metres, with no map tiles. Four changes:
- **Zoomed to the stretch** (15 m beyond each gate, and farther where a camera stands farther out), with a 10 m
  scale bar. The old one drew the whole street, so card 2's 20 m stretch on a 280 m street hid under a camera dot.
- **Turned so the rated side is at the top**, A on the left, B on the right, like the photo row; a north arrow (J5).
- **Numbers sit on the stretch**, a bold line between gate ticks A and B. For photo k, a sight line runs from its
  camera dot to aim point k, where the number k is drawn. One camera can serve several photos, so dots have none.
- **Linked.** Each photo has its number as a badge; hovering over or focusing photo k highlights sight line k.
  The SVG has `role="img"` and a text label, and each caption says it in words ("aimed 4 m after A, 9 m away").

## 6. Look-around

The module's zoom view already runs a Pannellum look-around from `pano/<id>.js`. It needs the equirect, not a
wider crop (card 1's doubt was about what lies outside the frame), so `render` writes one per card and camera.
- It opens on the photo's view. `yaw` is Pannellum's own, counted from the equirect's centre column, which is the
  pano's compass heading: a bearing b is passed as b minus that heading. Pins A and B (Pannellum hot spots) stand
  at the gate posts, each with its distance ("B, 14 m"). A pin's bearing needs no ground model.
- On this sheet it loads on demand (a button, key `l`), not on opening the zoom view: the still photo is sharper
  (1,536 px across 90°, against 1,024) and carries the marks.
- The module records `looked_around` per card. All imagery is local and pinned by `images.sha256`: none is live.

## 7. Answers, button labels and the rubric

The stored values are B1's, so its rule reads them unchanged. Number keys rate and move on, as in the module.

| Key | Value | Button | Hint under the label |
|---|---|---|---|
| 1 | `present` | Sidewalk the whole way | nothing missing, short breaks aside |
| 2 | `missing_part` | Some sidewalk, some missing | a real piece of each, or only short pieces of both |
| 3 | `missing_all` | No sidewalk | none, short bits aside |
| 4 | `cant_tell` | Can't tell | hidden, unreadable, or the photos don't fit the map: say which in the note |

**Rubric v1** (`RUBRIC` in the script; on the page; its text and sha256 in `build.json` and in every export):
- A **sidewalk** is a paved walkway beside the street for people on foot. A shared-use path there counts.
- **Not a sidewalk:** grass, a worn dirt path (#220's decision), a paved shoulder, a bike lane, a parking lot, a
  driveway alone, a walk that only leads to a door. A driveway or curb ramp crossing a sidewalk does not break it.
- **Short pieces are ignored:** a break in the sidewalk, or a bit of sidewalk, shorter than the card's yardstick,
  and anything within 2 m of a gate. The yardstick, printed in the card's header, is 5 m (about a car length), or
  a third of the stretch, to the metre, if that is less (9 stretches are under 14 m: too short for 5 m of each).
- **Then:** only sidewalk is left: 1. Only missing ground is left: 3. Both are left, or nothing is (every piece
  was short): 2. So exactly one of 1, 2 and 3 fits any stretch. B1 set no minimum for "part" (J2).
- **Can't tell**, after looking around: the ground is hidden for most of the stretch (vehicles, plants, glare, a
  broken image); a surface may or may not be a sidewalk; or the photos or gates plainly do not fit the map.

## 8. Additions to the review-sheet module

The module shows one image and one panorama per card; a sheet that passes none of these behaves as it does today.
Not added: re-importing a verdicts file, and a repo copy of Pannellum (jsDelivr by hash: it needs the network once).

| Addition to `build_card_sheet` | For |
|---|---|
| A card's `views`: a list of `{img, alt, caption, pano_id, yaw, pitch, marks, pins}`. A card gives `img` (as now) or `views`. The zoom view opens on the photo clicked; `[` and `]` step through the card's photos. With `look_on_demand`, the look-around loads on request (section 6). | Several photos per card; the still photo first |
| A view's `marks`: polylines and labels in percent of the image, drawn by the module as an SVG overlay, with the Show marks box. | The gates. Geometry is computed in Python at build time; the page does none. |
| A view's `pins`: `{yaw, pitch, text}`, passed to Pannellum as hot spots. | A and B in the look-around |
| A card's `aside_html`: trusted HTML beside the verdict buttons. Elements with `data-rs-view="k"` highlight with photo k. | The minimap |
| `bind`: a string mixed into the items hash. This sheet passes the sha256 of the rater, the rubric, `cards.json` and `images.sha256`. | The storage key and the export change with the rater, the rubric, a card's content or an image, so no page inherits ratings made on another. |
| `export_meta`: a dict copied into the export as `meta`. | Rater, rubric, hashes |

## 9. Files, CLI and the verdicts file

```
runs/_review/ns_stretch_220/        default --bundle (every step takes one): ignored by `runs/**`, two levels down
  cards_key.json                    input: B1's key (sha256 e8724bb6d899d950...); read by plan and score only
  cards.json                        page data: allow-listed fields; no group, score, face id or pano id
  render_jobs.json                  which crops and equirects to cut from which pano (pano ids: private)
  img/c002_1.jpg  pano/c002_1.js    opaque names, so the page holds no pano id; images.sha256 is their manifest
  build.json  score.json            each step's commit, input hashes, parameters, rubric, counts, flags; aggregates
  index__jonf.html  verdicts__jonf.json   one rater's page, and that rater's export, moved here from downloads
docs/data/ns_stretch_220/           committed: copies of build.json and score.json (hashes, counts, aggregates)
python scripts/ns_stretch_review.py plan   --key <cards_key.json> --streets <streets.geojson.gz> \
                 --panos <panos.json> --store-list <store_list.txt> --store-dims <ns_dims.txt>
                 [--seen-before c001,...] [--practice]
python scripts/ns_stretch_review.py render --store <pano dir>     # or the worker on recycle (section 10)
python scripts/ns_stretch_review.py page   --rater jonf           # -> index__jonf.html; refuses changed images
python scripts/ns_stretch_review.py score  --rater jonf           # B1's rule; --interim for a partial file
```

- **No new randomness.** Cards, stretches, groups, ids and order are B1's draw (seed 20261212), read from the key.
  `plan` is deterministic. It refuses a bundle path that git would track, and inputs whose sha256 differs from
  the pins: PR 231's lists, and B1's key unless `--practice` (J6), which takes another key (6 dev-split stretches
  from B1's card builder, with its own seed) into another `--bundle` and marks it, so that `score` refuses it.
- **Verdicts** are the module's export, its seven keys unchanged, plus `meta`: `{rater, rubric_version,
  rubric_sha256, cards_sha256, images_sha256, tool_commit}`. `score`, the only step that joins verdicts to groups,
  checks `meta` and the items hash against `build.json` (to which `render` and `page` add the image hashes and
  the page's commit), not against the checkout. It refuses a mismatch, or an undecided card unless `--interim`.
- **Ratings already made on the artifact (a few cards): discard them and re-rate all 98** (J4). The page showed
  photos that were not of the stretch, and Jon answered card 2 from them. No score exists yet, so dropping them
  selects nothing, and `score` never reads them. It needs only the ids of the cards he had opened, which
  `--seen-before` records in `build.json` (from the artifact's saved answers, or by his account) and B3 lists.

## 10. Rendering: what, and where

Needed: about 320 crops (1,536 px, about 110 MB) and about 239 equirects (4,096 x 2,048, about 460 MB), from the
full-size store panoramas after `panorama.normalize_image`'s crop to 2:1. This design runs none of it.
- **Worker:** `scripts/ns_stretch_render.py`, numpy and Pillow only, importing nothing from the repo because the
  host has no checkout: the pattern of PR 231's `nosidewalk_columbus_render.py`, whose vendored crop and view
  geometry a `selftest` proves byte-equal to the repo's (required here too). If PR 231 has merged, extend it.
- **Where:** on `recycle`, which mounts the lab pano store read-only: one ssh master, one batch call, `nice`, at
  most 16 workers, output under `/scratch/jonf/`, pulled back as one tar, then removed. Nothing is written to the
  store. recycle is campus or OnNet only. `plan` needs no imagery, so its counts can be checked before rendering.

## 11. B1's rule stays scoreable

The implementation PR stacks on `220-side-intervals-eval` and adds **amendment B3** before the page is opened:

| B1 item | Change |
|---|---|
| Groups, draw, seed, stretches, card ids and order | None (the key is pinned by sha256) |
| Photos | Replaced: store panos nearest each aim point, aimed at the stretch, not only the side's own 2-3 views. The overlap flag, the context photos and the strip overlay are dropped. |
| Schematic, question | Schematic zoomed, turned and labelled; question reworded with the same meaning |
| Answers | The same four values. New labels, and rubric v1 with its yardstick and its 2 m beside each gate. |
| Missing share, Wilson interval, the 0.5 rule, calibration at 0.7 and 0.3, the precision re-score | None |
| Added, descriptive | Can't-tell count per group; shares without flagged cards (a photo missing, `gate_missing`, `gate_far`; `padded_photo` added with the padding, before rating); shares without the cards seen before |

## 12. Card 2, walked through

**Then.** c002 is a 20 m stretch on the west side. The page showed "Photo 2" first, with a red stripe, then two
faded photos taken about 84 m and 52 m beyond the stretch's ends. Jon saw a sidewalk in the last one and answered
"Missing along part". **Now**, by the feasibility run:
1. Under "Card 2 of 98 · about 20 m · west side · ignore pieces under 5 m" and the question come three photos,
   numbered 1, 2, 3 as shown. One usable pano lies within 20 m of this stretch, the one behind the old "Photo 2",
   so all three are that camera: turned left toward A, square on, turned right toward B. The captions say so.
2. Gate A stands in photo 1 and gate B in photo 3: a post with a line across the verge, drawn from 9-11 m along
   the street, so good to about 3 m (the card is `gate_far`). Photo 2 lies between them, and its caption says
   so. No stripe: "why does only one card have a red band" has nothing to ask about.
3. The minimap shows the stretch from A (left) to B (right), one camera dot, and three sight lines ending at 1, 2
   and 3. Nothing 50 m away is on the card. If a patch near B is unclear, `l` opens the look-around, with pins.
4. Jon answers for the ground between the posts: key 3, if it shows what he said of that camera's old photo.

## 13. Tests the implementation adds

Lean, per CLAUDE.md: what the score consumes, and the mistakes already made. No imagery, network or remote host.

| Area | What the tests pin |
|---|---|
| Geometry (the render worker) | A dot painted at a known bearing in a synthetic equirect lands on the predicted crop pixel and look-around `yaw`. A gate's plumb line does not move with the camera height. A gate line with an end behind the camera is clipped, not flipped. Crops match the repo's functions byte for byte (section 10). |
| Order and names | A is s0 on a left side and s1 on a right side. Photo numbers equal display order (problem 2 cannot recur). Every aim point lies on its photo's centre line (problem 3). |
| Camera rule, on a toy street | Cameras at 10 and 22 m with aim points at 4, 10 and 16 m give 10, 10, 22. The model-pano preference; a first photo from beyond 12 m; the 4 m side limit; a pano inside a junction; the 30 m cap. |
| Blindness and privacy | `cards.json` and the built page hold only allow-listed fields, and none of the key's groups, face ids or pano ids. The default bundle path is git-ignored, and `plan` refuses one that is not. |
| Scoring | A toy verdicts file reproduces B1's missing share, Wilson bounds, three-way reading and calibration flags. `cant_tell` is excluded. A wrong `meta`, an undecided card without `--interim` and a practice bundle are refused. The seen-before and flagged-card shares leave out the right cards. |
| Module | A `views` card renders with alt text and captions. `bind` changes the items hash and the storage key, so another rater, rubric or image set starts empty. `meta` is exported. |

## 14. Decisions for Jon

| | Decision | Recommendation |
|---|---|---|
| J1 | Unit: the whole stretch with four answers, or marked start and end? | The stretch (section 2). |
| J2 | A yardstick under which a break or a bit of sidewalk is ignored (5 m, or a third of a stretch under 14 m), and 2 m ignored beside each gate. B1 had no minimum. | Adopt as rubric v1. |
| J3 | Which imagery is the truth: panos near the stretch with the model's pano preferred, or the newest capture? No capture dates are in hand. | The former. Optionally approve a read-only pull of capture dates, to show in captions. |
| J4 | The few ratings made on the artifact. | Discard; re-rate all 98 in the same order; give `plan` the ids of the cards already opened, and report with and without them. |
| J5 | Minimap turned to match the photo row (with a north arrow), or north-up as before? | Turned. |
| J6 | A practice page first: 6 stretches from dev-split sides (never in B1), built by the same code with `--practice`, never scored. | Yes. Jon signs off the page, and the 12 m gate limit (section 4), before the 98 are opened. |
| J7 | The render on recycle (section 10): about 570 MB to scratch and back, with Jon on campus or OnNet. | Approve, after `plan`'s counts look right. |
| J8 | Commit `verdicts__jonf.json`? It holds card ids, answers and free-text notes, and no pano id or coordinate. | No: B1 says only aggregates are committed. Commit `score.json` with the file's sha256; Jon archives the bundle. |
| J9 | Amendment B3 (section 11) and rubric v1 (section 7), as text. | Approve both before the page is opened. |
