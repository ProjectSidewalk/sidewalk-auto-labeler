# NoSidewalk stretch review sheet: design (#220)

**Status: design only.** Nothing here is built, rendered or rated. Written by Claude Fable 5.2
(`claude-fable-5-2`) on 2026-12-13. Section 14 lists the decisions that are Jon's.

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

The unit stays the stretch, with one answer per card:

> **Between line A and line B, is there a sidewalk along this side of the street?**

Having the rater mark where the sidewalk starts and ends instead is not recommended (J1):
- B1's rule needs one thing per card: missing (part or all), present, or can't tell. Marked ends add nothing to it.
- A rater can place an end only as well as the photos locate it. A median of two cameras lie inside a stretch,
  and the marks are good to 2 or 3 m (sections 3, 4): too coarse to add to the eval's per-bin inventory comparison.
- More to do on each card means more to misread, which is how the first page failed.

Jon read card 1 photo by photo ("Photo 1 ... clearly has no sidewalk ... Photo 3: Clearly a sidewalk. So, what
option do I put"). With every photo on the stretch, the intro's answer is short: **some sidewalk, some missing**.

## 3. Photos: which panos, and how they are aimed

**Aim points first, then cameras.** A stretch of length L gets `n = clamp(1 + ceil(L / 12), 2, 5)` aim points on
the rated side at d = 6.5 m (the middle of the readout's 3-10 m strip, placed with `side_intervals.point_at`),
evenly spaced from `e` inside one end to `e` inside the other, `e = min(4 m, L / 4)`. Each aim point gets one
photo; the median stretch (21 m) gets 3. A card has no other photo, because any photo on it reads as evidence.

**Camera for an aim point.** This is the corner gallery's rule (a crop centred on the target, from the nearest
panos), carried from a point to a line:
- Candidates are the store panos that PR 231 counts as usable (in the store, with a heading, at least 4,096 px
  wide), whose nearest street in `ground_grid.RefSegments` is this street, within 10 m of its centreline.
- Take the candidate nearest the aim point along the street that no earlier photo of the card uses, if one is
  within 12 m. A pano that the model's views used is preferred when it is at most 3 m farther, so the rater sees
  the imagery the model saw wherever it is as good a vantage.
- Otherwise reuse the nearest camera, turned toward this aim point, if the aim point is within 30 m of it (the
  caption says "same camera, turned"). Otherwise the aim point gets no photo, and the card is flagged.
- The corner gallery also gives the newest capture a slot. That cannot run here: the deployment's pano list has
  no capture date (PR 231). The preference above stands in for it (J3).
- The rule is the same for every group and reads no model output, so the choice of photos cannot unblind a card.

**Aim, order and names.** The heading is the bearing from the camera to its aim point, so that point lies on the
photo's vertical centre line. (For a camera within 4 m of the d = 6.5 m line, the point moves out to 4 m beyond
the camera.) Every photo is square, 1,536 px, 90° wide, pitched -20°, with a flat pose, as fusion uses. A is the
end on the rater's left when facing the side: s0 on a left side (`RefSegments` side +1), s1 on a right side.
Photos are numbered 1 to n from A to B and shown in that order, which is also left to right inside each photo.

**Feasibility** (2026-12-13: a scratch script over the pano list and store list that PR 231 pinned, sha256
`9f958be2...` and `412413d6...`; it tests each card against its own street only, so `plan` must recount). The
store is sparse: a median of 2 usable panos lie inside a stretch, and 39 cards have one. Under the rule above:
- 320 photos. Every aim point gets one, and 8 / 63 / 20 / 7 cards have 2 / 3 / 4 / 5. The camera is a median 4.0 m
  from its aim point along the street (p90 8.8, max 12.8) and 8.0 m in a straight line (max 17.7).
- 22 cards have one camera (each photo is that camera, turned), 30 have two, 46 more: 234 equirects in all. 97
  cards show a pano the model used (on c041 nearer cameras win). c035, whose own views miss its stretch, gets 2.
- Both gates (section 4) are drawn on 87 cards, one on 10, none on 1 (a 33 m stretch with one camera).

## 4. Marking the stretch so that it reads as ground

**Two gates, never a band.** Gate A and gate B are the ends of the stretch. Each is a line on the ground across
the side, from d = 3 m to d = 12 m; a post on that line at d = 6.5 m (where the minimap draws the stretch), 1.5 m
tall, with the letter at its top; and a short arrow at the post's foot, pointing along the street into the
stretch. A line across the kerb zone converges with the scene's own perspective, as kerb joints and crosswalk
stripes do, and it ends inside the frame. The old band did neither. A polygon over the strip would fail the same
way (beside a 20 m stretch, the strip is wider than the frame), and a ring marks a point, not a length.

A gate is drawn in a photo only if the camera is within 12 m of it along the street, the gate is within 20 m of
the camera, and its post is in the frame. Otherwise it is left out, not clamped (as `geo` drops far rays), and
the caption says where it is: "B is about 15 m to the right, too far to mark", or "A is off the left edge".

**When the ground model is wrong.** The projection assumes flat ground and a 2.6 m camera
(`geo.DEFAULT_CAMERA_HEIGHT_M`, as the eval; per-rig heights need a capture year). A mark's bearing from the
camera needs only the pano's position and heading. The ground model sets only how far along that line of sight
the mark sits. So an error slides a mark toward or away from the camera, never sideways:

| What is wrong | What the rater sees | Why the card stays usable |
|---|---|---|
| Camera height (a 2.0 m rig), rig tilt, a road that is not level | The gate about a quarter of its distance nearer or farther. From a camera beside the gate that is across the street, which is harmless. From a camera up or down the street it is along the street: about 3 m at the 12 m limit. | The rubric ignores 2 m beside each gate and gaps under 5 m (section 7). |
| The ground beside the road rises or falls | The post and line float above the ground or sink into it. From a camera beside the gate they keep their place along the street. | The intro says the gates are approximate. |
| Pano position or heading (a metre or two, a degree or two) | The gate 1-2 m along the street, and two cameras may disagree. | The same tolerance. |
| No camera near a gate | No mark for that gate. | The caption says so. The card is flagged `gate_missing` and reported apart. |

A **Show marks** box (key `m`) hides every mark. Marks have letters and a dark casing, not colour alone.

## 5. The minimap

Jon liked it, so it stays: an abstract diagram in local metres, with no map tiles. Four changes:
- **Zoomed to the stretch** (15 m beyond each gate), with a 10 m scale bar. The old one drew the whole street, so
  card 2's 20 m stretch on a 280 m street was hidden under a camera dot.
- **Turned so the rated side is at the top**, A on the left and B on the right, like the photo row. A north arrow
  and the header's "west side" keep the compass (J5).
- **Numbers sit on the stretch**, a bold line between gate ticks A and B. For photo k, a sight line runs from its
  camera dot to aim point k, where the number k is drawn. One camera can serve several photos, so dots have none.
- **Linked.** Each photo has its number as a badge; hovering over or focusing photo k highlights sight line k.
  The SVG has `role="img"` and a text label, and each caption says it in words ("aimed 4 m after A, 9 m away").

## 6. Look-around

The module's zoom view already runs a Pannellum look-around from `pano/<id>.js`. It needs the equirect, not a
wider crop: card 1's doubt was about what lies outside the frame, in any direction. So `render` also writes one
4,096 x 2,048 equirect per card and camera (about 234 files of about 2 MB).
- It opens at the photo's heading and pitch. Pins A and B (Pannellum hot spots) stand at the gate posts, each
  with its distance ("B, 14 m"). A pin's bearing is exact at any range.
- On this sheet it loads on demand (a button, key `l`), not on opening the zoom view: the still photo is sharper
  (1,536 px across 90°, against 1,024) and carries the marks.
- The module records `looked_around` per card. All imagery is local and pinned by `images.sha256`: none is live.

## 7. Answers, button labels and the rubric

The stored values are B1's, so its rule reads them unchanged. Number keys rate and move on, as in the module.

| Key | Value | Button | Hint under the label |
|---|---|---|---|
| 1 | `present` | Sidewalk the whole way | no gap of 5 m or more between A and B |
| 2 | `missing_part` | Some sidewalk, some missing | at least 5 m with a sidewalk and at least 5 m without |
| 3 | `missing_all` | No sidewalk | no piece of 5 m or more |
| 4 | `cant_tell` | Can't tell | hidden, unreadable, or the photos don't fit the map: say which in the note |

**Rubric v1** (`RUBRIC` in the script; on the page; its text and sha256 in `build.json` and in every export):
- A **sidewalk** is a paved walkway beside the street for people on foot. A shared-use path there counts.
- **Not a sidewalk:** grass, a worn dirt path (#220's decision), a paved shoulder, a bike lane, a parking lot, a
  driveway alone, a walk that only leads to a door. A driveway or curb ramp crossing a sidewalk does not break it.
- **5 m is about a car length.** Shorter gaps, and the 2 m beside each gate, are ignored. That absorbs the marks'
  error (section 4). B1 set no minimum for "part" (J2).
- **Can't tell**, after looking around: the ground is hidden for most of the stretch (vehicles, plants, glare, a
  broken image); a surface may or may not be a sidewalk; or the photos or gates plainly do not fit the map.

## 8. Additions to the review-sheet module

The module shows one image and one panorama per card. A sheet that passes none of these behaves as it does today.

| Addition to `build_card_sheet` | For |
|---|---|
| A card's `views`: a list of `{img, alt, caption, pano_id, yaw, pitch, marks, pins}`. A card gives `img` (as now) or `views`. The zoom view opens on the photo clicked; `[` and `]` step through the card's photos. With `look_on_demand`, the look-around loads on request (section 6). | Several photos per card; the still photo first |
| A view's `marks`: polylines and labels in percent of the image, drawn by the module as an SVG overlay, with the Show marks box. | The gates. Geometry is computed in Python at build time; the page does none. |
| A view's `pins`: `{yaw, pitch, text}`, passed to Pannellum as hot spots. | A and B in the look-around |
| A card's `aside_html`: trusted HTML beside the verdict buttons. Elements with `data-rs-view="k"` highlight with photo k. | The minimap |
| `bind`: a string mixed into the items hash. | The storage key and the export change when a card's content changes, not only its id, so a rebuilt page cannot inherit ratings. |
| `export_meta`: a dict copied into the export as `meta`. | Rater, rubric, hashes |

## 9. Files, CLI and the verdicts file

```
runs/_review/ns_stretch_220/        the bundle: ignored by `runs/**` (two levels down, past the `runs/*/` re-includes)
  cards_key.json                    input: B1's key (sha256 e8724bb6d899d950...); read by plan and score only
  cards.json                        page data: allow-listed fields; no group, score, face id or pano id
  render_jobs.json                  which crops and equirects to cut from which pano (pano ids: private)
  img/c002_1.jpg  pano/c002_1.js    opaque names, so the page holds no pano id; images.sha256 is their manifest
  build.json  score.json            tool commit, input hashes, parameters, rubric, counts, card flags; aggregates
  index__jonf.html                  the page for one rater
  verdicts__jonf.json               that rater's export, moved here from the downloads folder
docs/data/ns_stretch_220/           committed: copies of build.json and score.json (hashes, counts, aggregates)
python scripts/ns_stretch_review.py plan   --key <cards_key.json> --streets <streets.geojson.gz> \
                                           --panos <panos.json> --store-list <store_list.txt>
python scripts/ns_stretch_review.py render --store <pano dir>     # or the worker on recycle (section 10)
python scripts/ns_stretch_review.py page   --rater jonf           # -> index__jonf.html; refuses changed images
python scripts/ns_stretch_review.py score  --rater jonf           # B1's rule; --interim for a partial file
```

- **No new randomness.** Cards, stretches, groups, ids and order are B1's draw (seed 20261212), read from the key.
  `plan` is deterministic, and refuses inputs whose sha256 differs from PR 231's or a bundle path git would track.
- **Verdicts** are the module's export, its seven keys unchanged (each card holds `{verdict, note,
  looked_around}`), plus `meta`: `{rater, rubric_version, rubric_sha256, cards_sha256, images_sha256,
  tool_commit}`. `score` is the only step that joins them to groups. It refuses a file whose `meta` does not
  match the bundle, or one with an undecided card unless `--interim`. Whether the file is committed is J8.
- **Ratings already made on the artifact (a few cards): discard them and re-rate all 98** (J4). The page showed
  photos that were not of the stretch, and Jon answered card 2 from them. No score exists yet, so dropping them
  selects nothing. Kept unread in `superseded/` if exportable; `score` adds B1's shares without those cards.

## 10. Rendering: what, and where

Needed: about 320 crops (1,536 px JPEG, about 110 MB) and about 234 equirects (about 450 MB), cut from the
full-size store panoramas after `panorama.normalize_image`'s crop to 2:1. This design runs none of it.
- **Worker:** `scripts/ns_stretch_render.py`, numpy and Pillow only, with no import from the repo. It runs
  unchanged on recycle, and the builder and the tests import the same file, so there is one implementation.
- **Where:** on `recycle`, which mounts the lab pano store read-only and holds the existing Columbus renders: one
  ssh master, one batch call, `nice`, at most 16 workers, output under `/scratch/jonf/`, pulled back as one tar
  into the bundle, then removed. Nothing is written to the store. recycle is campus or Husky OnNet only, so Jon
  must be on one of them. `plan` needs no imagery, so its counts and flags can be checked before any rendering.

## 11. B1's rule stays scoreable

The implementation PR stacks on `220-side-intervals-eval` and adds **amendment B3** to the eval doc, committed
before the page is opened:

| B1 item | Change |
|---|---|
| Groups, draw, seed, stretches, card ids and order | None (the key is pinned by sha256) |
| Photos | Replaced: store panos nearest each aim point, aimed at the stretch, not only the side's own 2-3 views. The overlap flag, the context photos and the strip overlay are dropped. |
| Schematic, question | Schematic zoomed, turned and labelled; question reworded with the same meaning |
| Answers | The same four values. New labels, and rubric v1 with its 5 m rule. |
| Missing share, Wilson interval, the 0.5 rule, calibration at 0.7 and 0.3, the precision re-score | None |
| Added, descriptive | Can't-tell count per group; shares without flagged cards; shares without the cards seen before |

## 12. Card 2, walked through

**Then.** c002 is a 20 m stretch on the west side. The page showed "Photo 2" first, with a red stripe, then two
faded photos taken about 84 m and 52 m beyond the stretch's ends. Jon saw a sidewalk in the last one and answered
"Missing along part". **Now**, by the feasibility run:
1. Under "Card 2 of 98 · about 20 m · west side" and the question come three photos, numbered 1, 2, 3 as shown.
   The store has one usable pano within 20 m of this stretch, the one behind the old "Photo 2", so all three are
   that camera: turned left toward A, square on, turned right toward B ("Photo 3 of 3: same camera, turned").
2. Gate A stands in photo 1 and gate B in photo 3: a post with a line across the verge. Photo 2 lies between
   them, and its caption says so. No stripe: "why does only one card have a red band" has nothing to ask about.
3. The minimap shows the stretch from A (left) to B (right), one camera dot, and three sight lines ending at 1, 2
   and 3. Nothing 50 m away is on the card. If a patch near B is unclear, `l` opens the look-around, with pins.
4. Jon answers for the ground between the posts: key 3, if it shows what he said of that camera's old photo.

## 13. Tests the implementation adds

Lean, per CLAUDE.md: what the score consumes, and the mistakes already made. No imagery, network or remote host.
- **Geometry** (the render worker): a dot painted at a known bearing in a synthetic equirect lands on the
  predicted crop pixel, and a gate's plumb line does not move when the camera height changes (section 4's claim).
- **Order and names:** A is s0 on a left side and s1 on a right side; photo numbers equal display order (problem
  2 cannot recur); every aim point lies on its photo's centre line (problem 3).
- **Camera rule** on a toy street: photo count, fresh camera first, the model-pano preference, the 30 m cap.
- **Blindness and privacy:** `cards.json` and the built page hold only allow-listed fields, and none of the key's
  groups, face ids or pano ids. The default bundle path is git-ignored, and `plan` refuses one that is not.
- **Scoring:** a toy verdicts file reproduces B1's missing share, Wilson bounds, three-way reading and
  calibration flags; `cant_tell` is excluded; a wrong `meta`, or an undecided card without `--interim`, is refused.
- **Module:** a `views` card renders with alt text and captions; `bind` changes the items hash; `meta` is exported.

## 14. Decisions for Jon

| | Decision | Recommendation |
|---|---|---|
| J1 | Unit: the whole stretch with four answers, or marked start and end? | The stretch (section 2). |
| J2 | A 5 m minimum for "some sidewalk, some missing", and 2 m ignored beside each gate. B1 had no minimum. | Adopt as rubric v1. |
| J3 | Which imagery is the truth: panos near the stretch with the model's pano preferred, or the newest capture? No capture dates are in hand. | The former. Optionally approve a read-only pull of capture dates, to show in captions. |
| J4 | The few ratings made on the artifact. | Discard; re-rate all 98 in the same order; report with and without the cards already seen. |
| J5 | Minimap turned to match the photo row (with a north arrow), or north-up as before? | Turned. |
| J6 | A practice page first: 6 stretches from dev-split sides (never in B1), built by the same code, never scored. | Yes. Jon signs off the page before the 98 are opened. |
| J7 | The render on recycle (section 10): about 560 MB to scratch and back, with Jon on campus or OnNet. | Approve, after `plan`'s counts look right. |
| J8 | Commit `verdicts__jonf.json`? It holds card ids, answers and free-text notes, and no pano id or coordinate. | No: B1 says only aggregates are committed. Commit `score.json` with the file's sha256; Jon archives the bundle. |
| J9 | Amendment B3 (section 11) and rubric v1 (section 7), as text. | Approve both before the page is opened. |

**Not in this design:** importing a verdicts file back into the page (ratings live in one browser until
exported, as on the tilt sheet), and a copy of Pannellum in the repo (the module loads it from jsDelivr by hash).
