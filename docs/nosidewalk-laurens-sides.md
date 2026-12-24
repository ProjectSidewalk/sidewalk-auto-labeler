# Which side is a sideless NoSidewalk label on? Laurens, IA (follow-up to #208 / #209)

**2026-12-09** · tool `scripts/nosidewalk_sides.py` · data `docs/data/nosidewalk_laurens/sides/` · rater: Jon
(expert), one pass plus a re-check of the 4 disagreements, both on a page that drew the heading rule's answer
(section 3), then a blind re-rate of a seeded 40 on a page that did not, and a second look at its 2 disagreements

## 1. Findings

> 1. **Project Sidewalk stores no side for a label whose estimated position falls within 1 m of the street
>    centerline** (SidewalkWebpage#2886's rule, evolution 377). In the 2026-12-09 snapshot that is 159 of the 1,791
>    expert NoSidewalk labels (every sided one is ≥ 1.0007 m off, every sideless one ≤ 0.9854 m). 39 of the 159
>    sit on the streets of #209's 8 "unknown" faces.
> 2. **Blind, the heading rule matches the expert on 36 of 38 decided labels (94.7%, Wilson 95% CI 82.7–98.5%),**
>    with 2 of a seeded random 40 marked "can't tell". The blind page (`page --blind 40`) has no side marks, no
>    viewing ray, the compass covered and no link to the Project Sidewalk viewer, so the rater had to place each
>    label by matching the panorama to the aerial map. He found this very hard and expected many mistakes; the
>    2 disagreements (`laurens:3242`, `laurens:964`) also contradicted his own first-pass answers; on a second
>    look (with the compass and the Project Sidewalk viewer, no side marks) he sided with the rule on both, so in
>    this sample no rule error was found. That second look is reported apart and does not change 36/38: looking
>    again only at disagreements can move agreement one way. **How to read 36/38:** if the rater's blind errors
>    are unrelated to the rule's, expected agreement is at or below the rule's accuracy, so rater mistakes would
>    lower this number, not raise it. That is an assumption, not a result of blinding: both can fail on the same
>    labels (intersections), and in a two-way choice two errors on one label count as agreement; the same rater
>    rated the same crops on the marked page earlier that day, and the blind answers equal those on 36 of 38,
>    which cannot be told apart from recall; and the 2 undecided labels are excluded. The interval is what the
>    data support.
> 3. **The first pass (155 of 159, 97.5%) is not an independent measurement.** The review page drew the rule's answer on
>    every label: the crop is centred on the label, and marks drawn from the street's bearing show which bearings face
>    each side, so the label's place against the marks is the rule's side (it implies the rule's side on 159 of 159). The
>    155 agreements cannot be told apart from following the marks. Its **independent evidence is the 4 overrides**:
>    `laurens:845`, `laurens:848`, `laurens:4114` and `laurens:4747`, where the expert judged the drawn answer wrong. On
>    the aerial map all 4 are at intersections, where the rule's assumption that the street runs straight past the camera
>    fails (a visual judgment, not computed). The expert kept all 4 on a re-check that was not blind (section 3). By
>    camera offset from the centerline the agreement is 62/65 under 4 m, 90/91 at 4–8 m and 3/3 beyond.
> 4. **SidewalkWebpage#2886 measured the heading rule at about 77% in this band** (Seattle, against SDOT
>    inventories) and therefore stores no side. That 77.2% (798 labels within 1 m) is on #2886's pooled clean
>    truth sets, on-sidewalk labels plus curb ramps within 6 m of their ramp, not on every type, and curb ramps sit
>    at corners, where the rule fails. #2886's nearer figure for `NoSidewalk` in this band points the other way:
>    where both methods agree there, they match SDOT's paved side 58.8% of the time (n = 28), a small sample
>    against a truth (SDOT's paved side) that #2886 itself found disagrees with 1 in 6 `NoSidewalk` labels on
>    one-sided streets. The blind 36/38 here is one expert's reading of the imagery for expert `NoSidewalk`
>    labels in a small Mapillary city (raw GPS, small-town residential streets): a different measurement, not a
>    refutation of either Seattle figure.
> 5. **Above 1 m the stored side stays the better answer**, consistent with #2886: the heading rule agrees with it
>    on 1,518 of 1,632 sided labels (93.0%), falling to 89.9% with the camera 4–8 m off and 53.5% beyond 8 m.
> 6. **#209's results barely move.** With the 8 unknown faces resolved by the hand sides (3 absent, 5 present),
>    AUC moves by at most 0.007 on either source over all streets; on the 77 test streets GSV moves 0.853 → 0.841
>    (0.012). GSV specificity at the Seattle tau drops 0.985 → 0.973 (all) and 0.979 → 0.961 (test). The
>    discordant-street AUC rises from 0.58 to 0.60 (Mapillary) and 0.59 to 0.63 (GSV) over 23 streets instead of
>    18, still under #201's 0.70 line. The sideless labels are not why the two sides of a street are hard to tell
>    apart. `truth_hand` inherits finding 3's caveat: the hand sides that resolve the 8 faces were made on the
>    same page.

## 2. Why

#209 set the 8 faces whose only expert labels have no stored side aside as "unknown" and named a direction rule
as its sensitivity (it resolved 3 of 8). Jon asked whether the side could be decided reliably, and offered to hand
label. The hand sides are a test set for any rule that fills Project Sidewalk's empty band, and they resolve #209's
unknown faces.

## 3. Method

- **Population:** every expert (Jon, Mikey) NoSidewalk label in #209's frozen snapshot with an empty `street_side`:
  159 labels. `prepare` computes, for every expert NoSidewalk label, the camera's cross-track offset and the street
  bearing at the camera's foot (camera = Project Sidewalk's `pano_data` position) and the label's bearing
  `camera_heading + (pano_x / pano_width − 0.5) · 360` (`nosidewalk_laurens.label_bearing`).
- **Heading rule:** side = left when `−sin(label bearing − street bearing)` > 0, that is, when the label's bearing
  is counter-clockwise of the edge's digitized direction; otherwise right (`lateral_sin` in `labels.csv`). This is
  #2886's "heading method". No thresholds, no abstention.
- **Hand sides:** a local review page (`page`), one label at a time: a context crop cut from the lab's PS pano
  store, centred on the label's bearing with the label circled and compass bearings on the top edge; the whole
  panorama below it; and an aerial map with the street's two faces in blue and orange, the camera position and the
  viewing direction. Keys 1/2/3 (blue, orange, can't tell). Jon rated all 159, none "can't tell".
- **The page draws the heading rule's answer.** On both images, dashed blue and orange lines mark the bearings
  that face each side of the street, and when the view runs along the street a white "street ahead" line with ◀/▶
  badges names the face on each half of the screen. The marks come from the street's bearing alone, not the
  camera position. But the label always sits at the crop's centre, and its place against the marks is the heading
  rule's computation: which side of the street's bearing the label's bearing falls on. Review 1 of PR 213 found,
  and `score` now records (`rule.page_marks`, from `overlay_side`), that the side each item's marks imply equals
  the rule's answer on 159 of 159; 107 crops show only the along-street line and badges, 14 only a side mark, 38
  both. The page never printed the rule's answer as such, but it drew it. **So the 155 agreements cannot be
  separated from following the marks; the 4 overrides are the independent evidence.**
- **The page changed during the rating session.** The first page (commit `3e62ad5`, 05:55 Pacific) had no marks.
  The side marks (`92f71f1`, 06:30) and the along-street line and badges (`f0e63ff`, 06:32) were added minutes
  before the first export (`b974a44`; the export is stamped 14:36:50Z, 06:36:50 Pacific). The verdict file does
  not record which page version each verdict was made on, and commit times say when a version entered the repo,
  not when it was loaded in the browser. So the repo cannot say how many verdicts were made with the marks on
  screen: either many were made before the marks existed, or most were made in the minutes after.
- **Re-check:** after the first pass, Jon stepped through the 4 labels the rule disagreed with on `page --recheck`:
  the same page with the same marks, showing only those 4, with his earlier answer outlined. With two choices, the
  rule's answer is the one not outlined, for anyone who knows why these 4 were chosen. It was not blind. No answer
  changed; the pull ran toward flipping, so the 4 overrides stand, as a consistency check.
- **Blind re-rate** (after review 1 of PR 213, Jon's call): `page --blind 40` draws a seeded random 40 of the 159
  (seed 20261209; `score` checks that the exported sample is exactly that draw) and shows them in that order on the
  same page with every heading- or bearing-derived cue removed: no side marks, no along-street line or badges, no
  viewing ray on the map, the compass ticks covered on both images, and no link to the Project Sidewalk viewer
  (it shows a heading). What is left: the label circled in the crop and the strip, and the aerial map with the
  two faces and the camera dot. Verdicts save under their own key and export to `side_verdicts_blind.json`
  (exported 2026-12-09T22:59Z). The sample happens to contain none of the 4 overrides.
- **Second look** (Jon's request after seeing the blind result): `page --second-look 3242,964` shows the 2 blind
  disagreements with no side marks or viewing ray but with the compass ticks and the Project Sidewalk link, so the
  rater can orient. Exported to `side_verdicts_second_look.json` (2026-12-09T23:16Z); `score` requires it to cover
  exactly the blind disagreements and reports it apart (`rule.blind.second_look`), never inside the blind number.
  The compass comes from the camera heading, one of the rule's inputs, so this is an adjudication, not a blind
  measurement.
- **Scoring (`score`):** the rule against the hand sides and against the stored side of the 1,632 sided labels;
  then #209's primary metrics recomputed from its committed `face_scores.csv` under two truths, #209's primary
  (`truth`) and `truth_hand` (unknown faces resolved: absent if any hand-sided label is on the face, else
  present). Discordant streets are those with one absent and one present face under that truth. Each truth is
  bootstrapped as #209 bootstraps its own (seed 20261208, 2,000 reps): the AUC over streets resampled within that
  truth's discordant / other strata, the discordant AUC over that truth's discordant streets alone. Under `truth`
  every point estimate and CI that #209 publishes (AUC on all and test streets, discordant AUC and its CI)
  reproduces its `metrics.json` exactly; `score` checks this and writes the result to
  `truth_reproduces_209.mismatches` (empty).

`truth_hand` is a **named post-hoc sensitivity**. The hand sides were collected after #209 was scored, so #209's
pre-registered primary is unchanged.

## 4. Results

### 4.1 The heading rule

Only the blind row is independent of the rule among the hand-side rows (section 3); agreement with the stored
side is independent too.

| Population | Heading rule agrees |
|---|---|
| **Blind re-rate, seeded 40** | **36 / 38 decided (94.7%, 95% CI 82.7–98.5%); 2 can't tell** |
| Second look at the 2 blind disagreements (not blind; reported apart) | rater sides with the rule on 2 / 2 |
| Hand sides (marked page), all | 155 / 159 (97.5%), not independent |
| Hand sides, camera < 4 m from centerline | 62 / 65 |
| Hand sides, camera 4–8 m | 90 / 91 |
| Hand sides, camera ≥ 8 m | 3 / 3 |
| Stored side (labels ≥ 1 m off), all | 1,518 / 1,632 (93.0%) |
| Stored side, camera < 4 m | 1,078 / 1,091 (98.8%) |
| Stored side, camera 4–8 m | 372 / 414 (89.9%) |
| Stored side, camera ≥ 8 m | 68 / 127 (53.5%) |

Disagreements with the hand sides: `laurens:845`, `laurens:848`, `laurens:4114`, `laurens:4747`. On the page's
aerial map all 4 are at intersections (judged by eye). A **corner test** in the spirit of #2886's RQ5, computed by
`score`, flags a label when the camera is nearer another Project Sidewalk street edge than the labelled one
(`other_edge_m < |cam_cross_m|`, where `other_edge_m` is the camera's distance to the nearest other edge whose
closest point to the camera is interior to that edge, so an edge that only meets the labelled one at a shared node
does not count). It flags only `laurens:4114` of the 4 misses, and it flags 17 labels the rule got right, so as a
filter it would drop 17 correct answers to catch 1 miss. It does not flag `laurens:845` or `laurens:848`, whose
cross streets on the aerial map do not appear to be Project Sidewalk edges (by eye). A corner-aware rule would need
the full road network (OSM), and four cases are too few to fit one.

![The 4 labels where the hand side and the heading rule disagree](figures/nosidewalk-laurens-sides/misses.jpg)

*The 4 disagreements, as the rater's context crop showed them: label circled in red, compass bearings along the top
edge, each captioned with the face the rater chose and the face the heading rule gives. All 4 sit where a cross
street meets the labelled one. Imagery: Mapillary contributor GIS_ISG, CC BY-SA 4.0 (captured 2025-11). Regenerate
with `figures` (section 6).*

### 4.2 #209 with the hand sides

Unknown faces resolved: absent `laurens:12:right`, `laurens:57:left`, `laurens:60:left`; present
`laurens:44:right`, `laurens:109:left`, `laurens:127:right`, `laurens:145:left`, `laurens:149:left`. The three that
#209's direction rule resolved (44 present, 60 absent, 145 present) agree.

| All 110 streets | Mapillary `truth` | Mapillary `truth_hand` | GSV `truth` | GSV `truth_hand` |
|---|---|---|---|---|
| Faces scored | 212 | 220 | 206 | 214 |
| AUC [95% CI] | 0.822 [0.760, 0.879] | 0.820 [0.759, 0.875] | 0.838 [0.783, 0.885] | 0.831 [0.771, 0.882] |
| Recall of absent / specificity at Seattle tau | 0.444 / 0.985 | 0.449 / 0.986 | 0.449 / 0.985 | 0.454 / 0.973 |
| Discordant streets | 18 | 23 | 18 | 23 |
| Discordant AUC [95% CI] | 0.583 [0.352, 0.793] | 0.599 [0.406, 0.773] | 0.590 [0.441, 0.735] | 0.626 [0.501, 0.750] |

The `truth` columns equal #209's published numbers, CIs included. Test streets only (77): AUC 0.801 → 0.805
(Mapillary) and 0.853 → 0.841 (GSV); specificity 1.000 → 1.000 and 0.979 → 0.961; discordant AUC 0.574 → 0.609
(Mapillary) and 0.639 → 0.661 (GSV) over 17 streets instead of 13. All in `side_metrics.json`.

The first version of this PR bootstrapped both truths on `truth_hand`'s strata, so its `truth` CIs differed
slightly from #209's (e.g. Mapillary [0.760, 0.878], GSV [0.777, 0.886]; review 1, S5). Bootstrapping each truth
on its own strata fixed that; `truth_hand`'s overall CIs did not change and its discordant CIs moved by at most
0.002.

## 5. Caveats

- **The first-pass page drew the heading rule's answer** (section 3), so the 97.5% is agreement with a rater who
  could see the rule's side, not an independent accuracy, and the page gained its marks during the session
  without the verdicts recording which version each was made on. The blind 36/38 is the independent number,
  read with the next caveat.
- **The blind task was hard, n is small, and independence is assumed.** The rater found placing himself on the
  map without a compass very difficult; his 2 blind disagreements were his own errors by his second look. Rater
  errors lower expected agreement only if they are unrelated to the rule's (finding 2 gives the ways they may not
  be). 38 decided labels give a wide interval (82.7–98.5%), and the 2 "can't tell" were not looked at again.
- **One rater, one day.** Jon labelled every side on every page, the marked pass in the morning and the blind
  pass that evening on the same crops; the re-check covered only the 4 disagreements and was not blind. The
  consistency check is internal: across the 137 groups of labels placed from one camera on one street, no group
  got mixed answers (`score` → `rule.camera_street_groups`).
- **The 1,632 stored sides are not ground truth**, they are Project Sidewalk's geometric side; #2886 measured them
  at 94–99% accurate from 1 m outward against SDOT.
- **Not the same measurement as #2886's figures** (finding 4). #2886's 77.2% pools on-sidewalk labels and curb
  ramps against SDOT, and its `NoSidewalk` figure (58.8%, n = 28) is scored against SDOT's paved side; the blind
  36/38 is one expert's reading of the imagery for expert `NoSidewalk` labels in one Mapillary city.
- **Camera positions are Project Sidewalk's** (`pano_data`, raw GPS for Laurens's Mapillary imagery).

## 6. Replication

```bash
# 1. geometry for every expert NoSidewalk label + crop jobs (reads #209's committed snapshot; no network)
python scripts/nosidewalk_sides.py prepare
# 2. crops, on a host that mounts the lab share (recycle): numpy + Pillow only; ran 2026-12-09
python3 scripts/nosidewalk_sides.py crops --jobs docs/data/nosidewalk_laurens/sides/crop_jobs.csv --out <dir>/img
# 3. the review page (and the re-check page for chosen ids)
python scripts/nosidewalk_sides.py page --out <dir>
python scripts/nosidewalk_sides.py page --out <dir> --recheck 845,848,4114,4747
python scripts/nosidewalk_sides.py page --out <dir> --blind 40     # seed 20261209: the blind re-rate page
python scripts/nosidewalk_sides.py page --out <dir> --second-look 3242,964   # second look at the blind misses
# 4. scoring (committed inputs only; a few seconds)
python scripts/nosidewalk_sides.py score
# 5. the figure of the 4 disagreements (needs the crops from step 2; byte-identical on re-run)
python scripts/nosidewalk_sides.py figures --img <dir>/img
```

`prepare` and `score` re-run byte-identically from committed files, and `page` regenerates the four pages the rater
used (first pass, re-check, blind, second look). The crops are not committed (68 MB, 318 files locally); they
rebuild from the PS pano store (`/projects/makeabilitylab/sidewalk_panos/Panoramas/laurens-ia/`), which this PR's
reviews did not re-run. The page is not self-contained: it loads Leaflet from unpkg and aerial tiles from Esri, so
it needs the network.

## 7. Where each number lives

| Number | File / key |
|---|---|
| Per-label geometry, stored side, heading inputs, `other_edge_m` | `sides/labels.csv` |
| Hand sides (re-check export, 2026-12-09T14:40Z) | `sides/side_verdicts.json` |
| Blind re-rate verdicts, seed and sample (2026-12-09T22:59Z) | `sides/side_verdicts_blind.json` |
| Blind 36/38, CI, 2 can't tell, the 2 disagreements | `side_metrics.json` → `rule.blind` |
| Second look: 2 / 2 with the rule (2026-12-09T23:16Z) | `sides/side_verdicts_second_look.json`; `rule.blind.second_look` |
| Rule agreement, by camera band | `sides/side_metrics.json` → `rule`, `rule.by_camera_offset` |
| 137 camera-and-street groups, 0 mixed | `side_metrics.json` → `rule.camera_street_groups` |
| Corner test: 1 miss flagged, 17 agreements flagged | `side_metrics.json` → `rule.corner_test` (definition inside) |
| 39 sideless labels on unknown-face streets | `side_metrics.json` → `sideless_on_unknown_face_streets` |
| Unknown faces resolved | `side_metrics.json` → `unknown_faces_resolved` |
| #209 metrics under both truths | `side_metrics.json` → `populations.{all,test}.point` / `.ci95` |
| `truth` reproduces #209 | `side_metrics.json` → `truth_reproduces_209`; bootstrap in `bootstrap` |
| 1 m floor (≥ 1.0007 sided, ≤ 0.9854 sideless) | `sides/labels.csv`, absolute `centerline_offset_m` vs `stored_side` |
| Page marks imply the rule's side on 159/159 (107 along, 14 mark, 38 both) | `side_metrics.json` → `rule.page_marks` |
| The 4 disagreements, pictured | `docs/figures/nosidewalk-laurens-sides/misses.jpg` (`figures`) |
