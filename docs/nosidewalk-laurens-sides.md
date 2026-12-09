# Which side is a sideless NoSidewalk label on? Laurens, IA (follow-up to #208 / #209)

**2026-12-09** · tool `scripts/nosidewalk_sides.py` · data `docs/data/nosidewalk_laurens/sides/` · rater: Jon
(expert), one pass plus a blind re-check of the disagreements

## 1. Findings

> 1. **Project Sidewalk stores no side for a label whose estimated position falls within 1 m of the street
>    centerline** (SidewalkWebpage#2886's rule, evolution 377). In the 2026-12-09 snapshot that is 159 of the 1,791
>    expert NoSidewalk labels (every sided label is ≥ 1.0007 m off, every sideless one < 0.994 m). 39 of them are
>    the only labels on #209's 8 "unknown" faces.
> 2. **The heading rule matches the expert's hand sides on 155 of 159 (97.5%).** It reads only the camera
>    heading, the label's column in the panorama and the street's bearing, never the estimated position. By camera
>    offset from the centerline: 62/65 under 4 m, 90/91 at 4–8 m, 3/3 beyond. All 4 misses are at intersections,
>    where the rule's assumption that the street runs straight past the camera fails; the expert kept all 4 answers
>    on a blind re-check.
> 3. **This is the band where SidewalkWebpage#2886 measured the heading rule near a coin flip** (about 77% in
>    Seattle, against SDOT inventories) and therefore stores no side. On Laurens's expert NoSidewalk labels it is
>    97.5%. Laurens differs from Seattle in imagery (Mapillary, raw GPS), labeler (expert) and street type (small-town
>    residential), so this is one city's evidence, not a replacement for #2886's measurement.
> 4. **Above 1 m the stored side stays the better answer**, consistent with #2886: the heading rule agrees with it
>    on 1,518 of 1,632 sided labels (93.0%), falling to 89.9% with the camera 4–8 m off and 53.5% beyond 8 m.
> 5. **#209's results barely move.** With the 8 unknown faces resolved by the hand sides (3 absent, 5 present),
>    AUC moves by at most 0.007 on either source, and the discordant-street AUC rises from 0.58 to 0.60 (Mapillary)
>    and 0.59 to 0.63 (GSV) over 23 streets instead of 18, still under #201's 0.70 line. The sideless labels are not
>    why the two sides of a street are hard to tell apart.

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
- **Heading rule:** side = sign of `sin(label bearing − street bearing)`, left of the edge's digitized direction
  positive, as #2886's "heading method". No thresholds, no abstention.
- **Hand sides:** a local review page (`page`), one label at a time: a context crop cut from the lab's PS pano
  store with the label circled and compass bearings on the edge, the whole panorama below it, and an aerial map with
  the street's two faces in blue and orange and the camera position. Markers on both images show the bearings that
  face each side and, when the view runs along the street, which half of the screen is which face; they come from
  the street's orientation only, never the camera position. **The page never shows a rule's answer.** Keys 1/2/3
  (blue, orange, can't tell). Jon rated all 159 (no "can't tell"), then re-checked the 4 the rule disagreed with
  (`page --recheck`), without being shown the rule's answer; no answer changed.
- **Scoring (`score`):** the rule against the hand sides and against the stored side of the 1,632 sided labels;
  then #209's primary metrics recomputed from its committed `face_scores.csv` under two truths, #209's primary
  (`truth`) and `truth_hand` (unknown faces resolved: absent if any hand-sided label is on the face, else
  present), with #209's street-cluster bootstrap (seed 20261208, 2,000 reps). Discordant streets are those with
  one absent and one present face under each truth. Under `truth`, the point estimates reproduce #209's published
  values exactly.

`truth_hand` is a **named post-hoc sensitivity**. The hand sides were collected after #209 was scored, so #209's
pre-registered primary is unchanged.

## 4. Results

### 4.1 The heading rule

| Population | Heading rule agrees |
|---|---|
| Hand sides, all | **155 / 159 (97.5%)** |
| Hand sides, camera < 4 m from centerline | 62 / 65 |
| Hand sides, camera 4–8 m | 90 / 91 |
| Hand sides, camera ≥ 8 m | 3 / 3 |
| Stored side (labels ≥ 1 m off), all | 1,518 / 1,632 (93.0%) |
| Stored side, camera < 4 m | 1,078 / 1,091 (98.8%) |
| Stored side, camera 4–8 m | 372 / 414 (89.9%) |
| Stored side, camera ≥ 8 m | 68 / 127 (53.5%) |

Disagreements with the hand sides: `laurens:845`, `laurens:848`, `laurens:4114`, `laurens:4747`, all at
intersections (three at T-junctions where a cross street meets the middle of the labelled edge). A corner test
from #2886's RQ5 (camera nearer another Project Sidewalk street than the labelled one) catches only `laurens:4114`
and would drop 17 correct answers, because some cross streets (e.g. at `laurens:845`/`848`) are not Project
Sidewalk edges at all; a corner-aware rule needs the full road network (OSM), and four cases are too few to fit one.

### 4.2 #209 with the hand sides

Unknown faces resolved: absent `laurens:12:right`, `laurens:57:left`, `laurens:60:left`; present
`laurens:44:right`, `laurens:109:left`, `laurens:127:right`, `laurens:145:left`, `laurens:149:left`. The three that
#209's direction rule resolved (44 present, 60 absent, 145 present) agree.

| All 110 streets | Mapillary `truth` | Mapillary `truth_hand` | GSV `truth` | GSV `truth_hand` |
|---|---|---|---|---|
| Faces scored | 212 | 220 | 206 | 214 |
| AUC [95% CI] | 0.822 [0.760, 0.878] | 0.820 [0.759, 0.875] | 0.838 [0.777, 0.886] | 0.831 [0.771, 0.882] |
| Recall of absent / specificity at Seattle tau | 0.444 / 0.985 | 0.449 / 0.986 | 0.449 / 0.985 | 0.454 / 0.973 |
| Discordant streets | 18 | 23 | 18 | 23 |
| Discordant AUC [95% CI] | 0.583 [0.361, 0.796] | 0.599 [0.408, 0.771] | 0.590 [0.439, 0.737] | 0.626 [0.499, 0.752] |

Test streets only (77): Mapillary AUC 0.801 → 0.805, GSV 0.853 → 0.841; discordant AUC 0.574 → 0.609 (Mapillary)
and 0.639 → 0.661 (GSV) over 17 streets instead of 13. All in `side_metrics.json`. The discordant CIs here
stratify the bootstrap on `truth_hand`'s discordance, so the `truth` column's discordant CI differs slightly from
#209's published one (same point estimate).

## 5. Caveats

- **One rater.** Jon labelled every side; the re-check covered only the 4 disagreements. The consistency check is
  internal: across the 137 groups of labels placed from one camera on one street, no group got mixed answers.
- **The 1,632 stored sides are not ground truth**, they are Project Sidewalk's geometric side; #2886 measured them
  at 94–99% accurate from 1 m outward against SDOT.
- **The heading rule's 97.5% is on expert NoSidewalk labels in one Mapillary city.** #2886's 77% in the same band
  came from Seattle GSV labels of every type against SDOT inventories. Which of those differences drives the gap
  is not tested here.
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
# 4. scoring (committed inputs only; ~7 s)
python scripts/nosidewalk_sides.py score
```

`prepare` and `score` re-run byte-identically from committed files. The crops are not committed (68 MB); they
rebuild from the PS pano store (`/projects/makeabilitylab/sidewalk_panos/Panoramas/laurens-ia/`).

## 7. Where each number lives

| Number | File / key |
|---|---|
| Per-label geometry, stored side, heading inputs | `sides/labels.csv` |
| Hand sides (re-check export, 2026-12-09T14:40Z) | `sides/side_verdicts.json` |
| Rule agreement, by camera band | `sides/side_metrics.json` → `rule` |
| Unknown faces resolved | `side_metrics.json` → `unknown_faces_resolved` |
| #209 metrics under both truths | `side_metrics.json` → `populations.{all,test}.point` / `.ci95` |
| 1 m floor evidence | `sides/labels.csv` `centerline_offset_m` vs `stored_side` |
