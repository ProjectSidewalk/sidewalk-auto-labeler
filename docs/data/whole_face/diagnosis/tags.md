# Miss diagnosis, dev splits only (issue 246, docs/whole-face.md section 2)

The baseline (#201's q75 walk_share) misses these full-absent dev faces: Laurens 11 on GSV and
Seattle 15 on GSV, at Seattle's GSV tau 0.0305; and Laurens 14 on Mapillary at Seattle's *Mapillary*
tau 0.002. **Correction (Neon review):** #208's headline applies Seattle's GSV tau to both sources,
and at that tau only 7 of 23 Laurens-dev Mapillary full-absent faces are missed (45:left, 73:left,
99:right, 116:right, 134:left, 152:right, 157:left). The other 7 Mapillary rows below are misses
only at the miscalibrated Mapillary tau. The face lists are in
`laurens_dev_missed.txt` and `seattle_dev_missed.txt`. The contact sheets come from
`whole_face.py diagnose` and are not committed, because they hold imagery; they are on klone at
`/gscratch/makelab/jfroehli/whole-face-246/diag/`.

A Claude Opus 5.5 subagent tagged every sheet by eye, and Claude Opus 5.5 checked 10 of them. Nothing
here is measured. **Jon has not spot-checked these tags yet.**

## Primary cause per group

| cause | Laurens GSV | Laurens Mly | Seattle GSV |
|---|---|---|---|
| driveway apron or car pad | 5 | 5 | 3 |
| road, alley, lot or concrete pad | 3 | 2 | 2 |
| setback strip parallel to the street | 3 | 2 | 4 |
| cross street or corner | 0 | 3 | 2 |
| thin line (grass/gravel edge) | 0 | 1 | 0 |
| walk to a door | 0 | 0 | 2 |
| real sidewalk on part of the face | 0 | 0 | 1 |
| other | 0 | 1 | 1 |
| total | 11 | 14 | 15 |

## What drives the misses

- **Driveways, pads and paved surfaces** are the primary cause on 20 of 40. Neither driveways nor
  pads have a sidewalk's shape: a driveway runs across the street direction, and a pad is many metres
  deep. The parallel-strip feature targets this.
- **Cross streets, door walks and thin lines** are the primary cause on 8 of 40. The strip's width
  bounds and its along-street coverage target these.
- **Setback strips** are the primary cause on 9 of 40, and the strip feature will not fix them,
  since they run parallel to the street. They are of two kinds:
  - building-front walks behind a lot, or unpaved shoulders: laurens:157 (both sources),
    seattle:13202, seattle:13890, seattle:21697;
  - strips that may be real sidewalks, which may make the truth wrong (next section).
- **Threshold effect** (a note, not a primary-cause row): five faces have no view above about 0.05 walk_share: laurens:61:right,
  laurens:73:right, laurens:123:left, laurens:136:right (Mapillary) and seattle:13890:right (GSV). The
  four Mapillary ones are missed only at Seattle's Mapillary tau, 0.002, which sits about 15x below
  Laurens' score scale; at the GSV tau they are caught.

## Possible truth errors (for Jon)

| face | look | confidence it is a real sidewalk |
|---|---|---|
| laurens:99:right | a thin strip at a constant setback, in 4 GSV and 3 Mapillary views | about 40% |
| seattle:5922:left | a paved curb-side strip at s = 61 and 71 m; none at s = 21–41 m | about 40%, partial at most |
| laurens:116:right | a parallel strip through gravel and lawn, mixed with driveways | about 30% |
| seattle:25678:left | a wide paved strip behind the road edge; more likely an asphalt shoulder | about 25% |
| laurens:134:left (Mly s = 99 m), seattle:186:left | a corner walk; a ledge at the base of a retaining wall | about 15% each |
