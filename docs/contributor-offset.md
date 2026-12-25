# Position along the street, by contributor (2026-12-24)

`position_check.py` ends with this report for Mapillary and Panoramax runs (`contributor_offset.py`), and
`send_to_ps.py` prints it before a send, or says that this exact file has none. **It blocks nothing and moves
nothing.** It exists because the cross-track check cannot see a contributor whose photos sit too far along the street.

Curb ramps are placed on the ground and lined up with OpenStreetMap crossings on the street being driven. A contributor
is `look` when the 95% interval, corrected for the contributors read, is wholly past 3 m; `none_found` when it is
within 3 m, which is **not a clearance**; else `cannot_check`, with the reason. It needs 40 ramps, 20 matched crossings
and 5 drives (or 200 m blocks), and must beat 19 fits with the crossings moved at random. A fit or interval
within 3 m of the end of the 30 m search is never a result.

## What it prints on stored runs

| run | contributor | offset, m (interval) | crossings | verdict |
|---|---|---|---|---|
| Lyon | 5 (6,322 panos) | +10.5 (8 to 18.5) | 191 | look |
| Lyon | 6 (6,291 panos) | +8.5 (4.5 to 15) | 125 | look |
| Lyon | 1, 3, 4, 7, 8 (101,830 panos) | 0, -0.5, 0, 0, -0.5 | 167 to 1,676 | none found |
| Lyon | 2 (45,439 panos) | 0 (-1.5 to 3.5) | 1,010 | cannot check: too wide |
| Bayonne | 1 | -1 (-1.5 to 0) | 277 | none found |
| Annapolis | 1 | -1 (-1 to -0.5) | 238 | none found |
| Laurens | 1 | none | 7 | cannot check: too few crossings |

Curb ramps in contributors that cannot be checked: Lyon 42%, Bayonne 2%, Annapolis 0%, Laurens 100%.

- **Known offsets.** Two DC fleets known to read +4.5 and +5 m on raw GPS read +4.5 (4.5 to 5) and +4.5 (4 to 5.5), look.
  Corrected (known 0 and +3) they read +0.5, none found, and +3.5 (2.5 to 4), cannot check. These are stored study
  photos put through this code as records, not a run.
- **Planted offsets** on six contributors that read `none_found`: every answer was within 1 m of the plant plus the
  contributor's own reading. No 2 m plant
  read `look`. Of 60 plants of 5 to 26 m, 56 read `look` and 4 `cannot_check`.
- **How firm the finds are.** With a random tenth of the ramps dropped, 20 times, contributor 6 stayed `look` 20 times
  and contributor 5 16 times. One small contributor, normally `cannot_check`, became `look` 3 times. A stricter rule for pauses
  in a drive, tried and not kept, turned both finds into `cannot_check`.

**Other curb-ramp detectors** are read at their own operational cut-off, taken from the registry, and the printed line
says they are less tested. For CurbRampDINOv3 (0.35) the stored DC photos give the released model's verdicts on the three
fleets with known offsets: +4.5, +5 and 0 m on raw GPS. No town could be checked: only 125 Bayonne photos have its output.

## Limits

- Two contributors in Lyon are its only finds in 15 towns, and Lyon is where the fault was first seen. A second
  reference agreed on one and did not confirm the other. Nobody has looked at the photos, and OpenStreetMap's own error is
  unmeasured. An earlier version failed its frozen gate on one clause. So it reports, and does not refuse.
- A faulty minority of drives, one camera of several, or a fault only at speed can sit inside a `none_found`.
- It cannot say why an offset is there, nor see an error shared by the detector and every camera.
- The Overpass query has never been run live; its text and the join are pinned in tests.
