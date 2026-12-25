# Position along the street, by contributor (2026-12-24)

A contributor's photos can all sit a few metres too far ahead of, or behind, where they were taken, **along**
the street. The cross-track check passes that, and Panoramax has no second fix to compare. In Lyon two contributors
(12,613 of 174,405 photos) sit 8.5 and 10.5 m too far ahead, and the cross-track check reads them at 1.8 and 2.0 m.

`position_check.py` now ends with this report for Mapillary and Panoramax runs (`contributor_offset.py`, stored as
`contributor_offset` in `position_check.json`), and `send_to_ps.py` prints it before a send, or says that this
exact file was not checked. **It blocks nothing and moves nothing.** `RULE` and the exit status are unchanged.

## How it reads

- Detected **curb ramps** at .55 or more are placed on the ground and compared with OpenStreetMap `highway=crossing`
  nodes on the street being driven. The offset is the shift along travel at which most ramps line up with a
  crossing; plus is too far ahead. Camera height is fitted with it.
- Curb ramps, not Crosswalk detections: the validated towns hold CurbRamp only. On three Crosswalk-only runs an
  earlier pass gave no contributor an answer. A run without curb ramps says it cannot be checked.
- One row per contributor and camera, numbered by size and never named:

| verdict | means |
|---|---|
| `look` | the 95% interval, corrected for the number of readings in the run, is wholly past 3 m on one side |
| `none_found` | the interval is within 3 m, also for panos at 5 m/s or more. Not a clearance |
| `cannot_check` | `reason` says why |

- A reading needs 40 detections, 20 matched crossings, 5 drives or 200 m blocks, and a peak above all of 19 fits with
  the crossings moved 35 to 90 m at random. **A best fit or interval within 3 m of the end of the 30 m search is
  never a result**, and no value is printed for it.
- **Drives.** A drive is listed as "reads off on its own" when at least 10 crossings line up 1.25 times better past 3 m
  than at its contributor's offset. It has no interval, so it is a place to look and not a verdict. Most
  drives are too short to read. An unlisted drive has not been cleared. If listed drives hold 10% of the ramps, the
  contributor is not `none_found`.

## Validation

Stored runs only. Offsets in metres; the first column of numbers is the study that found the fault, which searched
15 m each way and did not correct its intervals.

| fleet | study | this check | verdict |
|---|---|---|---|
| Lyon, first IGN contributor | +10.5 [9.5, 13.0] | +10.5 [6.5, 19.0] | look |
| Lyon, second IGN contributor | +8.5 [7.0, 13.5] | +8.5 [4.0, 15.0] | look |
| Lyon, the city's van | 0.0 [-0.5, 0.0] | 0.0 [-0.5, 0.5] | none found |
| Lyon, contributor with 26% of the run | +0.5 [-0.5, 3.0] | 0.0 [-1.5, 3.5] | cannot check (too wide) |
| Lyon, a 2018 contributor | -11.5, at the search edge | no value | cannot check (18 crossings) |
| Bayonne, main contributor | -1.0 [-1.5, 0.0] | -1.0 [-1.5, 0.0] | none found |
| Annapolis | -1.0 | -1.0 [-1.0, -0.5] | none found |
| DC, two fleets on raw GPS (known +4.5, +5.0) | +4.5, +5.0 | +4.5 [4.5, 5.0], +5.0 [4.5, 5.5] | look |
| DC, the same two corrected (known 0, +3) | +0.5, +3.5 | +0.5 [0.0, 1.0], +3.5 [1.5, 4.0] | none found, cannot check |
| Laurens | +6.5 raw, 7 crossings | no value | cannot check (7 crossings) |

- **Curb ramps in contributors with an answer:** Annapolis 100%, Bayonne 98%, Lyon 55%, Laurens 0%.
- **False-pass control.** Moving every crossing by one distance (30 to 90 m, both ways) had given the study one false
  pass, at its search edge. Here, on five good
  fleets, none of 50 moves read `look`. On the two IGN fleets 1 of 20 did, and correctly: an 8.5 m lead with the
  crossings moved 30 m really is 22 m behind, and it read 22 m behind.
- **Drives listed in contributors read as `none_found`:** none in Bayonne, Annapolis or DC; two of the Lyon van's
  (+4.5 and +3.5 m, 11 crossings each, 0.9% of its ramps). Nobody has looked at whether those two are real.

## Why it does not refuse

- An earlier version with the same fit was tried against a gate frozen beforehand and **failed** it on one
  clause: Honolulu, known to be late, read "cannot check" and the bar wanted a refusal.
- It was then run over 15 towns and found nothing but the two Lyon contributors: two finds, one agency, one town.
  A second reference (ramps placed from other contributors' photos) agreed on one and did not confirm the other.
- No good fleet was called off in 408 draws from them, but the draws overlap and come from a handful of fleets.
- Most small contributors get no answer, so a gate would pass them silently or stop nearly every send.

## Limits

- It cannot say why an offset is there, nor see an error shared by the detector and every camera.
- OpenStreetMap's own position error was not measured. Lyon is a test town: nothing was chosen on this run of it, but
  the fault that prompted the check was found there.
- Row numbers follow size within one file, and are not the numbers of `gps_timing`. Use the sequence ids.
- GSV is not covered: it has no sequences or capture times.
- The crossings are one small Overpass query per run, cached in `osm_crossings.json` beside the streets (three
  waits of 30 to 120 s, one host; a partial answer is refused). It runs after `position_check.json` is written, so an
  outage costs only this report, and the next `main.py` pass or `scripts/position_check.py` fills it in.
