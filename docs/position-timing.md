# GPS timing in the position check (2026-12-24)

A raw GPS fix can trail or lead the photo it belongs to. That moves a pano **along** its street, so
the cross-track check passes it. `position_check.py` now also reports the lag of each Mapillary
contributor's raw fix (`gps_timing` in `position_check.json`), using `gps_lag.turn_lag`: at corners,
the heading from the images should turn when the travel direction does. It needs no truth.

**It blocks nothing.** `RULE` is unchanged, so existing checks stay valid, and `send_to_ps.py` does
not read the new field. Turning the proposal below into a gate is Jon's decision.

## Proposed refusal (`gps-lag-v1`)

Refuse when the raw fix is more than **0.5 s** off and undoing that moves the median submitted
position more than **3 m**. Each contributor gets one verdict, on the lag pooled over their sequences:

- `propose_refusal`: over both limits.
- `lag_small_move`: over 0.5 s, but the submitted positions are within 3 m of the corrected ones.
- `no_lag_found`: the pooled lag is within 0.5 s. **This certifies nothing**; read it with the coverage.
- `cannot_judge`: `reason` says why. Too few turns; no raw fix, image-derived heading, sequence or
  capture time; or a 95% interval wider than 0.5 s. A refusal alone may rest on a wider interval, if it
  lies wholly past 0.5 s on one side.

## What the pooled lag can hide

The pooled lag is an average: a contributor with half the panos 3 s late can read 0 s with an interval
0.03 s wide. So every verdict is printed with two more things, which never change it:

- **Coverage** (`coverage`): the share of the contributor's panos in sequences *read alone* (the same
  guards as the pooled lag, at least 25 samples in 5 turns, and an interval within 0.5 s), in sequences
  with turns that could not be read alone, and in sequences without usable turns.
- **What disagrees** (`disagreeing`): readings more than 0.5 s from the pooled lag, or from 0 where the
  pooled lag is itself within 0.5 s. Sequences read alone are listed as they are. The others are sorted by
  the way each one leans, and those leaning late, and those leaning early, are pooled into one reading
  each. If that reading's interval is within 0.5 s the line says `LOOK AT`. If not it says `not settled`,
  with the count and the share, since half a contributor could be in it.

A late sequence without usable turns is seen by neither. It is only in the "no usable turns" share.

| Run | Pooled lag, s (95%) | Submitted position vs corrected, median | Panos in sequences read alone / with turns, not alone / no turns | Verdict |
|---|---|---|---|---|
| Laurens (local file, SfM submitted) | about -1.4 (this test reads -1.18; see Limits) | 3.9 m | 66% / 31% / 3% | refuse |
| Annapolis | 0.00 (-0.01, 0.02) | 0.3 m | 13% / 32% / 55% | no lag found |
| Clovis | -0.04 (-0.05, -0.03) | 1.1 m | 14% / 29% / 58% | no lag found |
| Juneau, largest contributor (92%) | 0.04 (0.01, 0.08) | 1.0 m | 23% / 56% / 21% | no lag found |
| Morgantown | 0.03 (-0.05, 0.09) | 1.9 m | 9% / 38% / 53% | no lag found; 1 sequence to look at |
| Richmond | | | 0% read alone | can't judge: too few turns |
| Honolulu (earlier code) | 3.06 (2.74, 3.35) | 26.2 m | not re-read | refuse |
| Petersburg (earlier code) | -0.20 (-0.32, -0.11) | 3.0 m | not re-read | no lag found, by the pooled lag |

**Morgantown rests on little.** Its one sequence to look at reads -0.88 s (-0.99, -0.65), from 50 samples,
and holds 0.5% of the contributor's panos. The fit is weak (misfit 9.2 to 7.1 degrees, where eight
of the other nine sequences read alone are at 2.8 or less), and some other ways of counting turns leave it out of the list.
Another 11 sequences (5.5%) lean late or early without settling. None of this is a finding.

**Richmond rests on less.** It is live and cannot be judged. Three sequences of its second-largest
contributor, 62% of that contributor's panos, lean 0.9 to 1.2 s late. Each interval is wider than 0.5 s
and three sequences are too few to pool. That is a reason to look, not a finding.

Rio Linda (-0.14 s) and one more run (0.05 s) were read with the original script, not through this
code. Neither they nor Honolulu and Petersburg have been read sequence by sequence.

**Laurens is live on the raw fix**, which this test puts a median of about 6 m from the corrected
position (5.8 m by the original script). Its live labels were not checked against ground truth here.
Moving panos under live labels duplicates the labels, so this is a whole-city decision.

## Limits

- Set, not tested: only two bad cases exist, and both helped choose the limits.
- The listing of sequences is also untested on real mixed timing, because no run is known to have it. On
  synthetic contributors with 7% to 50% of the panos 0.6 to 3 s off, in sequences long or too short to
  read alone, it listed them every time (at 0.6 s, 22 of the 28 late sequences).
- "Leaning" sequences are picked for being off, so how many lean means little by itself, and an interval
  clear of 0 would prove nothing. Only a narrow one says that they share a lag.
- On one endless bend every lag fits equally well, and only the interval's width shows it. In 40
  synthetic contributors of that kind none had one within 0.5 s, but 2 had one wholly past 0.5 s, which the
  proposal would refuse.
- The interval is resampling spread, not accuracy. Laurens' lead is about 1.4 s (1.4 to 1.6) when
  fitted to ramp positions; this test reads 1.18 s (-1.20, -1.16), which does not cover it. Use 1.4 s
  for Laurens, and read any lag from this test as good to about 0.25 s. Both values are far past the
  0.5 s limit.
- Only panos with Mapillary's image-derived heading (`computed_compass_angle`) are used. The camera's
  own compass, which `camera_heading` falls back to, is often the GPS course: on Laurens it reads a
  0.95 s trail instead of the lead. Every pano in the runs above has the image-derived one.
- `raw_move_m` is the lag alone, in metres along the track. `submitted_move_m`, which the proposal
  reads, also holds any offset between the SfM and raw positions, so on an SfM run it can pass 3 m
  with little lag (Petersburg: 3.0 m at 0.2 s). The 0.5 s limit is what keeps that from a refusal.
- Thinning, on the five judged runs kept locally. Laurens is the only one with a lag, and it moves
  towards zero: dropping every other pano of each sequence gives -0.99 and -1.00 s (from -1.18); thinning
  again with `thin_panos` on a 10 m grid gives -1.13 (raw positions) and -1.17 (submitted). The other four
  move by at most 0.04 s. Fixing the camera's mount angle per sequence moves any of the five by at most
  0.01 s. Honolulu was not checked either way.
- A pano that would have to move past the end of its sequence's track cannot be corrected. It is left out
  of both medians and counted in `panos_not_shifted`.
- Contributors are numbered by size within one file, so a number can change between files of one run.
- A pano with an odd value or no sequence is left out. An error in this report is recorded as `gps_timing.error`
  and printed as NOT RUN; the cross-track check and its verdict are written as usual.
- The raw fix is always the one tested. On Mapillary's SfM position the test is nearly blind, because
  heading and position come from one reconstruction. An SfM run is judged by its distance from the
  corrected raw fix instead, which also counts ordinary SfM differences.
- One lag per contributor. Honolulu's differs by month (about 2.3 to 3.7 s); see `per_sequence`,
  where `lag_s` is null, with a reason, for a sequence under the guards. One with an interval over 0.5 s keeps
  its `lag_s` but is not read alone; `rough_lag_s` is unguarded and only says which way it leans.
- GSV and Panoramax are not covered: they serve no second fix, and no capture time to the second is
  read here. Their checks carry `gps_timing: null`.
- When the raw fix is late or early, `reposition.py` to raw does not help. The check says so.
