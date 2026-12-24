# GPS timing in the position check (2026-12-24)

A raw GPS fix can trail or lead the photo it belongs to. That moves a pano **along** its street, so
the cross-track check passes it. `position_check.py` now also reports the lag of each Mapillary
contributor's raw fix (`gps_timing` in `position_check.json`), using `gps_lag.turn_lag`: at corners,
the heading from the images should turn when the travel direction does. It needs no truth.

**It blocks nothing.** `RULE` is unchanged, so existing checks stay valid, and `send_to_ps.py` does
not read the new field. Turning the proposal below into a gate is Jon's decision.

## Proposed refusal (`gps-lag-v1`)

Refuse when the raw fix is more than **0.5 s** off and undoing that moves the median submitted
position more than **3 m**. Three verdicts per contributor, and the summary prints the share of panos
under each:

- `propose_refusal`: over both limits.
- `ok`: judged, and neither of the other two.
- `cannot_judge`: not a pass. `reason` says why, and one of these holds:
  - too few turns, or no raw fix, image-derived heading, sequence or capture time;
  - the lag's 95% interval is wider than 0.5 s and not wholly past 0.5 s on one side;
  - no refusal, but the contributor's **sequences disagree**: more than **5%** of the panos sit in
    sequences whose own lag is over 0.5 s from the pooled one, or on the other side of the 0.5 s limit.

The pooled lag is an average, so without the last two a contributor with a quarter of the panos 3 s
late read as 0 s and `ok`. A sequence's own lag counts only when that sequence passes the same guards
(misfit, range end, interval; at least 25 samples in 5 turns). The 5% is of the panos in sequences that
can be read alone. How many could be read, and how many disagree, is printed for every judged
contributor.

| Run | Lag, s (95%) | Submitted position vs corrected, median | Sequences read alone (disagree) | Proposed |
|---|---|---|---|---|
| Honolulu (earlier code) | 3.06 (2.74, 3.35) | 26.2 m | not re-read | refuse |
| Laurens (local file, SfM submitted) | about -1.4 (this test reads -1.18; see Limits) | 3.9 m | 11 of 17 (0) | refuse |
| Petersburg (earlier code) | -0.20 (-0.32, -0.11) | 3.0 m | not re-read | ok before the sequence rule |
| Clovis | -0.04 (-0.05, -0.03) | 1.1 m | 30 of 133 (0) | ok |
| Juneau, largest contributor (92%) | 0.04 (0.01, 0.08) | 1.0 m | 3 of 15 (0) | ok |
| Annapolis | 0.00 (-0.01, 0.02) | 0.3 m | 21 of 139 (0) | ok |
| Morgantown | 0.03 (-0.05, 0.09) | 1.9 m | 10 of 67 (1) | **can't judge**: sequences disagree |
| Richmond | | | | can't judge: too few turns |

**Morgantown was `ok` before the sequence rule.** One sequence reads -0.88 s (-0.99, -0.65) and holds
5.4% of the panos that can be read alone, just over the 5% limit. Thinned twice as coarsely that
sequence can no longer be read and the run is `ok` again, so treat this as "one sequence to look at",
not as a bad run.

Rio Linda (-0.14 s) and one more run (0.05 s) were read with the original script, not through this
code. Neither has been through the sequence rule.

**Laurens is live on the raw fix**, which this test puts a median of about 6 m from the corrected
position (5.8 m by the original script). Its live labels were not checked against ground truth here.
Moving panos under live labels duplicates the labels, so this is a whole-city decision.

## Limits

- Set, not tested: only two bad cases exist, and both helped choose the limits.
- The sequence rule is also untested. Its 5% and the reuse of 0.5 s were chosen before it was run on any
  city. How a sequence's turns are counted was changed after the first run, because turns that follow
  each other closely were being chained into one. No run's verdict changed with it.
- Most sequences cannot be read alone (the table), so `ok` means no disagreement was *seen*. A late
  sequence with few turns stays hidden, except in how it widens the pooled interval.
- On one endless bend every lag fits equally well, and only the interval's width shows it. In 40
  synthetic contributors of that kind, 2 still had an interval that looked settled.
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
  where `lag_s` is null, with a reason, for a sequence that does not pass the guards alone.
- Richmond, which is live, cannot be judged: 5 sequences with enough turns are needed. Its second-largest
  contributor (21% of the panos) has 4, and 3 of them alone read a trail of 0.9 to 1.2 s with wide
  intervals. That is a reason to look, not a finding.
- GSV and Panoramax are not covered: they serve no second fix, and no capture time to the second is
  read here. Their checks carry `gps_timing: null`.
- When the raw fix is late or early, `reposition.py` to raw does not help. The check says so.
