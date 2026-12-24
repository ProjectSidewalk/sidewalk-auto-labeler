# GPS timing in the position check (2026-12-24)

A raw GPS fix can trail or lead the photo it belongs to. That moves a pano **along** its street, so
the cross-track check passes it. `position_check.py` now also reports the lag of each Mapillary
contributor's raw fix (`gps_timing` in `position_check.json`), using `gps_lag.turn_lag`: at corners,
the heading from the images should turn when the travel direction does. It needs no truth.

**It blocks nothing.** `RULE` is unchanged, so existing checks stay valid, and `send_to_ps.py` does
not read the new field. Turning the proposal below into a gate is Jon's decision.

## Proposed refusal (`gps-lag-v1`)

Refuse when the raw fix is more than **0.5 s** off and undoing that moves the median submitted
position more than **3 m**. Three verdicts: `ok`, `propose_refusal`, and `cannot_judge`, which is not
a pass. The run-level line prints the share of panos under each.

| Run | Lag, s (95%) | Submitted position vs corrected, median | Proposed |
|---|---|---|---|
| Honolulu | 3.06 (2.74, 3.35) | 26.2 m | refuse |
| Laurens (local file, SfM submitted) | about -1.4 (this test reads -1.18; see Limits) | 4.0 m | refuse |
| Petersburg | -0.20 (-0.32, -0.11) | 3.0 m | ok |
| Clovis | -0.04 (-0.05, -0.03) | 1.0 m | ok |
| Juneau | 0.04 (0.01, 0.08) | 1.0 m | ok |
| Morgantown | 0.03 (-0.05, 0.09) | 1.9 m | ok |
| Annapolis | 0.00 (-0.01, 0.01) | 0.3 m | ok |
| Richmond | | | can't judge: too few turns |

Rio Linda (-0.14 s) and one more run (0.05 s) were read with the original script, not through this
code, and would be ok.

**Laurens is live on the raw fix**, which this test puts a median of about 6 m from the corrected
position (5.8 m by the original script). Its live labels were not checked against ground truth here.
Moving panos under live labels duplicates the labels, so this is a whole-city decision.

## Limits

- Set, not tested: only two bad cases exist, and both helped choose the limits.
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
- Checked on the five runs kept locally: thinning twice as coarsely moves the lag by at most 0.12 s
  (Laurens, the only one of the five with a lag: -1.18 to -1.06 s, so towards zero), and fixing the
  camera's mount angle per sequence by at most 0.01 s. Honolulu was not checked this way.
- A pano with an odd value or no sequence is left out. An error in this report is recorded as `gps_timing.error` and printed as NOT RUN; the cross-track
  check and its verdict are written as usual.
- The raw fix is always the one tested. On Mapillary's SfM position the test is nearly blind, because
  heading and position come from one reconstruction. An SfM run is judged by its distance from the
  corrected raw fix instead, which also counts ordinary SfM differences.
- One lag per contributor. Honolulu's differs by month (about 2.3 to 3.7 s); see `per_sequence`.
- Richmond, which is live, cannot be judged: 5 sequences with enough turns are needed.
- GSV and Panoramax are not covered: they serve no second fix, and no capture time to the second is
  read here.
- When the raw fix is late, `reposition.py` to raw does not help. The check says so.
