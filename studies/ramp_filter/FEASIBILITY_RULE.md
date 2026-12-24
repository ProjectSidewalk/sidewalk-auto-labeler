# Stop rule for the feasibility check (written 2026-12-24 about 08:12 MST, before any count was read)

"Rejected" = net human Disagree >= 2, or a project lead voted Disagree and no human voted Agree. AI votes never count.
"Confirmed" = net human Agree >= 2, or a lead voted Agree and no human voted Disagree.
Every count is per (city, label_id); panoramas are the unit for intervals.

Go on to training only if all three hold. If one fails, report it and stop.

- **F1, enough.** At least 400 rejected curb-ramp labels on distinct panoramas whose pixels we can read, from at least
  10 cities, none with more than half.
- **F2, relevant.** The released detector itself reports a ramp (score >= 0.30, inside the benchmark match radius) at
  at least 200 rejected points, or at points where people confirmed a MISSING ramp. A rejected label the detector
  never repeats teaches nothing about the detector's own mistakes.
- **F3, separable.** Rolled or sloped curbs can be told from bad placement and other causes. Evidence, in order:
  1. human text (comments, descriptions, tags) that names the cause; or
  2. a blind cause read of a random sample of F2 points by a model. That read is an opinion, never truth, and it counts
     only if it first separates Rio Linda's 20 rolled corners from that town's other false detections and true ramps
     with balanced accuracy >= 0.75.
  The bar is an estimated 50 or more rolled/sloped-curb points outside Rio Linda, from at least 2 cities.
