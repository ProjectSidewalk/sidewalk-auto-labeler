# Camera height from repeat views

`scripts/repeat_view_height.py` estimates a camera height per contributor and camera model for
Mapillary and Panoramax runs, using only the run's own detections. It is opt-in
(`fuse_sites.py --camera-height-m repeat-view`; `eval_sites.py` takes it too, as do
`eval_ps_clustering.py` and the other scripts that take `auto`, not run here). No default changes.

**Verdict.** It is a safeguard for unusual cameras, not a general improvement. In Laurens, whose
camera reads about 3.4 m, it raises recall at 2.5 m from 0.536 to 0.651. In the five other
Mapillary towns it changes little in either direction. Those are development towns. On one fresh
town, Lyon (Panoramax), it showed no gain, so the mode is not recommended for general use.

## How it works

A ramp seen on two different drives must land on one spot, and the height decides how far along
each ray it lands. The script pairs detections (confidence 0.55 and up) from different drives and
solves for the heights that bring each pair together. Pairing depends on the heights, so the two
steps alternate while the match radius shrinks from 8 m to 3 m. Photos of one drive are never
paired with each other: they share GPS error, which a height would absorb.

A group's height is used only if all of these hold. Otherwise its panos keep 2.6 m.

| check | limit |
|---|---|
| spread of the answer over starting heights 1.8, 2.6 and 3.4 m | at most 0.05 m |
| standard error, leaving out groups of 100 m blocks | at most 0.10 m |
| detections in the final pairs | at least 100 |
| 100 m blocks they cover | at least 10 |
| height | 1.0 to 4.5 m |

## Heights on the runs

`python scripts/repeat_view_height.py runs/<city>`: the largest groups, and every Richmond group
with an accepted height. "A" is instrument A of
[mapillary-camera-height.md](mapillary-camera-height.md) for the camera class.

| town | camera | panos | height (se), m | A, m |
|---|---|---:|---|---:|
| laurens | GoPro Max | 4,495 | 3.39 (0.085) | 4.31, extrapolated |
| richmond | iSTAR Pulsar, 3 contributors | 4,809 | 2.66 (0.024), 2.64 (0.018), 2.71 (0.030) | 2.60 |
| richmond | unknown | 891 | 2.71 (0.079) | 2.71 |
| richmond | GoPro Max, 1 of 3 contributors | 808 | 1.91 (0.033) | 1.98 |
| morgantown | GoPro Max | 51,692 | 2.41 (0.013) | 2.35 |
| clovis | GoPro Fusion, 2 spellings | 72,776 | 2.50 (0.026), 2.44 (0.068) | 2.42 |
| annapolis | Trimble MX7, 2 spellings | 53,232 | 2.36 (0.008), 2.35 (0.008) | 2.26 |
| juneau | Trimble MX7 | 4,589 | 2.26 (0.015) | not run |
| bayonne (Panoramax) | GoPro Max | 48,613 | abstains (spread 0.52) | not run |

## Effect on fusion

`eval_sites.py <city> --camera-height-m <mode> --out <dir>`. Laurens needs the benchmark split
`laurens_mapillary` linked under the name `laurens`. Precision is the same in all three columns
to within 0.006, because it is decided by verdicts, not by position.

| town | recall within 2.5 m: 2.34 m | 2.6 m | repeat-view |
|---|---:|---:|---:|
| laurens | 0.521 | 0.536 | **0.651** |
| richmond | 0.896 | 0.905 | 0.905 |
| juneau | 0.888 | 0.871 | 0.879 |
| annapolis | 0.880 | 0.880 | 0.876 |
| clovis | 0.854 | 0.874 | 0.848 |
| morgantown | 0.913 | 0.892 | 0.913 |

The reviewers' marks are placed with the same height as the sites, so part of a wrong height
cancels in this comparison.

## One fresh town

Lyon (Panoramax, 200 judged panos, 567 marks scored) was read once under a plan fixed beforehand,
in the same study as the tests below. The estimator accepted a height for 49% of its panos, 2.67
to 2.76 m for the three largest accepted groups. Against fusion at 2.34 m, average precision
changed by +0.003 [-0.024, +0.030] at 5 m, and by -0.005 [-0.073, +0.064] on the 75 judged panos
whose own height was accepted. The plan tested heights only if fusion first beat the server's
grouping, which it did not, so these numbers are descriptive. A loss of more than 0.02 is not
ruled out. No fresh Mapillary town has been scored.

## Why the earlier study applied nothing

[mapillary-camera-height.md](mapillary-camera-height.md) (#53, #87, #89) measured similar heights
and still kept 2.6 m. The heights mostly agree. The acceptance rules differ:

- Its last gate asked an estimator to recover planted heights within 0.10 m at the error model's
  full noise. **This estimator would fail that gate too**: at full noise and a planted 3.2 m it
  reads 0.8 m low for one small Richmond group and 0.56 m low in Laurens.
- The data look quieter than that. The median distance between paired detections is 1.1 to 1.8 m
  in the real runs. Simulated on the same camera positions it is about 1.3 m at a quarter of the
  model's noise, 1.9 m at half, and 2.0 to 2.1 m at full. At half noise the largest error for a
  planted 1.8 to 3.2 m was 0.16 m in the six Mapillary towns. #76 had already found the model
  about twice too noisy for Mapillary.
- It required two instruments to agree, and one of them (B) is pulled toward the height it starts
  from. In Laurens the other (A) extrapolated beyond its sweep.

This does not overturn that study's rule. It asks for less: an estimate that is stable, not one
validated at full noise. That is why the mode is opt-in.

## What was tried to break it

From an exploratory study whose scripts are not in this repo, on the six Mapillary towns:

- **Split by drive:** two random halves of the drives differ by at most 0.10 m in Juneau, Clovis,
  Morgantown and Annapolis. Laurens has too few drives for some splits; two that worked differ by
  0.10 and 0.20 m.
- **Placebo contributors:** splitting one contributor at random into two gives heights within
  0.05 m for each town's largest group, and 0.35 m apart for a Richmond group the rule rejects.
- **Shuffled dips:** with one contributor's dips shuffled among its ramps, the rule rejects 155 of
  160 runs. All 5 it accepts are in Richmond.
- **Less data:** on 832 random subsets of 4 to 128 blocks, the rule accepts 338. Their heights
  are within 0.07 m of the full run's in 90% of cases and within 0.24 m in all. The limits were
  chosen on these same subsets.
- **What it cannot separate:** a peak 2 heatmap px too low or too high moves the height by up to
  0.26 m, and a constant 1 degree nose tilt by up to 0.16 m. The result is an effective height
  for placing this detector's peaks, not a tape measure.

## Limits

- Agreement between views does not prove that a position is right. In Laurens the repeat views
  agree better on Mapillary's corrected positions than on the raw ones, yet ramps placed from
  time-corrected raw positions land closer to those seen in Google imagery (same study).
- A low camera whose ramps are seen only from opposite kerbs can abstain, because the 3.4 m start
  puts the two views more than 8 m apart.
- It needs CurbRamp detections. A Crosswalk-only file abstains everywhere.
- This mode changes `sites.jsonl` only. It does not move any label that is already live.
