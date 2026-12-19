# G1: line port vs SDOT (issue 246, build plan A5), 2026-12-18

`g1.json` is the gate-of-record run (`--frozen`, clean tree at the commit it records). Inputs:
Planning `reference/sidewalk-presence-sdot-study` `results/sp_face.csv.gz` (sha 3768d98a…),
its `data/sidewalks.geojson.gz`, and the Seattle PS streets pull; sha256 of each is in the JSON.

**Edges compared.** 14,986 of the study's 22,391 edges. 4,175 are gone from today's streets API
and 3,230 were re-cut since the study (geodesic length moved > 0.05 m); both are skipped, since
they are not the edges the SQL measured. Gate set: in-scope faces on eligible way types, >= 40 m:
26,984 faces.

| run | whole-face agree | |d built_frac| <= 0.05 | curved | side mismatches (one-sided straight) |
|---|---|---|---|---|
| a: study.sql parity | 1.0000 | 1.0000 | 1.0000 | 0 / 1,082 |
| b: plan recipe, gap 0 | 0.9860 | 0.9767 | 0.8876 | 4 / 1,082 |
| b: plan recipe, gap 8 m | 0.9853 | 0.9744 | 0.8822 | 4 / 1,082 |

**(a) PASSES every G1 bar.** The port reproduces the SQL exactly once it locates fractions where
the SQL did: `ST_LineLocatePoint` on 4326 geometry is planar in degrees. The first attempt, in
metres, missed on curved edges and on re-cut edges.

**(b) is for Jon (build plan A5 b):** it does not meet the 0.95 curved bar, so every face it moves
is listed in `g1_b_plan_gap{0,8}_moved_faces.csv` (706 / 765 faces; whole-face class change or
|d| > 0.05). What drives it:
- **Curved edges are mostly the SQL's degree distortion, not the plan recipe.** On the 925 curved
  gate faces, the SQL's own logic run in metres agrees with the SQL in degrees on only 0.917; the
  plan recipe agrees with SQL-in-metres on 0.918.
- **Straight edges:** clipping to the corridor plus the 30 deg filter differ from the SQL's clip
  between the edge's located ends; class moves are mostly full present <-> partial.
- **The 4 side mismatches** are SDOT lines lying 1–4 m from the PS centerline, i.e. a mis-registered
  centerline that the sidewalk crosses; geometry alone can't side them. One is a 7 m edge (outside
  the gate's 40 m floor).
- Side is one per clipped piece, as plan 2.3 states, by the length-weighted majority of local
  signs (build plan r3 A2 had said per segment; per piece matched SDOT on more faces).

**Jon's decision, 2026-12-18:** the plan recipe goes ahead as is, with the curved-edge gap and the
moved-face lists on record, plus a **side-ambiguous guard**: a built piece whose length-weighted
median offset from the PS centerline is under 3 m flags both faces of the edge as unknown
(`SIDE_AMBIGUOUS_M`). On Seattle it flags 498 faces; one-sided side mismatches fall to 2 / 1,020
(one is the 7 m edge). Whole-face agreement with SDOT reads 0.972 with the guard, because flagged
faces count as unknown (`g1_plan_side_ambiguous.json`, `g1_b_plan_gap8_moved_faces_guarded.csv`).
