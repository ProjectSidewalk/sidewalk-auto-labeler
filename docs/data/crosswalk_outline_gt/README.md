# Crosswalk outlines drawn by hand (issue 252)

Ground truth for **evaluation only: never train on these panoramas.** The files are the outline tool's exports, byte for byte
(`SHA256SUMS`). One rater, 2026-12-22 and 2026-12-23. The page showed no model output and no earlier marks.

| File | Panoramas | Outlines, near / far |
|---|---|---|
| `outline_252_recall285_pilot_v2__...164908Z.json` | 20 | 44 / 17 |
| `outline_diverse9_wave1_v1__...180456Z.json` | 48 | 108 / 19 |
| `outline_diverse9_wave2_v1__...185144Z.json` | 48 | 60 / 13 |

- **Format:** schema `outline_gt/1`. Each file carries its own rubric and frame. Vertices are normalized equirect (x, y), x is
  unwrapped across the 360-degree seam, and edges are great circles, so they curve on the flat image.
- **Far** (`beyond_gate`) means beyond the range gate, 5.625 degrees below the horizon. Only near crosswalks are exhaustive;
  far ones were drawn when the rater was unsure, so a missing far one means nothing.
- **Hidden parts:** a crosswalk is outlined whole, straight through whatever covers it, and flagged `partly hidden`.
- `done: true` with no polygons means the rater looked and found none nearby.
- In the first file, the first three panoramas were drawn under a draft of the rubric (file stamps them all v3); the draft
  had no rule for skipping far crosswalks.
- No images are included.
- **Leave three photos out of any score** (`scoring_exclusions.json`): two with the camera pitched about 90 degrees and one too
  washed out to judge. Decided before any model output on these photos was opened. That leaves 45 photos and 54 near
  outlines in the second 48-photo set.
