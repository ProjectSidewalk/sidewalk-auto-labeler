# Half precision (`--precision fp16`)

`main.py --precision fp16` runs the forward pass of the CurbRamp and Crosswalk detectors in
16-bit (CUDA autocast). It is about 1.5 to 2.5 times faster and finds nearly, not exactly, the
same points. The default is `fp32`, and 32-bit output has not changed by a byte.

**Use it for a new city, never inside one that already has labels.** Project Sidewalk cannot
withdraw a label, so one city keeps one precision.

## What was measured

2026-12-26, klone, one A40, PyTorch 2.13: 149 stored development photos (Juneau and seven other
cities, 4096 x 2048) through this repo's own code (`registry.load_detectors`, `main._process`,
`main.handle_result`), both detectors in one run. A point counts when it would be sent: at or above the
type's cut-off, after the rig mask and the range gate. Lost and gained compare fp16 with fp32.
No human truth was used, so whether the points that differ are right is unknown.

| Detector | Points, fp32 | Lost | Gained | Moved | Largest score change | GPU seconds per photo, fp32 / fp16 |
|---|---|---|---|---|---|---|
| CurbRamp, .30 | 333 | 0 | 1 | 7 | .0037 | 0.64 / 0.37 |
| Crosswalk (`crosswalk_s4`), .23 | 365 | 1 | 2 | 11 | .0075 | 0.69 / 0.45 |

- Lost: one crosswalk fell from .234 to .229. The three gained points are not threshold
  crossings: each is a second, weaker peak 18, 32 or 33 heatmap pixels from a stronger one, which
  32-bit did not list as a peak at all.
- Moved: the 18 points shift 1 to 5 heatmap pixels (4 to 20 image pixels), 12 of them by 1. A
  moved point is a new label to Project Sidewalk, so a city holding both would hold duplicates.
- Repeating fp32 on 20 photos gave identical points.
- Do not combine fp16 with `--batch-size 2` until it is measured properly. On the same 20 photos
  it lost and gained none against batch 1 but moved one point, and it was no faster: 0.83 s per
  photo for both detectors together, against 0.82 s at batch 1. (Each detector's own timer reads
  about 0.69 s there, because it includes waiting for the other one.)
- An earlier study with its own code measured 1.55 (L40S), 1.8 (A40) and 2.5 times (A100), with
  the same 0 lost and 1 gained for CurbRamp. These are speeds of the network alone; a run
  limited by downloads gains less.

`CurbRampDINOv3` was not measured, so the flag refuses it. So do machines without a CUDA GPU.
There is no bf16 option: it was as fast and moved scores by up to .02.

## How a mix is prevented

The key is `detection_precision`, written only for fp16. Absent means fp32, which covers
everything made before the flag. One value covers every label type of a run.

- **Run:** `manifest.json` binds it (`main.bind_precision`). Resuming at the other precision is
  refused.
- **Record:** each fp16 line of `results.jsonl` carries it. It is not sent to Project Sidewalk.
- **City:** `send_to_ps.py` (`check_detection_precision`) refuses a file that mixes the two, or
  one whose precision differs from a recorded campaign that sent the same label type: this
  file's own on any server, those beside it, and those in sibling `runs/*/` directories on the
  same server. `--allow-mixed-precision` overrides, and the submission record keeps the reason;
  from then on it reads as mixed, so resuming or another file needs the flag again. A dry run says
  what a real one would refuse. As with the decode and border guards, some campaigns are not seen:
  one with no readable submission record (killed before the first was written, say), one sent from a
  directory outside `runs/`, and any sibling when the results file is named by a real path with no
  `runs/` folder in it (runs reached by symlinks: use the path through `runs/`).
- **Other detector runners:** `reinfer.py` and `detect_from_store.py` detect at fp32 only and
  refuse an fp16 run.
- **Overflow:** an fp16 heatmap holding NaN or infinity fails that pano, and any batched with it;
  all are retried. It would otherwise be recorded as a pano with nothing in it.

Fusion and the analysis scripts do not look at the key. An fp16 run joined to a bundle exported
from an fp32 run loses the verdicts of the 2 to 3% of points that moved, with no warning.
