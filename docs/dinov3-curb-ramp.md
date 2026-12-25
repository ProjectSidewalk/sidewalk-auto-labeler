# CurbRampDINOv3: a second curb-ramp model for new open-imagery towns

`--types CurbRampDINOv3` finds curb ramps with RampNet#107's DINOv3 model (seed 1) instead of the
released `projectsidewalk/rampnet-model`. It is for **new Mapillary and Panoramax towns only**.
Cities already live, and every Google Street View town, stay on `CurbRamp` at 0.30. The default
of every command is unchanged.

| | `CurbRamp` (released) | `CurbRampDINOv3` |
|---|---|---|
| Weights | Hugging Face `projectsidewalk/rampnet-model` | local `final_step_9378.pth`, sha256 `a0500c73...`, 359,842,530 bytes |
| Backbone | ConvNeXt V2 base | ConvNeXt base, DINOv3 pretraining |
| Sent at | 0.30 | **0.35** |
| Benchmark tier | 0.55 | none: no bundle has been judged for it |
| Stored down to, rig mask, decode, border | 0.1, on, argmax, exclude | the same, and fixed |
| Imagery | any source | Mapillary, Panoramax (`hd` asset) |
| Project Sidewalk receives | `CurbRamp`, `rampnet-model@...` | `CurbRamp`, `rampnet-dinov3@a0500c73a087`, trained 11-25-2026 |

**Why 0.35.** It was chosen for this one file, on nine reviewed open-imagery towns, after the
production filters. There it finds more ramps than the released model at 0.30 (recall +0.052, 95%
interval +0.005 to +0.094) at the same precision (+0.003). It is not better everywhere:
precision fell 0.068 on Richmond and 0.040 on Clovis. On one held-out city, read once, recall rose
0.057 and precision 0.027. Seed 2 of the same recipe needs 0.24, so another weights file is
another registry key with its own cut-off, never a second row under this one. On Google imagery
it gains nothing and loses precision.

## Run a new town

```bash
# 1. Weights: copy final_step_9378.pth from the lab's project storage (never into git).
#    klone: /gscratch/makelab/jonf/rampnet_dinov3_107_s1/checkpoints/   Needs timm >= 1.0.28.
export DINOV3_CHECKPOINT=/path/to/final_step_9378.pth

# 2. Detect. Mapillary needs MAPILLARY_ACCESS_TOKEN; for Panoramax ask its maintainers first.
python main.py <town>.geojson --name <town> --source mapillary --types CurbRampDINOv3
#    ...with crosswalks in the same pass (they still need their send gate):
#    --types CurbRampDINOv3,Crosswalk --crosswalk-checkpoint <pth>

# 3. Look, then dry-run. No --min-confidence: 0.35 is the only value accepted.
python send_to_ps.py runs/<town>/results.jsonl --dry-run --endpoint https://<host>/ai/submitLabelsOnPano

#    It prints every reason a real send would refuse, a recorded released-model campaign included.

# 4. In a reviewed commit, add '<host>': registry.CURB_RAMP_DINOV3 to CURB_RAMP_MODEL_HOSTS in
#    curb_ramp_model_guard.py, after checking that the server holds no curb ramps from the
#    released model. Run the tests, which check the entry's format, then send as usual.
#    A malformed entry stops EVERY curb-ramp send from that checkout, live cities included. That is
#    on purpose: a one-line commit fixes a stopped send, but a released-model label in this
#    town could never be taken back.
```

**One curb-ramp model per server.** Labels cannot be taken back, so `send_to_ps.py` refuses,
with no override: a DINOv3 file to a host not in `CURB_RAMP_MODEL_HOSTS`; a released-model file
to a host that is; either, when a submission record shows the other model already sent there (read from the
file's folder and every `runs/` it is reached through, this checkout's included; another clone's are not seen); a file holding both; a DINOv3 file with a Google pano; any `--min-confidence` but 0.35.
A listed town stays on this model: it cannot take Google imagery later without a decision about
its existing labels.

**Send from the checkout that holds the run.** `send_to_ps.py` run from another clone can miss even the
file's own `runs/`, when the file is named by a symlink's target or from inside a linked folder. Then
it sees no recorded campaign, and only the host table protects the town.

**The table knows host names only.** An IP address or a DNS alias of a listed town is not recognised, so
always send to the listed name.

**Update every checkout that sends.** One from 2026-10-28 (#168) or later stops on a DINOv3 file, as an
unknown type. An earlier one does not: it posts the file at 0.30 with `label_type`
`CurbRampDINOv3`, and whether Project Sidewalk rejects that is unverified. No older checkout has the host
table, so each would still send a *released-model* file to a listed town.

## Who reads its records

The model has its own registry key, not a flag on `CurbRamp`, so a tool that does not know it
refuses the file rather than applying 0.30 or 0.55.

- **0.35:** `send_to_ps.py`, `fuse_sites.py --label-type CurbRampDINOv3`, the position check's
  report, `coverage_check.py` and `review_order.py` (which replay what was sent). Fusion's
  association settings are the released model's; none was tuned for this one.
- **Refuse:** bands; `eval_sites.py`, `eval_ps_clustering.py` and `export_benchmark.py --bundle` (no
  benchmark tier); every tool that loads `CurbRamp` through `fuse_sites.load_results`; `reinfer.py`,
  `detect_from_store.py`, `agree_rate.py`, `provenance_gate.py`, `run_census.py`,
  `thinning_experiment.py`, `label_frame_beta.py` and `server_agree_check.py --results`.
- **Study scripts** that read fixed, released-model cities were left alone. Do not point one at a
  DINOv3 run.

## Licence

The weights derive from Meta's DINOv3 and are under the
[DINOv3 License](licenses/DINOv3-LICENSE.md), **not this repository's MIT licence**. In short (the
licence text governs): anyone given the weights or a derivative must get them under that
agreement with a copy of it; publications that use them must acknowledge DINOv3; and military,
weapons, nuclear, espionage and ITAR uses are barred. This repository holds no weights and no
Meta code: `detectors/rampnet_keypoint.py` only names timm's architecture.

## Does the labeler reproduce the study?

Yes, exactly (2026-12-24, the detector code of commit `b1c752f`, one A40, torch 2.6.0, timm 1.0.28, scikit-image 0.25.2, fp32). On the 968
stored photos of eight reviewed towns (Bayonne on Panoramax; Annapolis, Budapest District 5,
Clovis, Juneau, Laurens, Morgantown and Richmond on Mapillary), all 3,007 detections at 0.1 and
above fall on the same heatmap pixel with the same confidence as the peaks the 0.35 cut-off was
chosen on. `send_to_ps.py` turns them into the same 2,054 labels. scikit-image 0.26.0, the version
`requirements.txt` pins, finds the same peaks on the 40 heatmaps it was tried on. The Crosswalk detector's
heatmaps are bit-identical before and after the `rampnet_keypoint.py` update (5 photos).

This covers the detector on stored photos. It does not cover photos fetched live from a provider,
another GPU or timm version, or the held-out city, whose photos are no longer stored.
