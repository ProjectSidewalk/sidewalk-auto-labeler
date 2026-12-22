# Outline ground truth

Issue 252. A page where the rater outlines every marked crosswalk of a panorama, one polygon per crosswalk, starting
from suggested shapes instead of a blank image. A crosswalk is an area, so an outline answers in one pass what card
ratings, pins and grouping passes answered in several, and it scores any later detector or segmenter without another
rating. Nothing here is sent to Project Sidewalk.

Commands: [commands.md](commands.md#outline-ground-truth). How the page works:
[architecture.md](architecture.md) "Outline pages". Rubric (`crosswalk_outline_v1`):
[outline-gt-rubric.md](outline-gt-rubric.md); it is a draft until the rater approves it, and the export carries the
text he saw.

**Status.** The tool is built and checked in browsers. No ground truth has been made with it. Which panoramas are
outlined first is provisional and is Jon's decision; so is whether crosswalks wholly beyond the range gate are skipped
(`--scope within_gate`, the default) or outlined (`--scope all_visible`).

## What we start from

| What we use | Licence | Role |
|---|---|---|
| Mask2Former Swin-L Mapillary Vistas (rev `4772b6bf`) | MIT code; weights CC BY-NC 4.0 upstream | proposes shapes (`Crosswalk - Plain`, `Lane Marking - Crosswalk`) |
| SAM 2.1 | Apache-2.0, ungated | shape from a point (a follow-up PR) |
| SAM 3 | SAM License (custom), gated | later: text-prompted proposals |
| Jon's earlier marks (244 exhaustive pass, recall285) | ours | seeds: existence |
| Project Sidewalk Crosswalk labels | CC0 | later: seeds at scale |
| MassDOT crosswalk polygons; DC planimetrics; OSM crossings | public domain; CC BY 4.0; ODbL | later: projected proposals, non-sealed sets only |
| Opus 5.6 crosswalk finder | offline, paid API at build time only | later: second-look points on non-sealed sets |

Weights trained on Vistas are non-commercial: fine for building ground truth, and worth stating if a model trained on
outlines that began as its suggestions is ever released.

## Sources and modes

`scripts/outline_proposals.py` turns each source into one schema, `outline_proposals/1`:

- `marks`: points the rater made on an earlier page (the 244 exhaustive export or RampNet's recall export, whose panoramas are a benchmark and are never
  trained on). A mark says
  a crosswalk is there; it has no shape. He never enters one again.
- `vistas_grid`: segmenter paint. At a mark, the paint component nearest it (within 0.02 pano widths) plus fragments
  with at most 1 degree of blank between them. A component that is another mark's own is never pulled in; one that two
  marks share is split between them. With no mark, every paint group of 16 cells or more that reaches below the range
  gate. The shape is the convex hull in the tangent plane, at most 12 corners.
- `file`: anything already in the schema.

`outline_gt.py build` gives each panorama a mode: `seeded` (his marks and the shapes made for them), `upfront` (marks
hidden, unprompted shapes shown) or `cold` (neither). Hidden marks stay in `page_items.json` and reach neither the page
nor the export, so on those panoramas the earlier marks are a real check. A mark inside the outline it seeded is
bookkeeping, and the report says so.

**Two cautions.** An outline that exists only because a model proposed it has `seed: null` and a `proposal_id` (or
`replaces`). When a model is scored against a set, give the score twice: on all outlines, and on those of the `upfront`
panoramas that hold one of the hidden marks (`match_points`). No script does that split yet; `report --marks` only counts
the outlines that hold none. And shapes from a segmenter
favour models trained on that segmenter's paint. A set outlined for scoring is never trained on.

**Sealed sets.** While a set's evaluation is still running, build with `--sealed`. It refuses:

- a shape whose seed is not one of that panorama's own marks;
- a shape that is not at its mark: it must hold the mark or pass within 3 degrees of it, and no corner may be both more
  than 5 degrees and more than 15 m of flat ground (camera at 2.6 m) from it. This holds for every source. The 15 m is a
  policy choice, open to tightening: a shape at its mark may still reach anywhere within 15 m of it on the ground. From a
  mark 3 m ahead of the camera, that includes ground almost 12 m behind the camera, 127 degrees of view from the mark;
- a source other than `marks` and `vistas_grid`, unless `--sealed-sources` names it, and any source whose id contains
  `massdot`, `osm`, `detector` or `opus_finder` even then: those fed, or are, the systems under test. A source is known
  only by its id, so whoever names one vouches for it, and whoever builds the file vouches for what it files under
  `vistas_grid`;
- an upfront panorama, or an output inside a git work tree.

Stdout has counts only, and errors name no pano. `outline_proposals.py ... --sealed` does the same for errors, and there
`vistas_grid` makes no unprompted shape and leaves a mark bare when its shape would break the distance rule.

## Geometry

`x = ((yaw + 180) / 360) mod 1`, `y = (90 - pitch) / 180` on the 2:1 image as served. Stored x is unwrapped: continuous
along the ring, first vertex in [0, 1), so a ring over the seam may run past 1 or below 0. Edges are great-circle arcs,
because that is what a straight edge on the road is and what the straight line in the viewer is. A straight line in x, y
would be 2.7 degrees off at the middle of a 90 degree wide crosswalk 6.7 degrees below the horizon. `outline_geom.py`
(stdlib) has `densify`, `point_in_polygon`, `distance_deg`, `iou` and `match_points`; use those, never flat x, y maths.

## Export: `outline_gt/1`

File name `<sheet>__<rater>__<UTC time>.json`. Top level: `schema`, `sheet`, `items_sha256_16`, `label_type`,
`question_id`, `rubric_text`, `rubric_sha256`, `judgment_kind` (`outline`), `unit` (`polygon`), `key`, `frame`, `edge`,
`seam`, `range_gate_deg`, `exhaustive_scope`, `rater`, `exported_at`, `n_panos`, `n_done`, `complete`,
`shown_to_rater`, `build` (commit and hashes of the code, suggestions, images and page config), `proposal_sources`,
`idle_cap_ms`, `panos`, `review_notes`. A complete example is `tests/data/outline_export_expected.json`.

Each entry of `panos`, keyed by pano id:

| Field | Meaning |
|---|---|
| `source`, `image_sha256`, `width`, `height`, `mode` | the image, and what was shown over it |
| `done`, `exhaustive_for` | `exhaustive_for` names the question only when done: then no outline means no crosswalk (within `exhaustive_scope`) |
| `opened_at`, `visits`, `active_ms`, `note` | every `t_*_ms` counts from `opened_at`; `active_ms` sums the gaps between inputs, each capped at `idle_cap_ms` |
| `seeds[]` | `id`, `kind`, `x`, `y`, `unsure`; `status`: `outlined`, `too_far`, `withdrawn` (he says the mark was wrong) or `undecided` |
| `proposals[]` | `id` (names the content), `source`, `seed`, `vertices` as he saw them; `status`: `accepted`, `replaced`, `rejected`, `too_far` or `undecided` |
| `polygons[]` | `id`, `vertices`, `origin`, `proposal_id`, `replaces[]`, `seed`, `flags[]` (`faded`, `partly hidden`, `extent unsure`), `reordered`, `t_first_ms`, `t_last_ms`, `active_ms`, `n_edits` |
| `draft` | only when an outline was unfinished at export: not ground truth, kept so that loading the file loses nothing |

Seeds and proposals also carry `polygon_id`, `t_shown_ms` (the last time the page flew there before the decision) and
`t_decided_ms`; they and the polygons carry the `rubric_sha256` and `proposals_sha256` in force at the time.

- `origin`: `proposal` = kept untouched, `edited` = kept and then a corner moved, `drawn` = his clicks.
- **`replaced` is not `rejected`.** Replaced means a real crosswalk with a wrong shape, or a second shape on a crosswalk
  that already has an outline (key `s`). Rejected means no crosswalk. Count only `rejected` against a segmenter's
  precision.
- `too_far` is never "no crosswalk", and an undecided item is not ground truth.
- A polygon's `active_ms` runs from the moment its item was shown (for a cold outline, from its first corner).

`outline_gt.py report` counts all of this for the panoramas marked done, split by band (inside the send band, beyond the
gate), with 95% Wilson intervals and no pano id. Shapes kept as offered and shapes kept and then corrected are separate
lines. Under `within_gate`, marks beyond the gate are listed as "not asked for" and are in no rate of missed marks.

## Browser check

The page's pure functions are tested under node. The page itself is checked by hand or by a script in a real browser
before a rater sees it: drawing and the three ways to close, a corner drag that must not move the view, every key once,
a held and a doubled Enter (one accept each), a press or click that is not taken (it must say why), Shift+D straight after
the last decision, Enter with the item panned out of view (it must bring it back, not keep it), Shift+click on a line (at once
after a plain click there too), a click on another suggestion's line and then an outline for it, a
first click with the page scrolled and the viewer not focused (the page must stay still), Done
refused while anything is open, a ring over the seam in the view and
the strip, the overlay against a Pannellum hotspot (within 2 px), reload in mid-outline, a second tab, export / clear /
import / export, keyboard only, 800 px wide, and every suggested shape by eye.

## Making the Vistas grids

`vistas_grid` reads PNGs of 0 other, 1 `Lane Marking - Crosswalk`, 2 `Crosswalk - Plain`, 3 `Lane Marking - General`.
The grids used so far were made on an Apple-silicon Mac (torch 2.16.0, transformers 5.27.1, MPS, about 4 s per
panorama) with the script below, run with `--union`. Without it each cell reads only the view whose axis is nearest, and
crosswalks were cut off at the borders between views.

What to expect of them, by eye on 30 recall285 panoramas: on zebra and ladder crosswalks the shape usually needs no
work. On two-line crosswalks it often covers only the road between the lines or a piece of one line. Brick and
coloured-paver crosswalks mostly get none. On the 20 drawn for a first set, 39 of 55 earlier marks have a shape; the
rest are drawn by hand.

<details><summary>make_vistas_grids.py</summary>

```python
"""Vistas crosswalk-paint grids for equirect panos on a Mac (MPS), for outline_proposals.py vistas_grid (#252).

Six 90-degree views (yaw 0, 60, ..., 300; pitch -20; 1024 x 1024) through Mask2Former Swin-L Mapillary Vistas at
rev 4772b6bf, scores upsampled bilinearly to the view size, argmax, pulled back to a 2048 x 1024 equirect grid
(each cell reads the view whose axis is nearest; cells no view covers are 0). Values: 0 other, 1 'Lane Marking -
Crosswalk', 2 'Crosswalk - Plain', 3 'Lane Marking - General'. Views and sampling: build_crosswalk_gate.view_maps /
render with the pitch set to -20 (vistas_pass.py's recipe). Resumable.

    HF_HUB_OFFLINE=1 python make_vistas_grids.py --repo <checkout> --ids ids.txt --images <dir of <id>.jpg> --out grids
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL, REV = 'facebook/mask2former-swin-large-mapillary-vistas-semantic', '4772b6bf101d91f2534c106dc524d906aeb3c68a'
CLASSES = {'Lane Marking - Crosswalk': 1, 'Crosswalk - Plain': 2, 'Lane Marking - General': 3}
GW, GH, PITCH, YAWS, VIEW = 2048, 1024, -20.0, (0, 60, 120, 180, 240, 300), 1024


def tables():
    """For each grid cell: the index of its view (-1: none), and that view's row and column."""
    lon = ((np.arange(GW) + .5) / GW - .5) * 2 * math.pi
    lat = (.5 - (np.arange(GH) + .5) / GH) * math.pi
    lon, lat = np.meshgrid(lon, lat)
    d = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    best = np.full((GH, GW), -1); score = np.full((GH, GW), -2.0)
    ii = np.zeros((GH, GW), int); jj = np.zeros((GH, GW), int)
    for k, yd in enumerate(YAWS):
        y, p = math.radians(yd), math.radians(PITCH)
        f = np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])
        r = np.cross([0., 1., 0.], f); r /= np.linalg.norm(r); up = np.cross(f, r)
        z = d @ f
        with np.errstate(divide='ignore', invalid='ignore'):
            u, v = (d @ r) / z, (d @ up) / z
        ok = (z > 0) & (np.abs(u) < 1) & (np.abs(v) < 1) & (z > score)
        best[ok], score[ok] = k, z[ok]
        ii[ok] = np.clip(((1 - v[ok]) / 2 * VIEW).astype(int), 0, VIEW - 1)
        jj[ok] = np.clip(((u[ok] + 1) / 2 * VIEW).astype(int), 0, VIEW - 1)
    return best, ii, jj


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument('--' + a, required=True) for a in ('repo', 'ids', 'images', 'out')]
    ap.add_argument('--union', action='store_true'); a = ap.parse_args()
    sys.path[:0] = [a.repo, a.repo + '/scripts']
    import build_crosswalk_gate as bcg
    bcg.PITCH = PITCH
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    proc = AutoImageProcessor.from_pretrained(MODEL, revision=REV); proc.size = {'height': VIEW, 'width': VIEW}
    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL, revision=REV).to(dev).eval()
    lut = np.zeros(len(model.config.id2label), np.uint8)
    for i, n in model.config.id2label.items():
        lut[int(i)] = CLASSES.get(n, 0)
    assert (lut > 0).sum() == 3
    maps = [bcg.view_maps(y) for y in YAWS]; best, ii, jj = tables()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for pid in Path(a.ids).read_text().split():
        dst = out / f'{pid}.png'
        if dst.exists():
            continue
        t0 = time.time(); src = np.asarray(Image.open(Path(a.images) / f'{pid}.jpg').convert('RGB'))
        grid = np.zeros((GH, GW), np.uint8)
        painted = np.zeros_like(grid)
        for k, (X, Y) in enumerate(maps):
            inp = {n: v.to(dev) for n, v in proc(images=bcg.render(src, X, Y), return_tensors='pt').items()}
            with torch.inference_mode():
                o = model(**inp)
                sem = torch.einsum('bqc,bqhw->bchw', o.class_queries_logits.softmax(-1)[..., :-1],
                                   o.masks_queries_logits.sigmoid())
                seg = torch.nn.functional.interpolate(sem, size=(VIEW, VIEW), mode='bilinear',
                                                      align_corners=False)[0].argmax(0).cpu().numpy()
            m = best == k
            grid[m] = lut[seg[ii[m], jj[m]]]
            if a.union:                     # paint any view sees, on top of the nearest view's reading
                extra = lut[seg]; r, c = np.nonzero((extra == 1) | (extra == 2))
                gx, gy = (X[r, c] * GW).astype(int) % GW, (Y[r, c] * GH).astype(int)
                painted[gy, gx] = extra[r, c]
        grid = np.where((painted > 0) & ~np.isin(grid, (1, 2)), painted, grid)
        tmp = dst.with_suffix('.tmp'); Image.fromarray(grid).save(tmp, 'PNG'); tmp.rename(dst)
        print(f'{dst.name[:4]}... paint cells {int(np.isin(grid, (1, 2)).sum())} {time.time() - t0:.1f} s', flush=True)
    print(torch.__version__, dev)


if __name__ == '__main__':
    main()
```

</details>
