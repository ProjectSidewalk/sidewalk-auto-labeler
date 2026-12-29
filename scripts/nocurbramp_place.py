#!/usr/bin/env python3
"""Move NoCurbRamp proposals onto the curb the panorama shows (rule D2, issue #169).

Runs between ``corner_labels.py build`` and ``corner_labels.py export``. The rule itself is
curb_placement.py; this script finds the panoramas, runs the segmenter and keeps the records.

    B=<build dir>; W=<work dir>                       # B holds proposals.jsonl and build.json
    python scripts/nocurbramp_place.py draw  --dir $B --out $W/order.csv --stratum residential
    python scripts/nocurbramp_place.py place --dir $B --panos <store> --work $W [--order $W/order.csv]
    python scripts/corner_labels.py export --dir $B --proposals $B/proposals.placed.jsonl --endpoint ... --out ... --nothing-sent

draw     one seeded order of corners, one per intersection, for a pilot. Leaves out every
         intersection of --exclude-units and every corner a pano of --exclude-panos could label (a
         pano already sent: the server refuses a second AI label of a type on it). --on-disk <store>
         draws only corners whose first panorama is there, for a pilot without new downloads.
         Residential corners only: --stratum can draw others for a study, but export leaves them out.
place    walks the corners in that order (every residential proposal, by key, without --order) and writes
         beside build.json: proposals.placed.jsonl (what export reads), proposals.placed.json (its
         record) and unplaced.csv (every corner without a label, with the reason). --labels N stops
         at N labels. A corner whose panorama is not in --panos stops the run, which lists what to
         fetch in <work>/panos_needed.txt; --skip-missing labels the others instead, and a file
         built that way is no longer the head of the order. Label maps are cached in <work>/seg,
         so a stopped run resumes.

--panos is a local pano store, <id[:2]>/<id>.jpg or <id>.jpg. Nothing here fetches a panorama or
sends a label. torch and transformers are imported only when a view has to be segmented (about 5 s
a view on a laptop CPU; the evidence was made on one, in fp32).
"""
import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import corner_inventory as ci  # noqa: E402
import corner_labels as cl  # noqa: E402
import curb_placement as cp  # noqa: E402
import footway_segmentation as fs  # noqa: E402
from store_frame import is_wrong_frame  # noqa: E402

RECORD_SCHEMA = 'sidewalk-auto-labeler.nocurbramp_place/1'
PLACED = 'proposals.placed.jsonl'
SOURCE_W = 8192            # panos are resized to this before the view is cut
DRAW_SEED = 20261227
EXPECTED_YIELD = 0.7       # labels per corner tried (0.775 and 0.769 on the two Vancouver samples)


# ---------------------------------------------------------------------------- draw

def draw(proposals, seed=DRAW_SEED, strata=cl.SEND_STRATA, used_units=(), used_panos=()):
    """The proposals of one seeded order, at most one per unit (its first corner in the order).

    A proposal goes when its unit is in used_units, or when any pano that could carry its label is
    in used_panos. Every prefix of the order is a random draw, so a pilot is always its head.

    >>> ps = [{'key': f'u{i}#{c}', 'unit': f'u{i}', 'stratum': 'residential',
    ...        'pano': {'pano_id': f'p{i}'}, 'source': {'runner_ups': []}}
    ...       for i in range(4) for c in range(2)]
    >>> sorted(p['unit'] for p in draw(ps, used_units={'u1'}, used_panos={'p2'}))
    ['u0', 'u3']
    """
    pool = sorted((p for p in proposals if p['stratum'] in strata),
                  key=lambda p: p['key'])
    out, units = [], set(used_units)
    for p in random.Random(seed).sample(pool, len(pool)):
        if p['unit'] in units or set(view_pano_ids(p)) & set(used_panos):
            continue
        units.add(p['unit'])
        out.append(p)
    return out


def read_ids(paths):
    """The ids in text files, one per line; blank lines and #-comments ignored."""
    out = set()
    for path in paths or ():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            if line.split('#', 1)[0].strip():
                out.add(line.split('#', 1)[0].strip())
    return out


def cmd_draw(a):
    build, proposals = load_proposals(a.dir)
    units, panos = read_ids(a.exclude_units), read_ids(a.exclude_panos)
    unknown = units - {p['unit'] for p in proposals}
    pool = [p for p in proposals if not a.on_disk or store_path(a.on_disk, view_pano_ids(p)[0])]
    strata = a.stratum or list(cl.SEND_STRATA)
    order = draw(pool, a.seed, strata, units, panos)
    if not order:
        raise SystemExit('no corner is left to draw')
    out = Path(a.out)
    ci.write_csv_lf(out, ['order', 'key'],
                    [{'order': i, 'key': p['key']} for i, p in enumerate(order, 1)])
    rec = {'rule': 'random.Random(seed).sample over the sorted keys; the first corner of each unit',
           'seed': a.seed, 'strata': strata, 'proposals_sha256':
           build['outputs']['proposals']['sha256'], 'corners': len(order),
           'only_panos_on_disk': bool(a.on_disk), 'excluded_units': len(units),
           'excluded_units_not_proposed': len(unknown),
           'excluded_panos': len(panos),
           'inputs': {Path(f).name: ci.sha256_file(f)
                      for f in [*(a.exclude_units or ()), *(a.exclude_panos or ())]},
           'order': cl.file_record(out)}
    ci.write_text_lf(out.with_suffix('.json'), json.dumps(rec, indent=1) + '\n')
    print(f'{len(order)} corners, one per intersection, seed {a.seed} -> {out}')


def read_order(path, by_key):
    """The proposals an order CSV names, in its order. A repeated or unknown key is refused."""
    with open(path, encoding='utf-8', newline='') as f:
        keys = [r['key'] for r in csv.DictReader(f)]
    bad = [k for k, n in Counter(keys).items() if n > 1 or k not in by_key]
    if bad:
        raise SystemExit(f'{path}: {len(bad)} key(s) repeated or not in the proposals, '
                         f'e.g. {bad[:3]}')
    return [by_key[k] for k in keys]


# --------------------------------------------------------------------------- views

def view_pano_ids(proposal):
    """The panos that may carry this corner's label, in order: the chosen one, then the nearest of
    the others (corner_labels.choose_pano's runner-ups)."""
    ids = [proposal['pano']['pano_id']] + [r['pano_id'] for r in proposal['source']['runner_ups']]
    return ids[:cp.MAX_VIEWS]


def view_centre(pano, lat, lng):
    """Normalized x of the corner point in a pano, the centre of the view cut from it.

    No range limit: the build already held the pano to 25 m, and it measured before the corner was
    rounded to 6 decimals, which can put a corner at the limit a few centimetres past it."""
    return round(cl.project(pano, lat, lng, max_range_m=math.inf).x_norm % 1.0, 6)


class MissingPano(Exception):
    """A view's panorama is not in the store (or is not the whole panorama)."""


def store_path(store, pano_id):
    """The pano's JPEG in a store, sharded or flat, or None."""
    return next((p for p in (Path(store) / pano_id[:2] / f'{pano_id}.jpg',
                             Path(store) / f'{pano_id}.jpg') if p.is_file()), None)


def cut_view(store, pano_id, recorded, x):
    """(VIEW_PX, VIEW_PX, 3) uint8: the view towards normalized x, cut from the stored pano."""
    from PIL import Image
    path = store_path(store, pano_id)
    if path is None:
        raise MissingPano(pano_id)
    # A pano is 134 MP, over PIL's decompression-bomb warning.
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as im:
            if is_wrong_frame(im.size, recorded):
                raise MissingPano(pano_id)
            full = np.asarray(im.convert('RGB').resize((SOURCE_W, SOURCE_W // 2), Image.LANCZOS))
    except OSError:       # truncated, or not an image
        raise MissingPano(pano_id) from None
    px, py = fs.tile_pixel_to_equirect(cp.view_heading_deg(x), cp.VIEW_PITCH_DEG, cp.VIEW_PX,
                                       cp.VIEW_FOV_DEG)
    return np.clip(np.rint(fs.sample_bilinear(full, px, py)), 0, 255).astype(np.uint8)


class Segmenter:
    """Mask2Former Swin-L, Mapillary Vistas, at the study's pinned revision: image -> class ids."""

    def __init__(self, device='cpu', offline=True):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        kw = {'revision': fs.MODEL_REVISION, 'local_files_only': offline}
        self.torch, self.device = torch, device
        self.processor = AutoImageProcessor.from_pretrained(fs.MODEL_ID, **kw)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
            fs.MODEL_ID, **kw).eval().to(device)
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def __call__(self, image):
        from PIL import Image
        torch = self.torch
        inp = self.processor(images=[Image.fromarray(image)], return_tensors='pt', do_resize=False)
        with torch.inference_mode():
            o = self.model(**{k: inp[k].to(self.device) for k in ('pixel_values', 'pixel_mask')})
            cls = o.class_queries_logits.softmax(-1)[..., :-1]
            sem = torch.einsum('bqc,bqhw->bchw', cls, o.masks_queries_logits.sigmoid())
            ids = torch.nn.functional.interpolate(sem, size=image.shape[:2], mode='bilinear',
                                                  align_corners=False)[0].argmax(0)
        return ids.to(torch.uint8).cpu().numpy()


class LabelMaps:
    """Class-id maps by (pano, view centre), cut and segmented on first use, cached as PNG."""

    def __init__(self, store, work, panos, segmenter=Segmenter):
        self.store, self.panos, self._make, self._model = store, panos, segmenter, None
        self.dir = Path(work) / 'seg' / fs.MODEL_REVISION[:12]
        self.dir.mkdir(parents=True, exist_ok=True)
        self._codes = None

    def model(self):
        self._model = self._model or self._make()
        return self._model

    def codes(self):
        """The grid-code table, from the class names kept beside the cache."""
        if self._codes is None:
            names = self.dir / 'id2label.json'
            if not names.exists():
                ci.write_text_lf(names, json.dumps(self.model().id2label) + '\n')
            self._codes = cp.code_table(json.loads(names.read_text(encoding='utf-8')))
        return self._codes

    def path(self, pano_id, x):
        return self.dir / f'{pano_id}_{x:.6f}.png'

    def view(self, pano_id, lat, lng):
        """The curb_placement.View of a corner point in a pano. Raises MissingPano."""
        from PIL import Image
        pano = self.panos[pano_id]
        x = view_centre(pano, lat, lng)
        png = self.path(pano_id, x)
        if not png.exists():
            image = cut_view(self.store, pano_id, (pano['width'], pano['height']), x)
            tmp = png.with_suffix('.tmp')
            Image.fromarray(self.model()(image)).save(tmp, 'PNG')
            os.replace(tmp, png)       # never leave half a map to be read as a whole one
        with Image.open(png) as im:
            return cp.View(pano, x, self.codes()[np.asarray(im)])


# --------------------------------------------------------------------------- place

def placed_proposal(proposal, spot, pano_id, pano, order):
    """The proposal with its label on the curb: pano, pixel and range are the placed label's, `rank`
    is its position in the order (export sorts by it) and `placement` says how it got there.
    `label_point` stays the map point the search started from."""
    enu = cl.geo.LocalFrame(pano['lat'], pano['lng']).to_enu(spot.lat, spot.lng)
    return {**proposal,
            'pano': {'pano_id': pano_id, 'run': pano['run'], 'capture_date': pano['capture_date'],
                     'lat': pano['lat'], 'lng': pano['lng'], 'heading_deg': cl.r2(pano['heading']),
                     'width': pano['width'], 'height': pano['height']},
            'x_normalized': spot.x, 'y_normalized': spot.y,
            'range_m': cl.r2(float(np.hypot(*enu))), 'rank': order,
            'placement': {'rule': cp.RULE, 'view': spot.view + 1, 'lat': cl.r6(spot.lat),
                          'lng': cl.r6(spot.lng), 'moved_m': spot.moved_m, 'walk_m2': spot.walk_m2}}


def place_corner(proposal, unit, maps, order=None):
    """(placed proposal, None) or (None, reason) for one corner. Raises MissingPano."""
    ids = view_pano_ids(proposal)
    lp = proposal['label_point']
    spot, why = cp.place((maps.view(i, proposal['lat'], proposal['lng']) for i in ids),
                         lp['lat'], lp['lng'], unit, proposal['source']['sector'])
    if spot is None:
        return None, why
    pid = ids[spot.view]
    return placed_proposal(proposal, spot, pid, maps.panos[pid], order), None


def load_proposals(d):
    """(build.json, proposals) of a build directory; refuses a file build.json does not record and
    a build without label points."""
    build = cl.load_build(d)
    path = Path(d) / 'proposals.jsonl'
    cl.check_file(path, build['outputs']['proposals'], path.name)
    proposals = ci.read_jsonl(path)
    if not all('label_point' in p for p in proposals):
        raise SystemExit(f'{path}: rule {cp.RULE} starts from the site-median label point; rebuild '
                         f'with --label-point site-median')
    return build, proposals


def cmd_place(a, segmenter=None):
    build, proposals = load_proposals(a.dir)
    tool = dict(cl.tool_version(), file='scripts/nocurbramp_place.py')
    if tool['dirty'] and not a.allow_dirty:
        raise SystemExit('the code has uncommitted edits, so the labels\' model_id would not name '
                         'the code that placed them (--allow-dirty)')
    todo = (read_order(a.order, {p['key']: p for p in proposals}) if a.order else
            sorted((p for p in proposals if p['stratum'] in cl.SEND_STRATA), key=lambda p: p['key']))
    table = build['inputs']['corners_full']
    cl.check_file(table['path'], table, 'corners_full')
    want = {p['unit'] for p in todo}
    units = {u['unit']: u for u in ci.read_jsonl(table['path']) if u['unit'] in want}
    runs = cl.run_results_paths(build)
    for run, rec in runs.items():
        cl.check_file(rec['path'], rec, f'results of run {run}')
    panos = cl.load_pano_index([(n, r['path']) for n, r in sorted(runs.items())],
                               {i for p in todo for i in view_pano_ids(p)})
    maps = LabelMaps(a.panos, a.work, panos,
                     segmenter or (lambda: Segmenter(a.device, not a.download_model)))
    placed, unplaced, missing, unusable = [], [], [], set()
    for n, p in enumerate(todo, 1):
        try:
            got, why = place_corner(p, units[p['unit']], maps, n)
        except MissingPano as e:
            missing.append(p)
            unusable.add(e.args[0])
            got, why = None, 'pano_not_in_store'
        if got:
            placed.append(got)
        else:
            unplaced.append({'order': n, 'key': p['key'], 'reason': why})
        if n % 25 == 0:
            print(f'{n}/{len(todo)}: {len(placed)} labels', flush=True)
        # With panos missing this run only makes the list of what to fetch: go far enough down the
        # order that one trip should be enough.
        expected = 0 if a.skip_missing else EXPECTED_YIELD * len(missing)
        if a.labels and len(placed) + expected >= a.labels:
            break
    if missing and not a.skip_missing:
        need = Path(a.work) / 'panos_needed.txt'
        ids = sorted({i for p in missing for i in view_pano_ids(p)
                      if i in unusable or not store_path(a.panos, i)})
        ci.write_text_lf(need, ''.join(f'{i[:2]}/{i}.jpg\n' for i in ids))
        raise SystemExit(f'{len(missing)} corner(s) need {len(ids)} panorama(s) that are not in '
                         f'{a.panos}: see {need}. Fetch them and run this again, or --skip-missing')
    if not placed:
        raise SystemExit('no corner got a label')
    out = Path(a.dir) / PLACED
    ci.write_jsonl_lf(out, placed)
    ci.write_csv_lf(out.with_name('unplaced.csv'), ['order', 'key', 'reason'], unplaced)
    rec = {'schema': RECORD_SCHEMA, 'placed_at': ci.utc_now(), 'tool': tool, 'rule': cp.RULE,
           'rule_date': cp.RULE_DATE, 'segmenter': {'id': fs.MODEL_ID, 'revision': fs.MODEL_REVISION},
           'proposals_sha256': build['outputs']['proposals']['sha256'],
           'order_sha256': ci.sha256_file(a.order) if a.order else None,
           'labels_asked': a.labels, 'corners_tried': len(placed) + len(unplaced),
           'reasons': dict(sorted(Counter(u['reason'] for u in unplaced).items())),
           'labels_by_view': dict(sorted(Counter(p['placement']['view'] for p in placed).items())),
           'corners_skipped_no_pano': len(missing), 'output': cl.file_record(out)}
    ci.write_text_lf(out.with_suffix('.json'), json.dumps(rec, indent=1) + '\n')
    print(f'{len(placed)} labels from {rec["corners_tried"]} corners {rec["reasons"]} -> {out}')
    if a.labels and len(placed) < a.labels:
        print(f'WARNING: {len(placed)} labels, {a.labels} asked')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('draw', help='a seeded pilot order, one corner per intersection')
    d.add_argument('--dir', required=True, help='corner_labels.py build directory')
    d.add_argument('--out', required=True, help='order CSV (its record is written beside it)')
    d.add_argument('--seed', type=int, default=DRAW_SEED)
    d.add_argument('--stratum', action='append', choices=cl.STRATA, help='repeatable; default residential, the only one export sends')
    d.add_argument('--exclude-units', action='append', help='text file of unit ids (repeatable)')
    d.add_argument('--exclude-panos', action='append', help='text file of pano ids (repeatable)')
    d.add_argument('--on-disk', help='pano store: draw only corners whose first panorama is there')
    d.set_defaults(fn=cmd_draw)
    p = sub.add_parser('place', help='place the labels')
    p.add_argument('--dir', required=True, help='corner_labels.py build directory')
    p.add_argument('--panos', required=True, help='local pano store')
    p.add_argument('--work', required=True, help='cache directory for the label maps')
    p.add_argument('--order', help='order CSV from draw; default every residential proposal')
    p.add_argument('--labels', type=int, help='stop at this many labels')
    p.add_argument('--skip-missing', action='store_true',
                   help='leave out corners whose panorama is not in --panos (recorded)')
    p.add_argument('--device', default='cpu')
    p.add_argument('--download-model', action='store_true',
                   help='let transformers fetch the segmenter; default: the local cache only')
    p.add_argument('--allow-dirty', action='store_true')
    p.set_defaults(fn=cmd_place)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
