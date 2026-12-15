"""Render NoSidewalk teacher views (#220 option B) from the lab pano store, padding truncated files.

Standalone worker for a shared login host (recycle) that automounts the lab's pano store and has
only numpy and Pillow. It imports the view geometry and image prep from
``nosidewalk_columbus_render.py`` (copy both files to the same directory), whose ``selftest`` in
``nosidewalk_claude_columbus.py`` proves it renders the same bytes as the repo's own functions. So
every view here is PR 231's view: 1024 px, 90 deg FOV, pitch -30 deg, heading relative to the
pano's centre column, after ``normalize_image`` (crop to 2:1, BILINEAR to 4096 x 2048), JPEG q95.

What is new is the store-file check (from PR 236's ``ns_stretch_render.py``). The JPEG header size
of each store file is compared with the size Project Sidewalk records for the pano:

- equal: rendered as PR 231 did (``kind`` full). A pano whose normalized image has more than 5%
  exact black in its bottom or right 5% band loses its views (PR 231's pre-registered rule).
- the file is the top-left 13/16 of the recorded size, exactly 13312 x 6656 of 16384 x 8192
  (``PADDED_SIZES``; 26 x 13 of 32 x 16 tiles, equator at row 4096, 292.5 deg wide, the nadir
  cut off): the file is placed at (0, 0) of a black frame of the recorded size (``kind``
  padded), so the sphere is where the projection expects it. A view whose share of missing (black) imagery is over ``--max-black``
  (default 0.25) is not written.
- any other size: no view (``status`` other_size).

A job row may name ``full_path``: a full-size copy of the pano found elsewhere (e.g. fetched
earlier for PR 236). It is used instead of the store file when its size is the recorded size.

Jobs CSV columns: ``city, pano_id, rec_w, rec_h, view_id, view_heading_deg`` and optionally
``full_path``. The store file is ``<store-root>/<city>/<pano_id[:2]>/<pano_id>.jpg``. Views go to
``<out>/views/<view_id>.jpg`` through a ``.tmp`` rename; the log has one row per view.

Usage (recycle: nice, at most 16 workers, output under /scratch/jonf)::

    nice -n 10 python3 ns_teacher_render.py --jobs jobs.csv --out /scratch/jonf/ns_teacher/x \\
        --store-root /projects/makeabilitylab/sidewalk_panos/Panoramas --workers 16

Resumable: a pano whose views all have a log row is skipped.
"""
import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image

import nosidewalk_columbus_render as rr

MAX_WORKERS = 16
EDGE_BAND_MAX = 0.05            # PR 231: a full pano with more black in an edge band is dropped
LOG_FIELDS = ['view_id', 'city', 'pano_id', 'src_w', 'src_h', 'kind', 'black_frac', 'black_bottom',
              'black_right', 'status']


# The one truncated store-file size known (PR 236): the top-left 13/16 of a 16384 x 8192 pano.
# Only this exact pair is padded. Another 13:16 pair is ambiguous (6656 x 3328 is also the full size
# of an older pano one zoom level down), so it is left to ``other_size`` (review 1 of PR 240, S3).
PADDED_SIZES = {(13312, 6656): (16384, 8192)}


def padded_frame_size(w, h):
    """The recorded size of a pano whose store file is its top-left 13/16, or None.

    >>> padded_frame_size(13312, 6656)
    (16384, 8192)
    >>> padded_frame_size(16384, 8192) is None, padded_frame_size(6656, 3328) is None
    (True, True)
    """
    return PADDED_SIZES.get((int(w), int(h)))


def source_kind(file_size, recorded_size):
    """'full' when the file is the recorded size, 'padded' when it is the recorded size's top-left
    13/16, else 'other_size'.

    >>> source_kind((13312, 6656), (16384, 8192)), source_kind((13312, 6656), (13312, 6656))
    ('padded', 'full')
    >>> source_kind((8192, 4096), (16384, 8192))
    'other_size'
    """
    if tuple(file_size) == tuple(recorded_size):
        return 'full'
    if padded_frame_size(*file_size) == tuple(recorded_size):
        return 'padded'
    return 'other_size'


def view_black_fraction(heading_rel_deg, n=128):
    """Share of a view (PR 231 geometry) that falls in a padded pano's missing region: equirect
    columns from 13/16 of the width (112.5 to 180 deg right of the centre) and rows below 13/16
    of the height (more than 56.25 deg down). Sampled on an n x n grid of the view.

    >>> round(view_black_fraction(0.0), 3)
    0.14
    >>> view_black_fraction(146.25) > 0.6
    True
    """
    x, y = rr.dirs_to_equirect(rr.tile_pixel_dirs(heading_rel_deg, rr.VIEW_PITCH_DEG, n,
                                                  rr.VIEW_FOV_DEG))
    return float(np.mean((x >= 13 / 16) | (y >= 13 / 16)))


def render_pano(args):
    """Every view of one pano; never raises (errors become log rows)."""
    city, pid, rec, views, full_path, store_root, out, max_black = args
    base = {'city': city, 'pano_id': pid}
    rows = []
    try:
        Image.MAX_IMAGE_PIXELS = None
        src, kind = os.path.join(store_root, city, pid[:2], f'{pid}.jpg'), None
        if full_path and os.path.exists(full_path):
            with Image.open(full_path) as im:
                if im.size == tuple(rec):
                    src, kind = full_path, 'fetched_full'
        img = Image.open(src)
        sw, sh = img.size
        k = source_kind((sw, sh), rec)
        kind = kind or k
        base.update(src_w=sw, src_h=sh, kind=kind)
        if k == 'other_size':
            return [dict(base, view_id=v, status='other_size') for v, _ in views]
        img = img.convert('RGB')
        if k == 'padded':
            frame = Image.new('RGB', tuple(rec))
            frame.paste(img, (0, 0))
            img = frame
        arr = np.asarray(rr.normalize_image(img))
        del img
        bb, br = rr.edge_black(arr)
        base.update(black_bottom=round(bb, 5), black_right=round(br, 5))
        if k == 'full' and max(bb, br) > EDGE_BAND_MAX:
            return [dict(base, view_id=v, status='edge_black_band') for v, _ in views]
        todo = []
        for v, h in views:
            bf = view_black_fraction(h) if k == 'padded' else 0.0
            if bf > max_black:
                rows.append(dict(base, view_id=v, black_frac=round(bf, 4), status='too_black'))
            else:
                todo.append((v, h, bf))
        rendered = rr.render_views(arr, [(v, h) for v, h, _ in todo])
        for v, h, bf in todo:
            dst = os.path.join(out, 'views', f'{v}.jpg')
            Image.fromarray(rendered[v]).save(dst + '.tmp', format='JPEG', quality=rr.JPEG_QUALITY)
            os.replace(dst + '.tmp', dst)
            rows.append(dict(base, view_id=v, black_frac=round(bf, 4), status='ok'))
        return rows
    except Exception as e:  # noqa: BLE001  (recorded per view, never fatal for the run)
        msg = f'{type(e).__name__}: {e}'[:300]
        return [dict(base, view_id=v, status=msg) for v, _ in views]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--store-root', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-black', type=float, default=0.25)
    a = ap.parse_args(argv)
    if not 1 <= a.workers <= MAX_WORKERS:
        sys.exit(f'--workers must be 1 to {MAX_WORKERS} on a shared login host')
    root = os.path.realpath(a.store_root)
    if os.path.realpath(a.out).startswith(root + os.sep):
        sys.exit('--out must not be inside the store')
    os.makedirs(os.path.join(a.out, 'views'), exist_ok=True)
    log = os.path.join(a.out, 'render_log.csv')
    done = set()
    if os.path.exists(log):
        with open(log, newline='', encoding='utf-8') as f:
            done = {r['view_id'] for r in csv.DictReader(f)}
    by = defaultdict(list)
    meta = {}
    with open(a.jobs, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            key = (r['city'], r['pano_id'])
            by[key].append((r['view_id'], float(r['view_heading_deg'])))
            meta[key] = ((int(r['rec_w']), int(r['rec_h'])), r.get('full_path') or '')
    todo = [(c, p, meta[(c, p)][0], vs, meta[(c, p)][1], a.store_root, a.out, a.max_black)
            for (c, p), vs in sorted(by.items()) if not all(v in done for v, _ in vs)]
    print(f'{len(by)} panos, {len(todo)} to render, {a.workers} workers', flush=True)
    new = not os.path.exists(log)
    n_ok = 0
    with open(log, 'a', newline='', encoding='utf-8') as lf, Pool(a.workers) as pool:
        w = csv.DictWriter(lf, fieldnames=LOG_FIELDS, restval='')
        if new:
            w.writeheader()
        for i, rows in enumerate(pool.imap_unordered(render_pano, todo, chunksize=2)):
            for r in rows:
                w.writerow(r)
                n_ok += r['status'] == 'ok'
            lf.flush()
            if (i + 1) % 500 == 0:
                print(f'  {i + 1}/{len(todo)} panos, {n_ok} views ok', flush=True)
    print(f'done: {n_ok} views ok this run', flush=True)


if __name__ == '__main__':
    main()
