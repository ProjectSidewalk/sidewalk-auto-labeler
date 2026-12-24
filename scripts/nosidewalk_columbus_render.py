"""Render the Columbus NoSidewalk views (#220, amendment A2) from a local GSV pano store.

Standalone on purpose: it runs on a shared login host (recycle) that automounts the lab's pano
store and has only numpy and Pillow, so it imports nothing from this repo. The view geometry
is VENDORED from ``scripts/footway_segmentation.py`` (tile_rotation, tile_pixel_dirs,
dirs_to_equirect, sample_bilinear) and ``scripts/nosidewalk_zeroshot.render_views``, and the
image prep from ``panorama.normalize_image`` (crop to 2:1 from the right, BILINEAR to
4096 x 2048). ``nosidewalk_claude_columbus.py selftest`` checks that this file renders the same
bytes as those functions before anything is rendered with it.

Views: 1024 px, 90 deg FOV, pitch -30 deg, heading relative to the pano's centre column (the
GSV compass heading), saved as JPEG quality 95, as #203 / #209 / PR 231 did.

Usage (on recycle, under nice, at most 16 workers)::

    nice python3 nosidewalk_columbus_render.py --jobs render_jobs.csv \\
        --store /projects/makeabilitylab/sidewalk_panos/Panoramas/columbus-oh \\
        --out views --log render_log.csv --workers 16

``render_jobs.csv`` has one row per view: ``pano_id, view_id, view_heading_deg``. The log has
one row per pano: source size, the exact-black share of the bottom and right edge bands, and a
status (``ok`` or the error).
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

VIEW_SIZE = 1024
VIEW_FOV_DEG = 90.0
VIEW_PITCH_DEG = -30.0
TARGET_SIZE = (4096, 2048)
JPEG_QUALITY = 95
EDGE_BAND_ROWS = 0.05          # bottom 5% of rows / right 5% of columns, measured for the log


# --- vendored from scripts/footway_segmentation.py (unchanged) -----------------------------

def tile_rotation(heading_deg, pitch_deg):
    h, p = math.radians(heading_deg), math.radians(pitch_deg)
    r_pitch = np.array([[1, 0, 0],
                        [0, math.cos(p), math.sin(p)],
                        [0, -math.sin(p), math.cos(p)]])
    r_yaw = np.array([[math.cos(h), 0, math.sin(h)],
                      [0, 1, 0],
                      [-math.sin(h), 0, math.cos(h)]])
    return r_yaw @ r_pitch


def focal_px(size, fov_deg):
    return (size / 2) / math.tan(math.radians(fov_deg) / 2)


def dirs_to_equirect(d):
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1.0, 1.0))
    return np.mod(0.5 + lon / (2 * math.pi), 1.0), 0.5 - lat / math.pi


def tile_pixel_dirs(heading_deg, pitch_deg, size, fov_deg):
    f = focal_px(size, fov_deg)
    c = np.arange(size) + 0.5 - size / 2
    xc, yc = np.meshgrid(c / f, -c / f)
    cam = np.stack([xc, yc, np.ones_like(xc)], axis=-1)
    cam /= np.linalg.norm(cam, axis=-1, keepdims=True)
    return cam @ tile_rotation(heading_deg, pitch_deg).T


def sample_bilinear(img, x_norm, y_norm):
    h, w = img.shape[:2]
    px = np.asarray(x_norm) * w - 0.5
    py = np.clip(np.asarray(y_norm) * h - 0.5, 0, h - 1)
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    fx, fy = px - x0, py - y0
    x0w, x1w = np.mod(x0, w), np.mod(x0 + 1, w)
    y1 = np.minimum(y0 + 1, h - 1)
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    a = img[y0, x0w].astype(np.float64)
    b = img[y0, x1w].astype(np.float64)
    c = img[y1, x0w].astype(np.float64)
    d = img[y1, x1w].astype(np.float64)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


# --- vendored from nosidewalk_zeroshot.render_views and panorama.normalize_image ------------

def render_views(img_rgb, specs):
    """{name: uint8 view} for [(name, heading_rel_deg)] from a (H, W, 3) equirect array."""
    out = {}
    for name, heading in specs:
        x, y = dirs_to_equirect(tile_pixel_dirs(heading, VIEW_PITCH_DEG, VIEW_SIZE, VIEW_FOV_DEG))
        out[name] = np.clip(np.rint(sample_bilinear(img_rgb, x, y)), 0, 255).astype(np.uint8)
    return out


def normalize_image(pano):
    width, height = pano.size
    if width > height * 2:
        pano = pano.crop((0, 0, height * 2, height))
    if pano.size != TARGET_SIZE:
        pano = pano.resize(TARGET_SIZE, Image.BILINEAR)
    return pano


def edge_black(arr):
    """Exact-black share of the bottom and right edge bands (all three channels 0)."""
    h, w = arr.shape[:2]
    nb, nr = max(1, int(h * EDGE_BAND_ROWS)), max(1, int(w * EDGE_BAND_ROWS))
    blk = (arr == 0).all(axis=-1)
    return float(blk[-nb:, :].mean()), float(blk[:, -nr:].mean())


# --- job --------------------------------------------------------------------------------------

def render_pano(args):
    pano_id, specs, store, out = args
    try:
        Image.MAX_IMAGE_PIXELS = None
        src = os.path.join(store, pano_id[:2], f'{pano_id}.jpg')
        img = Image.open(src)
        src_w, src_h = img.size
        img = normalize_image(img.convert('RGB'))
        arr = np.asarray(img)
        bb, br = edge_black(arr)
        for name, v in render_views(arr, specs).items():
            tmp = os.path.join(out, f'{name}.jpg.tmp')
            Image.fromarray(v).save(tmp, format='JPEG', quality=JPEG_QUALITY)
            os.replace(tmp, os.path.join(out, f'{name}.jpg'))
        return {'pano_id': pano_id, 'src_w': src_w, 'src_h': src_h, 'black_bottom': round(bb, 5),
                'black_right': round(br, 5), 'n_views': len(specs), 'status': 'ok'}
    except Exception as e:  # noqa: BLE001  (recorded per pano, never fatal for the run)
        return {'pano_id': pano_id, 'src_w': '', 'src_h': '', 'black_bottom': '',
                'black_right': '', 'n_views': len(specs), 'status': f'{type(e).__name__}: {e}'[:300]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args(argv)
    if a.workers > 16:
        sys.exit('at most 16 workers on a shared login host')
    os.makedirs(a.out, exist_ok=True)
    by = defaultdict(list)
    with open(a.jobs, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            by[r['pano_id']].append((r['view_id'], float(r['view_heading_deg'])))
    todo = [(p, s, a.store, a.out) for p, s in sorted(by.items())
            if not all(os.path.exists(os.path.join(a.out, f'{n}.jpg')) for n, _ in s)]
    print(f'{len(by)} panos, {len(todo)} to render', flush=True)
    fields = ['pano_id', 'src_w', 'src_h', 'black_bottom', 'black_right', 'n_views', 'status']
    new = not os.path.exists(a.log)
    with open(a.log, 'a', newline='', encoding='utf-8') as lf, Pool(a.workers) as pool:
        w = csv.DictWriter(lf, fieldnames=fields)
        if new:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(render_pano, todo, chunksize=1)):
            w.writerow(row)
            lf.flush()
            if (i + 1) % 100 == 0:
                print(f'  {i + 1}/{len(todo)}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
