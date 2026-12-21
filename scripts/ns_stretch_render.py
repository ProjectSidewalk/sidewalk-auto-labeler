"""Render the NoSidewalk stretch review sheet's photos and look-around panoramas (#220).

Standalone on purpose: it runs on a shared login host (recycle) that automounts the lab's pano
store and has only numpy and Pillow, so it imports nothing from this repo (the pattern of PR 231's
``nosidewalk_columbus_render.py``). The view geometry is VENDORED from ``scripts/footway_segmentation.py``
(tile_rotation, focal_px, dirs_to_equirect, tile_pixel_dirs, sample_bilinear) and the image prep from
``panorama.normalize_image``. ``python scripts/ns_stretch_review.py selftest`` proves this file
renders the same bytes as those functions; run it before rendering with a changed copy.

What it writes, per ``render_jobs.json`` (made by ``ns_stretch_review.py plan``; it holds pano ids,
so it never leaves the bundle or the host's scratch):

- ``img/<name>.jpg``: one square photo per job crop, ``crop_size`` px, ``fov_deg`` wide, pitched
  ``pitch_deg``, at a heading relative to the pano's centre column (its compass heading), sampled
  from the full-size store panorama after ``normalize_image``'s crop to 2:1 (so 1,536 px across 90
  degrees carries more detail than the look-around's 1,024).
- ``equirect/<name>.jpg``: the panorama as ``normalize_image`` leaves it (4,096 x 2,048), for the
  look-around; ``ns_stretch_review.py render --ingest`` wraps it as ``pano/<name>.js``.
- ``render_log.csv``: one row per pano: source size, outputs written, status (``ok`` or the error).

Usage (on recycle: nice, at most 16 workers, output under /scratch/jonf)::

    nice -n 10 python3 ns_stretch_render.py --jobs render_jobs.json \\
        --store /projects/makeabilitylab/sidewalk_panos/Panoramas/columbus-oh \\
        --out /scratch/jonf/ns_stretch_220/out --workers 8

It is resumable (a pano whose outputs all exist is skipped) and writes each file through a
``.tmp`` rename, so an interrupted run leaves no half-written JPEG. It never writes to the store.
Resuming goes by file name, so ``--out`` is stamped with the sha256 of the jobs file it renders
(``jobs.sha256``): a run with other jobs, or into an unstamped directory that already holds output,
is refused (review 1 S9). Use a fresh ``--out`` for new jobs. ``render --ingest`` checks the stamp.

Census (``--census``): the pixel size of each listed store file, read from its JPEG header, for
``ns_stretch_review.py plan --store-dims``. Some store files are not the pano Project Sidewalk records:
a 13312 x 6656 file of a pano recorded as 16384 x 8192 is the top-left 26 x 13 tiles of its 32 x 16
grid (equator at row 4096, 292.5 degrees wide, the nadir cut off): read as a whole sphere, every
view cut from it is mis-aimed and about 22 degrees low. plan marks such a pano ``source_kind: padded``
in its job, and the worker places the file at (0, 0) of a black frame of the pano's size before cutting
photos or writing the look-around, so the black is missing imagery. Any other size mismatch is refused::

    python3 ns_stretch_render.py --census /scratch/jonf/ns_dims.txt --ids ns_census_ids.txt \\
        --store /projects/makeabilitylab/sidewalk_panos/Panoramas/columbus-oh

writes ``<pano_id> <width> <height>`` (or ``<pano_id> missing``) per listed id, sorted.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

TARGET_SIZE = (4096, 2048)      # panorama.normalize_image (sources.TARGET_IMAGE_SIZE)
MAX_WORKERS = 16                # shared login host
JOBS_VERSION = 2                # 2: each pano carries its recorded size, checked against the store file
JOBS_STAMP = 'jobs.sha256'      # in --out: the sha256 of the jobs file rendered there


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


# --- vendored from panorama.normalize_image (split into its two steps) ----------------------

def crop_2to1(pano):
    """normalize_image's first step: crop extra width from the right to 2:1."""
    width, height = pano.size
    if width > height * 2:
        pano = pano.crop((0, 0, height * 2, height))
    return pano


def normalize_image(pano):
    """panorama.normalize_image: crop to 2:1, then BILINEAR to 4,096 x 2,048."""
    pano = crop_2to1(pano)
    if pano.size != TARGET_SIZE:
        pano = pano.resize(TARGET_SIZE, Image.BILINEAR)
    return pano


def render_crop(img_rgb, heading_rel_deg, pitch_deg, size, fov_deg):
    """One square perspective view, uint8 (size, size, 3), from an equirect array."""
    x, y = dirs_to_equirect(tile_pixel_dirs(heading_rel_deg, pitch_deg, size, fov_deg))
    return np.clip(np.rint(sample_bilinear(img_rgb, x, y)), 0, 255).astype(np.uint8)


# --- job --------------------------------------------------------------------------------------

def _save(arr_or_img, path, quality):
    tmp = path + '.tmp'
    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    im.save(tmp, format='JPEG', quality=quality)
    os.replace(tmp, path)


def padded_frame_size(w, h):
    """The recorded size of a pano whose store file is its top-left 13/16 (a 13312 x 6656 file of a 16384 x
    8192 pano: 26 x 13 of its 32 x 16 tiles), or None if (w, h) is not 13/16 of a whole size."""
    if w % 13 or h % 13:
        return None
    return (w // 13 * 16, h // 13 * 16)


def outputs(job, out):
    """The files one pano's job writes."""
    return ([os.path.join(out, 'img', c['name'] + '.jpg') for c in job['crops']]
            + [os.path.join(out, 'equirect', n + '.jpg') for n in job['equirects']])


def render_pano(args):
    """Every crop and equirect of one pano; never raises (the error is the log row)."""
    job, geom, store, out = args
    pid = job['pano_id']
    try:
        Image.MAX_IMAGE_PIXELS = None
        src = os.path.join(store, pid[:2], f'{pid}.jpg')
        img = Image.open(src)
        src_w, src_h = img.size
        padded = job.get('source_kind') == 'padded'
        want = tuple(job['size'])
        if (src_w, src_h) != want and not (padded and padded_frame_size(src_w, src_h) == want):
            # A file of another size than the pano, unless the plan said it is the top-left 13/16 of it: every
            # view cut from it would be mis-aimed. Never render it.
            return {'pano_id': pid, 'src_w': src_w, 'src_h': src_h, 'n_crops': 0, 'n_equirects': 0,
                    'status': f'size: the store file is {src_w} x {src_h}, the pano {want[0]} x {want[1]}'
                              f'{" (source_kind " + job.get("source_kind", "full") + ")"}; not rendered'}
        img = img.convert('RGB')
        if (src_w, src_h) != want:
            # padded: the file is the top-left of the pano's tile grid; put it at (0, 0) of a black frame of
            # the pano's size, so the sphere is where the projection expects it and the rest shows as black
            frame = Image.new('RGB', want)
            frame.paste(img, (0, 0))
            img = frame
        if job['crops']:
            full = np.asarray(crop_2to1(img))
            for c in job['crops']:
                v = render_crop(full, float(c['heading_rel_deg']), float(geom['pitch_deg']),
                                int(geom['crop_size']), float(geom['fov_deg']))
                _save(v, os.path.join(out, 'img', c['name'] + '.jpg'), int(geom['jpeg_quality']))
            del full
        if job['equirects']:
            eq = normalize_image(img)
            for n in job['equirects']:
                _save(eq, os.path.join(out, 'equirect', n + '.jpg'), int(geom['jpeg_quality']))
        return {'pano_id': pid, 'src_w': src_w, 'src_h': src_h, 'n_crops': len(job['crops']),
                'n_equirects': len(job['equirects']), 'status': 'ok'}
    except Exception as e:  # noqa: BLE001  (recorded per pano, never fatal for the run)
        return {'pano_id': pid, 'src_w': '', 'src_h': '', 'n_crops': len(job['crops']),
                'n_equirects': len(job['equirects']), 'status': f'{type(e).__name__}: {e}'[:300]}


def load_jobs(path):
    jobs = json.loads(open(path, encoding='utf-8').read())
    if jobs.get('version') != JOBS_VERSION:
        sys.exit(f'{path}: jobs version {jobs.get("version")!r}, this worker reads {JOBS_VERSION}')
    return jobs


def inside(path, root):
    """Whether ``path`` is ``root`` or below it, by whole path components (a sibling such as
    ``store-out`` beside ``store`` is not inside it; review 1 N12)."""
    p, r = (os.path.normcase(os.path.realpath(x)) for x in (path, root))
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:              # different drives
        return False


def check_stamp(out, jobs_sha):
    """Refuses an --out rendered for other jobs, or one with output and no stamp; else stamps it."""
    stamp = os.path.join(out, JOBS_STAMP)
    if os.path.exists(stamp):
        got = open(stamp, encoding='utf-8').read().strip()
        if got != jobs_sha:
            sys.exit(f'{out} holds output for other jobs ({got[:12]}...), not these ({jobs_sha[:12]}...): '
                     'use a fresh --out')
        return
    for sub in ('img', 'equirect'):
        d = os.path.join(out, sub)
        if os.path.isdir(d) and any(n.endswith('.jpg') for n in os.listdir(d)):
            sys.exit(f'{out} already holds output with no {JOBS_STAMP} stamp: use a fresh --out')
    os.makedirs(out, exist_ok=True)
    with open(stamp, 'w', encoding='utf-8', newline='\n') as f:
        f.write(jobs_sha + '\n')


def store_size(store, pid):
    """(width, height) of a store file from its JPEG header, or None if it is not there."""
    path = os.path.join(store, pid[:2], f'{pid}.jpg')
    if not os.path.exists(path):
        return None
    with Image.open(path) as im:          # lazy: reads the header, not the pixels
        return im.size


def census(out, ids_path, store):
    """Writes '<pano_id> <width> <height>' (or '<pano_id> missing') for each id listed in ids_path."""
    with open(ids_path, encoding='utf-8') as f:
        ids = sorted({ln.strip() for ln in f if ln.strip()})
    lines = []
    for i, pid in enumerate(ids):
        size = store_size(store, pid)
        lines.append(f'{pid} {size[0]} {size[1]}' if size else f'{pid} missing')
        if (i + 1) % 500 == 0:
            print(f'  {i + 1}/{len(ids)}', flush=True)
    tmp = out + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    os.replace(tmp, out)
    print(f'{len(ids)} panos, {sum(ln.endswith("missing") for ln in lines)} missing: wrote {out}', flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--jobs', help='render_jobs.json from ns_stretch_review.py plan')
    ap.add_argument('--store', required=True, help='pano store root for the city: <id[:2]>/<id>.jpg below it')
    ap.add_argument('--out')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None, help='render only the first N panos (a smoke run)')
    ap.add_argument('--census', metavar='DIMS_TXT', help='write the store sizes of the --ids panos here, and stop')
    ap.add_argument('--ids', help='with --census: a file of pano ids, one per line')
    a = ap.parse_args(argv)
    if a.census:
        if not a.ids:
            sys.exit('--census needs --ids')
        if inside(a.census, a.store):
            sys.exit('--census must not be inside the store: nothing is written there')
        return census(a.census, a.ids, a.store)
    if not a.jobs or not a.out:
        sys.exit('--jobs and --out are required (or --census)')
    if not 1 <= a.workers <= MAX_WORKERS:
        sys.exit(f'--workers must be 1 to {MAX_WORKERS} on a shared login host')
    if inside(a.out, a.store):
        sys.exit('--out must not be inside the store: nothing is written there')
    jobs = load_jobs(a.jobs)
    with open(a.jobs, 'rb') as f:
        check_stamp(a.out, hashlib.sha256(f.read()).hexdigest())
    for sub in ('img', 'equirect'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    todo = [(j, jobs['geometry'], a.store, a.out) for j in jobs['panos']
            if not all(os.path.exists(p) for p in outputs(j, a.out))]
    if a.limit is not None:
        todo = todo[:a.limit]
    print(f"{len(jobs['panos'])} panos, {len(todo)} to render, {a.workers} workers", flush=True)
    log = os.path.join(a.out, 'render_log.csv')
    fields = ['pano_id', 'src_w', 'src_h', 'n_crops', 'n_equirects', 'status']
    new = not os.path.exists(log)
    bad = 0
    with open(log, 'a', newline='', encoding='utf-8') as lf, Pool(a.workers) as pool:
        w = csv.DictWriter(lf, fieldnames=fields)
        if new:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(render_pano, todo, chunksize=1)):
            w.writerow(row)
            lf.flush()
            bad += row['status'] != 'ok'
            if (i + 1) % 25 == 0:
                print(f'  {i + 1}/{len(todo)}', flush=True)
    print(f'done; {bad} failed (see {log})', flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
