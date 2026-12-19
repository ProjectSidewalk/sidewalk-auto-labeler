#!/usr/bin/env python3
"""Whole-face NoSidewalk: band-geometry, view-feature and pooling ablations (issue 246).

Jon picked target (a) on 2026-12-17: flag a face only when it lacks sidewalk along its whole
length. #201's zero-shot arm still misses about 37% of Laurens' full-absent faces at Seattle's
threshold. This script re-derives every per-view score from the archived Mask2Former-Vistas label
maps, so band geometry, the view feature and pooling can change without a new segmentation.
Design and results: docs/whole-face.md.

Step 1, `grid` (klone, CPU): for each label map, read the class id at every ground sample of a
wide grid around the view (lateral d 1-20 m, along-street a +-20 m, step 0.25 m, the same flat-
ground projection and constants as #201). Samples outside the frame hold 255. One compressed npz
per city: `grid_<city>.npz` with `view_id`, `source`, `labels` (uint8 [n, n_d, n_a]), `d`, `a`.

Step 2, `check` (Mac): the baseline band (d 3-15, |a| <= 15) rebuilt from the grid must match the
committed view_bands.jsonl.gz histograms ('all', 'near', 'far') exactly, for every view.

    python scripts/whole_face.py grid --labels <work>/labels --out grid_laurens.npz
    python scripts/whole_face.py check --grid grid_laurens.npz \
        --bands docs/data/nosidewalk_laurens/view_bands.jsonl.gz
"""
import argparse
import gzip
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nosidewalk_zeroshot as nz  # noqa: E402

GRID_LATERAL_M = (1.0, 20.0)
GRID_ALONG_M = 20.0
OUTSIDE = 255


def grid_axes(lateral=GRID_LATERAL_M, along=GRID_ALONG_M, step=nz.BAND_STEP_M):
    """The 1-D d and a axes of the grid; nz.band_ground_points builds the same meshgrid.

    >>> d, a = grid_axes()
    >>> len(d), len(a), float(d[0]), float(d[-1]), float(a[0]), float(a[-1])
    (77, 161, 1.0, 20.0, -20.0, 20.0)
    """
    d = np.arange(lateral[0], lateral[1] + 1e-9, step)
    a = np.arange(-along, along + 1e-9, step)
    return d, a


def grid_pixels(lateral=GRID_LATERAL_M, along=GRID_ALONG_M):
    """(row, col) per grid sample, shaped [n_d, n_a]; -1 where the sample is outside the view.

    Uses nz.band_pixels with the grid's extent, so the projection is #201's own code."""
    d, a = grid_axes(lateral, along)
    bp = nz.band_pixels(lateral=lateral, along=along)
    di = np.rint((bp['d'] - d[0]) / nz.BAND_STEP_M).astype(int)
    ai = np.rint((bp['a'] - a[0]) / nz.BAND_STEP_M).astype(int)
    assert np.allclose(d[di], bp['d']) and np.allclose(a[ai], bp['a'])
    row = np.full((len(d), len(a)), -1, dtype=np.int64)
    col = np.full((len(d), len(a)), -1, dtype=np.int64)
    row[di, ai] = bp['row']
    col[di, ai] = bp['col']
    return row, col


def band_mask(d, a, lateral=nz.BAND_LATERAL_M, along=nz.BAND_ALONG_M):
    """Boolean [n_d, n_a] of grid samples inside a band (inclusive edges, as band_ground_points)."""
    eps = 1e-9
    D, A = np.meshgrid(d, a, indexing='ij')
    return (D >= lateral[0] - eps) & (D <= lateral[1] + eps) & (np.abs(A) <= along + eps)


def cmd_grid(args):
    from PIL import Image
    labels = Path(args.labels)
    pngs = sorted(labels.rglob('*.png'))
    if args.limit:
        pngs = pngs[:args.limit]
    d, a = grid_axes()
    row, col = grid_pixels()
    inside = row >= 0
    out = np.full((len(pngs), len(d), len(a)), OUTSIDE, dtype=np.uint8)
    for i, png in enumerate(pngs):
        lab = np.asarray(Image.open(png))
        if lab.shape != (nz.VIEW_SIZE, nz.VIEW_SIZE):
            raise ValueError(f'{png}: shape {lab.shape}')
        if lab.max() >= OUTSIDE:
            raise ValueError(f'{png}: class id {lab.max()} collides with OUTSIDE')
        out[i][inside] = lab[row[inside], col[inside]]
        if (i + 1) % 1000 == 0:
            print(f'grid: {i + 1}/{len(pngs)}', flush=True)
    manifest = json.loads((labels / 'segment_manifest.json').read_text())
    np.savez_compressed(
        args.out, labels=out, d=d, a=a,
        view_id=np.array([p.stem for p in pngs]), source=np.array([p.parent.name for p in pngs]),
        id2label=json.dumps(manifest['id2label']), model_revision=str(manifest.get('model_revision')))
    print(f'grid: {len(pngs)} views, grid {len(d)}x{len(a)} -> {args.out}')


def load_grid(path):
    z = np.load(path, allow_pickle=False)
    g = {k: z[k] for k in z.files}
    if len(set(g['view_id'].tolist())) != len(g['view_id']):
        raise SystemExit(f'{path}: duplicate view_id')
    return g


def histograms(labels, mask, n_cls):
    """Per-view class histogram over a band mask; labels [n, n_d, n_a] -> [n, n_cls].

    The 90-degree view clips the nominal band (the baseline's d 3-15, |a| <= 15 holds 5,929
    ground samples, 3,545 in frame), so out-of-frame samples are skipped, as #201's
    band_pixels does.

    >>> lab = np.zeros((1, 2, 2), dtype=np.uint8); lab[0, 0, 0] = 3
    >>> histograms(lab, np.ones((2, 2), bool), 4).tolist()
    [[3, 0, 0, 1]]
    """
    v = labels[:, mask].astype(np.int64)            # [n, k]
    v = np.where(v == OUTSIDE, n_cls, v)             # out-of-frame samples: an extra, dropped bin
    n, w = v.shape[0], n_cls + 1
    off = (np.arange(n)[:, None] * w + v).ravel()
    return np.bincount(off, minlength=n * w).reshape(n, w)[:, :n_cls]


def cmd_check(args):
    g = load_grid(args.grid)
    n_cls = max(int(k) for k in json.loads(str(g['id2label']))) + 1
    base = band_mask(g['d'], g['a'])
    D = np.meshgrid(g['d'], g['a'], indexing='ij')[0]
    near = base & (D < nz.BAND_NEAR_FAR_SPLIT_M)
    far = base & ~(D < nz.BAND_NEAR_FAR_SPLIT_M)
    got = {k: histograms(g['labels'], m, n_cls) for k, m in
           (('all', base), ('near', near), ('far', far))}
    idx = {v: i for i, v in enumerate(g['view_id'].tolist())}
    n_ok = n_bad = 0
    seen = set()
    with gzip.open(args.bands, 'rt') as f:
        for line in f:
            r = json.loads(line)
            i = idx.get(r['view_id'])
            if i is None:
                raise SystemExit(f'check: {r["view_id"]} has a bands row but no grid row')
            seen.add(r['view_id'])
            ok = all(got[k][i].tolist() == r[k] for k in ('all', 'near', 'far'))
            n_ok += ok
            n_bad += not ok
            if not ok and n_bad <= 3:
                print('MISMATCH', r['view_id'])
    missing = set(idx) - seen
    print(f'check: {n_ok} views match, {n_bad} differ, {len(missing)} grid views without a bands row')
    if n_bad or missing:
        raise SystemExit(1)


# --- per-view features --------------------------------------------------------------------------

STRIP_WIDTH_M = (0.75, 3.0)    # a closed walkway run across d this wide is sidewalk-like
STRIP_WINDOW_M = 1.5           # lateral window the strip must stay inside
STRIP_MIN_ALONG_M = 4.0        # observed along-street extent a window needs to count...
STRIP_MIN_OBS_FRAC = 0.5       # ...and at least this share of its in-frame columns


def runs(x):
    """Per True element of x (axis 1): its run's length, first index and last index.

    >>> L, s, e = runs(np.array([[[1], [1], [0], [1]]], bool))
    >>> L[0, :, 0].tolist(), s[0, :, 0].tolist()[:2], e[0, :, 0].tolist()[:2]
    ([2, 2, 0, 1], [0, 0], [1, 1])
    """
    n = x.shape[1]
    fwd = np.zeros(x.shape, np.int32)
    bwd = np.zeros(x.shape, np.int32)
    for i in range(n):
        fwd[:, i] = np.where(x[:, i], (fwd[:, i - 1] if i else 0) + 1, 0)
    for i in range(n - 1, -1, -1):
        bwd[:, i] = np.where(x[:, i], (bwd[:, i + 1] if i < n - 1 else 0) + 1, 0)
    idx = np.arange(n).reshape(1, n, *([1] * (x.ndim - 2)))
    return np.where(x, fwd + bwd - 1, 0), idx - fwd + 1, idx + bwd - 1


def closed_runs(walk, clean):
    """(run length, closed) per sample: closed where the walkway run is bounded at both ends,
    along d, by a clean sample (in frame, unoccluded, not walkway). A run cut by the frame, an
    occluder or the grid edge has an unknown width, so it is not closed."""
    length, start, end = runs(walk)
    n = walk.shape[1]
    lo = np.broadcast_to(np.clip(start - 1, 0, n - 1), walk.shape)
    hi = np.broadcast_to(np.clip(end + 1, 0, n - 1), walk.shape)
    ok = (start > 0) & np.take_along_axis(clean, lo, 1) & (end < n - 1) & np.take_along_axis(clean, hi, 1)
    return length, walk & ok


def band_observed(labels, d, a, occ_ids, lateral, along):
    """#201's view gate on any band: in-frame samples exist and >= OBSERVED_MIN_FRAC unoccluded."""
    m = band_mask(d, a, lateral, along)
    v = labels[:, m]
    n_in = (v != OUTSIDE).sum(1)
    n_occ = np.isin(v, occ_ids).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return (n_in > 0) & ((n_in - n_occ) / np.maximum(n_in, 1) >= nz.OBSERVED_MIN_FRAC)


def strip_scores(labels, d, a, walk_ids, occ_ids, lateral, along, step=nz.BAND_STEP_M,
                 min_along=STRIP_MIN_ALONG_M):
    """Parallel-strip score per view: the largest fraction of observed along-street columns
    whose walkway, inside one STRIP_WINDOW_M lateral window of the band, belongs to a closed
    run across d of sidewalk width (STRIP_WIDTH_M). Sidewalks run along the street in a narrow
    band; driveway aprons, door walks, cross-street sidewalks, roads, lots and pads do not.
    A window counts when its observed columns span >= min_along and >= STRIP_MIN_OBS_FRAC of
    its in-frame columns (near windows are narrow in the frustum). A view is observed only if
    #201's band gate passes and some window counts. Known limit: a car parked right beside a
    sidewalk leaves its run unclosed in those columns, so cars lower the score where they sit.
    Returns (score [n], nan = unobserved; observed [n] bool).

    >>> d, a = np.arange(1, 5.01, .25), np.arange(-2, 2.01, .25)
    >>> lab = np.zeros((4, len(d), len(a)), np.uint8)
    >>> lab[0, 8:13, :] = 1          # a 1.25 m strip along the whole street, grass both sides
    >>> lab[1, :, 6:10] = 1          # an apron across all of d: runs reach the grid edge
    >>> lab[2, 4:16, :] = 1          # a 3 m-deep pad cut by the frame on its far side
    >>> lab[2, 16:, :] = OUTSIDE
    >>> lab[3, 8:13, :] = 1; lab[3, 2:15, :12] = 9      # strip mostly hidden by a car (class 9)
    >>> s, ok = strip_scores(lab, d, a, [1], [9], (1, 5), 2, .25, min_along=2)
    >>> [None if not o else round(float(v), 2) for v, o in zip(s, ok)]
    [1.0, 0.0, 0.0, None]
    """
    walk = np.isin(labels, walk_ids)
    occ = np.isin(labels, occ_ids)
    inframe = labels != OUTSIDE
    obs = inframe & ~occ
    w, closed = closed_runs(walk, obs & ~walk)
    w = w * step
    narrow = closed & (w >= STRIP_WIDTH_M[0] - 1e-9) & (w <= STRIP_WIDTH_M[1] + 1e-9)
    cols = np.abs(a) <= along + 1e-9
    k = int(round(STRIP_WINDOW_M / step))
    rows = np.where((d >= lateral[0] - 1e-9) & (d <= lateral[1] + 1e-9))[0]
    best = np.full(labels.shape[0], np.nan)
    min_cols = min_along / step
    for r0 in range(rows[0], rows[-1] - k + 2):
        sl = slice(r0, r0 + k)
        col_obs = obs[:, sl][:, :, cols].sum(1) * 2 >= k        # [n, n_cols]
        hit = narrow[:, sl][:, :, cols].any(1) & col_obs
        n_obs = col_obs.sum(1)
        n_in = (inframe[:, sl][:, :, cols].sum(1) * 2 >= k).sum(1)
        enough = (n_obs >= min_cols) & (n_obs >= STRIP_MIN_OBS_FRAC * n_in)
        frac = np.where(enough, hit.sum(1) / np.maximum(n_obs, 1), np.nan)
        best = np.fmax(best, frac)
    best[~band_observed(labels, d, a, occ_ids, lateral, along)] = np.nan
    return best, ~np.isnan(best)


def view_values(g, cfg):
    """{view_id: value or None (unobserved)} for one config over one city's grid."""
    id2label = {int(k): v for k, v in json.loads(str(g['id2label'])).items()}
    n_cls = max(id2label) + 1
    ids = g['view_id'].tolist()
    if cfg['feature'] == 'share':
        h = histograms(g['labels'], band_mask(g['d'], g['a'], cfg['lateral'], cfg['along']), n_cls)
        out = {}
        for vid, row in zip(ids, h):
            s = nz.view_score(row, id2label)
            out[vid] = s['walk_share'] if s['observed'] else None
        return out
    if cfg['feature'] == 'strip':
        s, ok = strip_scores(g['labels'], g['d'], g['a'],
                             nz.class_ids(id2label, nz.WALKWAY_CLASSES),
                             nz.class_ids(id2label, nz.OCCLUDER_CLASSES),
                             cfg['lateral'], cfg['along'])
        return {vid: (float(v) if o else None) for vid, v, o in zip(ids, s, ok)}
    raise ValueError(cfg['feature'])


def face_scores(views, vals, how):
    """{face_uid: pooled score (nz.pool, >= 2 observed views)} from view rows and values."""
    per = {}
    for v in views:
        if v['view_id'] not in vals:
            raise ValueError(f"{v['view_id']} has no grid row")
        per.setdefault(v['face_uid'], []).append(vals[v['view_id']])
    return {fu: nz.pool(x, how) for fu, x in per.items()}


# --- cities, configs, metrics -------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
LAU_DATA = REPO / 'docs' / 'data' / 'nosidewalk_laurens'
OUT_DIR = REPO / 'docs' / 'data' / 'whole_face'
PREREG = REPO / 'docs' / 'whole-face.md'
SEATTLE_FULL_PRESENT_BUILT = 0.9   # SDOT built_frac at or above this = full present
SEATTLE_FULL_ABSENT_BUILT = 0.1    # truth2 'none' and built_frac below this = full absent
TAU_201 = 0.030465444287729196     # #201's Seattle-dev GSV tau; fixes the specificity target
SEED = 20261217
N_BOOT = nz.N_BOOT
# selection (section 3) and held-out bars (section 4)
SELECT_TIE = 0.02
GUARD_AUC = 0.02
GUARD_DISC_AUC = 0.05
GUARD_RECALL = 0.05
GUARD_COVERAGE = 0.02
GUARD_SPEC = 0.05
BAR_RECALL_GAIN = 0.10
BAR_SPEC_LOSS = 0.05
BAR_HOLD_AUC = 0.02
BAR_HOLD_PRECISION = 0.05
BAR_HOLD_RECALL = 0.05
BAR_HOLD_DISC_AUC = 0.03
BAR_HOLD_COVERAGE = 0.02

BASELINE = {'lateral': (3.0, 15.0), 'along': 15.0, 'feature': 'share', 'pool': 'q75'}
CONFIGS = [{'lateral': (3.0, 15.0), 'along': al, 'feature': f, 'pool': p}
           for f in ('share', 'strip') for al in (15.0, 8.0) for p in ('q75', 'median')]


def norm(cfg):
    """A config with lateral as a tuple (JSON gives lists).

    >>> n_changes(norm({**BASELINE, 'lateral': [3.0, 15.0]})), n_changes({**BASELINE, 'pool': 'median'})
    (0, 1)
    """
    return {**cfg, 'lateral': tuple(cfg['lateral'])}


def cfg_name(c):
    return f"lat{c['lateral'][0]:g}-{c['lateral'][1]:g}_al{c['along']:g}_{c['feature']}_{c['pool']}"


def n_changes(cfg):
    cfg = norm(cfg)
    return sum(cfg[k] != BASELINE[k] for k in BASELINE)


def _f(v):
    return None if v in (None, '') else float(v)


def load_laurens():
    import nosidewalk_laurens as nl
    faces = []
    for r in nz.read_csv(LAU_DATA / 'face_scores.csv'):
        faces.append({'face_uid': r['face_uid'], 'street_edge_id': int(r['street_edge_id']),
                      'split': r['split'], 'stratum': r['pattern'], 'disc': r['pattern'] == 'AP',
                      'weight': 1.0, 'pattern': r['pattern'],
                      'tfull': r['truth_full'] if r['truth_full'] in ('absent', 'present') else None,
                      'truth': r['truth'],
                      'ref': {'gsv': _f(r['score_gsv']), 'mly': _f(r['score_mly'])}})
    views = {src: nl.rendered_views(LAU_DATA, src) for src in ('gsv', 'mly')}
    return faces, views


def seattle_tfull(truth2, built):
    """Seattle's full-face truth from SDOT: absent, present, or None (partial: left out).

    >>> [seattle_tfull(t, b) for t, b in (('none', 0.0), ('none', 0.15), ('present', 0.5), ('present', 0.95))]
    ['absent', None, None, 'present']
    """
    if truth2 == 'none':
        return 'absent' if built < SEATTLE_FULL_ABSENT_BUILT else None
    return 'present' if built >= SEATTLE_FULL_PRESENT_BUILT else None


def load_seattle(sp_face, data=nz.DATA_DIR, work=None, sources=('gsv', 'mly')):
    work = Path(work or data)
    sp = {nz.face_uid(r['street_edge_id'], r['ps_side']): r for r in nz.read_csv(sp_face)}
    ref = {r['face_uid']: r for r in nz.read_csv(Path(data) / 'face_scores.csv')} \
        if (Path(data) / 'face_scores.csv').exists() else {}
    faces = []
    for r in nz.read_csv(Path(data) / 'face_sample.csv'):
        built = float(sp[r['face_uid']]['built_frac'])
        rr = ref.get(r['face_uid'], {})
        faces.append({'face_uid': r['face_uid'], 'street_edge_id': int(r['street_edge_id']),
                      'split': r['split'], 'stratum': r['stratum'], 'disc': r['stratum'] == 'D',
                      'weight': float(r['weight']),
                      'tfull': seattle_tfull(r['truth2'], built),
                      'truth': 'absent' if r['truth2'] == 'none' else 'present',
                      'built_frac': built,
                      'ref': {'gsv': _f(rr.get('score')), 'mly': _f(rr.get('mly_score'))}})
    views = {src: nz.read_csv(work / f'views_{src}.csv') for src in sources
             if (work / f'views_{src}.csv').exists()}
    return faces, views


def scores_for(cfg, grid, views):
    vals = view_values(grid, cfg)
    return {src: face_scores(vv, vals, cfg['pool']) for src, vv in views.items()}


def _full(faces, sc):
    return [f for f in faces if f['tfull'] and sc.get(f['face_uid']) is not None]


def specificity(faces, sc, tau, weighted=True):
    rr = [f for f in _full(faces, sc) if f['tfull'] == 'present']
    w = [f['weight'] if weighted else 1.0 for f in rr]
    if not rr:
        return None
    return sum(wi for wi, f in zip(w, rr) if sc[f['face_uid']] > tau) / sum(w)


def tau_at_spec(faces, sc, target, weighted=True):
    """tau from present faces only: let the fewest low-scoring present faces fall at or below
    tau that keep (weighted) full-face specificity >= target, and put tau midway between the
    last of them and the next present score (just below the lowest present score if none may
    fall). Absent faces never move it, so a feature that lowers their scores gains recall.

    >>> T = {'a': 'absent', 'p': 'present'}
    >>> fs = [{'face_uid': str(i), 'tfull': T[t], 'weight': 1.0} for i, t in enumerate('aapppp')]
    >>> sc = {'0': .0, '1': .3, '2': .1, '3': .5, '4': .6, '5': .7}
    >>> round(tau_at_spec(fs, sc, 0.75), 6)            # 0.1 may fall: midway to 0.5
    0.3
    >>> sc.update({'0': .0, '1': .0})                  # cleaner absent faces: tau unchanged
    >>> round(tau_at_spec(fs, sc, 0.75), 6), round(tau_at_spec(fs, sc, 1.0), 6)
    (0.3, 0.1)
    """
    pres = sorted((sc[f['face_uid']], f['weight'] if weighted else 1.0)
                  for f in _full(faces, sc) if f['tfull'] == 'present')
    if not pres:
        return None
    total = sum(w for _, w in pres)
    vals = sorted({v for v, _ in pres})
    below = 0.0
    tau = vals[0] - 1e-9
    for i, v in enumerate(vals):
        below += sum(w for x, w in pres if x == v)
        if (total - below) / total < target - 1e-12:
            break
        tau = (v + vals[i + 1]) / 2 if i + 1 < len(vals) else v
    return tau


def spec_target(sea, grids):
    """Seattle-dev GSV full-face specificity of the baseline at #201's frozen tau: every
    config's tau is set to hold this operating point on Seattle dev."""
    faces, views = sea
    dev = [f for f in faces if f['split'] == 'dev']
    return specificity(dev, scores_for(BASELINE, grids['seattle'], {'gsv': views['gsv']})['gsv'], TAU_201)


def block(faces, sc, tau=None, truth='tfull', weighted=False):
    """AUC (lower score = absent), coverage and, at tau, recall, specificity, precision."""
    known = [f for f in faces if f[truth] in ('absent', 'present')]
    rr = [f for f in known if sc.get(f['face_uid']) is not None]
    out = {'n': len(rr), 'coverage': (len(rr) / len(known)) if known else None}
    if not rr:
        return out
    s = [sc[f['face_uid']] for f in rr]
    y = [f[truth] == 'absent' for f in rr]
    w = [f['weight'] for f in rr] if weighted else None
    out['n_absent'] = sum(y)
    out['auc'] = nz.weighted_auc(s, y, w)
    if tau is not None:
        pred = [x <= tau for x in s]
        prec, rec = nz.precision_recall(pred, y, w)
        ww = w or [1.0] * len(y)
        neg = sum(wi for wi, yy in zip(ww, y) if not yy)
        spec = sum(wi for wi, p, yy in zip(ww, pred, y) if not yy and not p) / neg if neg else None
        out.update(recall=rec, specificity=spec, precision=prec)
    return out


def disc_auc(faces, sc, weighted, swap=False):
    """Full-face AUC on discordant streets only (side resolution); swap=True scores each face
    with its other face's score (the side-swap null)."""
    d = [f for f in faces if f['disc']]
    s = {f['face_uid']: sc.get(nz.other_face(f['face_uid']) if swap else f['face_uid']) for f in d}
    return block(d, s, weighted=weighted).get('auc')


def evaluate(cfg, sea, lau, grids, target, split='dev'):
    """One config on one split: tau from Seattle dev at the specificity target (GSV), applied
    to Seattle GSV and to both Laurens sources (as #208 applied Seattle's GSV tau to both)."""
    cfg = norm(cfg)
    s_sc = scores_for(cfg, grids['seattle'], sea[1])
    l_sc = scores_for(cfg, grids['laurens'], lau[1])
    tau = tau_at_spec([f for f in sea[0] if f['split'] == 'dev'], s_sc['gsv'], target)
    sf = [f for f in sea[0] if f['split'] == split]
    lf = [f for f in lau[0] if f['split'] == split]
    out = {'config': cfg_name(cfg), 'cfg': {**cfg, 'lateral': list(cfg['lateral'])}, 'tau': tau,
           'seattle|gsv': block(sf, s_sc['gsv'], tau, weighted=True),
           'seattle|gsv|disc_auc': disc_auc(sf, s_sc['gsv'], True),
           'seattle|gsv|swap_auc': disc_auc(sf, s_sc['gsv'], True, swap=True),
           'seattle|mly': block(sf, s_sc['mly'], weighted=True)}
    for src in ('gsv', 'mly'):
        out[f'laurens|{src}'] = block(lf, l_sc[src], tau)
        out[f'laurens|{src}|disc_auc'] = disc_auc(lf, l_sc[src], False)
    return out, s_sc, l_sc


def apply_overrides(faces, path):
    """Jon's truth check (section 6): 'present' flips a face to full present, 'partial' drops it
    from full-face metrics, 'undetermined' leaves it. Only dev faces may be overridden."""
    o = json.loads(Path(path).read_text())['faces']
    bad = [k for k, v in o.items() if v not in ('present', 'absent', 'partial', 'undetermined')]
    if bad:
        raise SystemExit(f'truth override with an unknown verdict: {bad}')
    for f in faces:
        v = o.get(f['face_uid'])
        if v is None or v == 'undetermined':
            continue
        if f['split'] != 'dev':
            raise SystemExit(f"truth override on a non-dev face {f['face_uid']}")
        f['tfull'] = {'present': 'present', 'absent': 'absent', 'partial': None}[v]
        f['truth'] = 'present' if v in ('present', 'partial') else 'absent'
    return faces


def load_all(args, overrides=None):
    """Seattle and Laurens faces and views plus both grids; `overrides` (a truth_overrides.json
    path) is applied to dev faces, and every face it names must exist in one of the two cities."""
    grids = {'seattle': load_grid(args.grid_seattle), 'laurens': load_grid(args.grid_laurens)}
    sea, lau = load_seattle(args.sp_face), load_laurens()
    if overrides:
        apply_overrides(sea[0], overrides)
        apply_overrides(lau[0], overrides)
        known = {f['face_uid'] for f in sea[0] + lau[0]}
        missing = set(json.loads(Path(overrides).read_text())['faces']) - known
        if missing:
            raise SystemExit(f'truth overrides name unknown faces: {sorted(missing)}')
    return sea, lau, grids


def rel(p):
    return str(Path(p).resolve().relative_to(REPO))


def cmd_reproduce(args):
    """Gate: the baseline config through this code reproduces #201's and #208's committed
    face scores (q75 walk_share, GSV and Mapillary) on every face."""
    sea, lau, grids = load_all(args)
    bad = 0
    for city, (faces, views) in (('seattle', sea), ('laurens', lau)):
        sc = scores_for(BASELINE, grids[city], views)
        for src in sc:
            n = 0
            for f in faces:
                a, b = sc[src].get(f['face_uid']), f['ref'][src]
                if (a is None) != (b is None) or (a is not None and abs(a - b) > 1.0001e-5):
                    bad += 1
                    if bad <= 5:
                        print('MISMATCH', city, src, f['face_uid'], a, b)
                n += a is not None
            print(f'reproduce: {city} {src}: {n} scored faces checked')
    if bad:
        raise SystemExit(f'reproduce: {bad} faces differ')
    print('reproduce: OK, baseline matches the committed face scores')


def objective(m):
    v = [m[f'laurens|{s}'].get('auc') for s in ('gsv', 'mly')]
    return None if None in v else sum(v) / 2


def guards(m, base):
    """Section 3's guards against the baseline on Seattle dev (and coverage on both cities)."""
    def ge(x, y, tol):
        return x is not None and y is not None and x >= y - tol - 1e-12
    s, b = m['seattle|gsv'], base['seattle|gsv']
    return {'auc': ge(s.get('auc'), b.get('auc'), GUARD_AUC),
            'disc_auc': ge(m['seattle|gsv|disc_auc'], base['seattle|gsv|disc_auc'], GUARD_DISC_AUC),
            'recall': ge(s.get('recall'), b.get('recall'), GUARD_RECALL),
            'laurens_specificity': all(ge(m[k].get('specificity'), base[k].get('specificity'), GUARD_SPEC)
                                       for k in ('laurens|gsv', 'laurens|mly')),
            'coverage': all(ge(m[k]['coverage'], base[k]['coverage'], GUARD_COVERAGE)
                            for k in ('seattle|gsv', 'laurens|gsv', 'laurens|mly'))}


def select(results, base):
    """Section 3's rule: among configs passing every guard, the highest Laurens-dev full-face
    AUC (mean of GSV and Mapillary); any config within SELECT_TIE of the best goes to the one
    with the fewest changes from the baseline (the baseline is always a candidate)."""
    ok = [m for m in results if all(guards(m, base).values()) and objective(m) is not None]
    top = max(objective(m) for m in ok)
    near = [m for m in ok if objective(m) >= top - SELECT_TIE - 1e-12]
    return min(near, key=lambda m: (n_changes(m['cfg']), -objective(m)))


def cmd_dev(args):
    sea, lau, grids = load_all(args, args.truth_overrides)
    target = spec_target(sea, grids)
    print(f'specificity target (baseline, Seattle dev GSV, tau {TAU_201:.4f}): {target:.4f}')
    res = []
    for cfg in CONFIGS:
        m, _, _ = evaluate(cfg, sea, lau, grids, target)
        res.append(m)
    base = next(m for m in res if m['config'] == cfg_name(BASELINE))
    for m in res:
        m['guards'] = guards(m, base)
        print(f"{m['config']:32s} obj {objective(m):.3f} lau-gsv {m['laurens|gsv']['auc']:.3f} "
              f"lau-mly {m['laurens|mly']['auc']:.3f} sea {m['seattle|gsv']['auc']:.3f} "
              f"disc {m['seattle|gsv|disc_auc']:.3f} tau {m['tau']:.4f} "
              f"guards {'ok' if all(m['guards'].values()) else m['guards']}")
    final = select(res, base)
    out = Path(args.out)
    nz.write_json(out / 'dev_grid.json', {'spec_target': target, 'configs': res,
                                          'baseline': base['config']})
    ov = args.truth_overrides
    nz.write_json(out / 'selection.json', {
        'selected': final['config'], 'cfg': final['cfg'], 'baseline': base['config'],
        'spec_target': target, 'tau': {'baseline': base['tau'], 'selected': final['tau']},
        'objective': objective(final), 'baseline_objective': objective(base),
        'truth_overrides': rel(ov) if ov else None,
        'truth_overrides_sha256': nz.sha256_file(ov) if ov else None})
    print(f"selected {final['config']} (objective {objective(final):.3f} vs baseline {objective(base):.3f})")


def paired(faces, b_sc, a_sc, tau_b, tau_a, weighted, n_boot):
    """Arm minus baseline (full-face truth, faces either arm scores): point and street-cluster
    bootstrap 95% CI of AUC, recall, specificity, precision; plus each arm's coverage."""
    keys = ('auc', 'recall', 'specificity', 'precision')

    def fn(rows):
        b = block(rows, b_sc, tau_b, weighted=weighted)
        a = block(rows, a_sc, tau_a, weighted=weighted)
        return {k: (a[k] - b[k]) if a.get(k) is not None and b.get(k) is not None else None
                for k in keys}
    rr = [f for f in faces if f['tfull']]
    reps = nz.bootstrap(rr, fn, n_boot, SEED)
    common = [f for f in rr if b_sc.get(f['face_uid']) is not None and a_sc.get(f['face_uid']) is not None]
    return {'diff': fn(rr), 'ci95': {k: nz.ci(reps, k) for k in keys},
            'diff_common_faces': fn(common), 'n_common': len(common),
            'baseline': block(rr, b_sc, tau_b, weighted=weighted),
            'arm': block(rr, a_sc, tau_a, weighted=weighted)}


def selection_overrides(sel):
    """The truth-overrides file dev used (recorded in selection.json), checked by sha256."""
    ov = sel.get('truth_overrides')
    if not ov:
        return None
    path = REPO / ov
    if nz.sha256_file(path) != sel['truth_overrides_sha256']:
        raise SystemExit(f'{ov} changed since dev selection')
    return path


def cmd_power(args):
    """Expected CI half-width and 80%-power detectable AUC gain on Laurens test, per source,
    from the dev split's paired street-cluster bootstrap SD of the selected config's gain,
    scaled by sqrt(scored dev streets / scored test streets). Uses dev's truth overrides."""
    sel = json.loads((Path(args.out) / 'selection.json').read_text())
    if sel['selected'] == sel['baseline']:
        nz.write_json(Path(args.out) / 'power.json', {'selected': sel['selected'], 'result': 'baseline retained; no power computed'})
        print('baseline retained on dev: no power to compute')
        return
    sea, lau, grids = load_all(args, selection_overrides(sel))
    arm = norm(sel['cfg'])
    out = {'selected': sel['selected'], 'truth_overrides': sel.get('truth_overrides')}
    for src in ('gsv', 'mly'):
        b = scores_for(BASELINE, grids['laurens'], {src: lau[1][src]})[src]
        a = scores_for(arm, grids['laurens'], {src: lau[1][src]})[src]

        def scored(split):
            return [f for f in lau[0] if f['split'] == split and f['tfull']
                    and b.get(f['face_uid']) is not None and a.get(f['face_uid']) is not None]
        dev, test = scored('dev'), scored('test')
        n_dev = len({f['street_edge_id'] for f in dev})
        n_test = len({f['street_edge_id'] for f in test})

        def gain(rows):
            x, y = block(rows, a).get('auc'), block(rows, b).get('auc')
            return {'d': None if x is None or y is None else x - y}
        reps = [r['d'] for r in nz.bootstrap(dev, gain, args.n_boot, SEED) if r['d'] is not None]
        sd = float(np.std(reps)) * (n_dev / n_test) ** 0.5
        out[src] = {'n_dev_streets': n_dev, 'n_test_streets': n_test, 'n_valid_reps': len(reps),
                    'dev_auc_gain': gain(dev)['d'], 'expected_ci_halfwidth': 1.96 * sd,
                    'mde_80': (1.96 + 0.84) * sd}
    nz.write_json(Path(args.out) / 'power.json', out)
    print(json.dumps(out, indent=1))


BAND_ORACLE_CARDS = REPO / 'docs' / 'data' / 'band_oracle' / 'cards.csv'


def committed_sha(path):
    """sha256 of a file that must be committed and unmodified (refuses otherwise)."""
    import subprocess
    rp = rel(path)
    st = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', rp],
                        capture_output=True, text=True, check=True).stdout.strip()
    tracked = subprocess.run(['git', '-C', str(REPO), 'ls-files', '--error-unmatch', rp],
                             capture_output=True, text=True).returncode == 0
    if st or not tracked:
        raise SystemExit(f'{rp} must be committed and unmodified before held-out scoring')
    return nz.sha256_file(path)


def cmd_heldout(args):
    out = Path(args.out).resolve()
    sel = json.loads((out / 'selection.json').read_text())
    if 'DRAFT pre-registration' in PREREG.read_text():
        raise SystemExit('docs/whole-face.md is still a draft: freeze it first')
    if sel['selected'] == sel['baseline']:
        nz.write_json(out / 'heldout_metrics.json', {
            'locks': {rel(out / 'selection.json'): committed_sha(out / 'selection.json')},
            'result': 'baseline retained on dev; no held-out run'})
        print('baseline retained on dev: the held-out sets stay unscored')
        return
    if not (args.grid_holdout and args.holdout_work):
        raise SystemExit('--grid-holdout and --holdout-work are required once dev selects a challenger')
    ov = selection_overrides(sel)
    lock_paths = [out / 'selection.json', out / 'dev_grid.json', out / 'power.json', PREREG,
                  Path(__file__).resolve(), Path(nz.__file__).resolve(),
                  OUT_DIR / 'seattle_holdout' / 'face_sample.csv',
                  OUT_DIR / 'seattle_holdout' / 'population.json'] + ([ov] if ov else [])
    locks = {rel(p): committed_sha(p) for p in lock_paths}
    pop = json.loads((OUT_DIR / 'seattle_holdout' / 'population.json').read_text())
    if nz.sha256_file(args.sp_face) != pop['inputs']['sp_face_sha256']:
        raise SystemExit('--sp-face is not the SDOT table the hold-out was drawn from')
    arm = norm(sel['cfg'])
    sea, lau, grids = load_all(args, ov)
    grids['holdout'] = load_grid(args.grid_holdout)
    hold = load_seattle(args.sp_face, data=OUT_DIR / 'seattle_holdout', work=args.holdout_work,
                        sources=('gsv',))
    oracle = {int(r['face_uid'].split(':')[1]) for r in nz.read_csv(BAND_ORACLE_CARDS)}
    target = sel['spec_target']
    sc = {}
    for name, cfg in (('baseline', BASELINE), ('arm', arm)):
        s = scores_for(cfg, grids['seattle'], sea[1])
        tau = tau_at_spec([f for f in sea[0] if f['split'] == 'dev'], s['gsv'], target)
        sc[name] = {'sea': s, 'lau': scores_for(cfg, grids['laurens'], lau[1]),
                    'hold': scores_for(cfg, grids['holdout'], hold[1]), 'tau': tau}
    B, A = sc['baseline'], sc['arm']
    for k, X in (('baseline', B), ('selected', A)):
        if abs(X['tau'] - sel['tau'][k]) > 1e-12:
            raise SystemExit(f'{k} tau {X["tau"]} differs from dev selection {sel["tau"][k]}')
    res = {'locks': locks, 'selected': sel['selected'], 'baseline': sel['baseline'],
           'spec_target': target, 'tau': {'baseline': B['tau'], 'arm': A['tau']}}
    lt = [f for f in lau[0] if f['split'] == 'test']
    groups = {'laurens_test': lt, 'laurens_test_no_oracle': [f for f in lt if f['street_edge_id'] not in oracle]}
    for g, faces in groups.items():
        for src in ('gsv', 'mly'):
            res[f'{g}|{src}'] = paired(faces, B['lau'][src], A['lau'][src], B['tau'], A['tau'], False, args.n_boot)
    st = [f for f in sea[0] if f['split'] == 'test']
    res['seattle_test|gsv'] = paired(st, B['sea']['gsv'], A['sea']['gsv'], B['tau'], A['tau'], True, args.n_boot)
    res['seattle_holdout|gsv'] = paired(hold[0], B['hold']['gsv'], A['hold']['gsv'], B['tau'], A['tau'], True, args.n_boot)
    for name, X in (('baseline', B), ('arm', A)):
        res[f'seattle_holdout|gsv|disc_auc|{name}'] = disc_auc(hold[0], X['hold']['gsv'], True)
        res[f'seattle_holdout|gsv|swap_auc|{name}'] = disc_auc(hold[0], X['hold']['gsv'], True, swap=True)
        # calibration (reported): each source's own Laurens-dev tau at the same specificity target
        for src in ('gsv', 'mly'):
            ld = [f for f in lau[0] if f['split'] == 'dev']
            t = tau_at_spec(ld, X['lau'][src], target, weighted=False)
            res[f'calibration|{src}|{name}'] = {'laurens_dev_tau': t, 'seattle_tau': X['tau'],
                                                'laurens_test_at_dev_tau': block(lt, X['lau'][src], t)}
    res['passes'] = passes(res)
    nz.write_json(out / 'heldout_metrics.json', res)
    print(json.dumps(res['passes'], indent=1))


def passes(res):
    """Section 4's bars, per source; 'adopt' when every bar for that source holds."""
    def ge(x, t):
        return x is not None and x >= t - 1e-12
    h = res['seattle_holdout|gsv']
    hold = {'auc': ge(h['diff']['auc'], -BAR_HOLD_AUC),
            'precision': ge(h['diff']['precision'], -BAR_HOLD_PRECISION),
            'recall': ge(h['diff']['recall'], -BAR_HOLD_RECALL),
            'disc_auc': (res['seattle_holdout|gsv|disc_auc|arm'] is not None
                         and res['seattle_holdout|gsv|disc_auc|baseline'] is not None
                         and res['seattle_holdout|gsv|disc_auc|arm']
                         >= res['seattle_holdout|gsv|disc_auc|baseline'] - BAR_HOLD_DISC_AUC - 1e-12),
            'coverage': ge(h['arm']['coverage'] - h['baseline']['coverage'], -BAR_HOLD_COVERAGE)}
    out = {'seattle_holdout': hold}
    for src in ('gsv', 'mly'):
        m, n = res[f'laurens_test|{src}'], res[f'laurens_test_no_oracle|{src}']
        bars = {'auc_gain_ci_above_0': m['ci95']['auc'] is not None and m['ci95']['auc'][0] > 0,
                'recall_gain': ge(m['diff']['recall'], BAR_RECALL_GAIN),
                'specificity': ge(m['diff']['specificity'], -BAR_SPEC_LOSS),
                'coverage': ge(m['arm']['coverage'] - m['baseline']['coverage'], -BAR_HOLD_COVERAGE),
                'no_oracle_auc_gain_positive': n['diff']['auc'] is not None and n['diff']['auc'] > 0}
        all_hold = all(hold.values())
        if all(bars.values()) and all_hold:
            reading = 'adopt'
        elif (bars['auc_gain_ci_above_0'] and bars['no_oracle_auc_gain_positive']
              and bars['coverage'] and all_hold):
            reading = 'partial (ranking better, operating point not)'
        else:
            reading = 'not adopted'
        out[src] = {**bars, 'reading': reading}
    return out


PANEL_PX = 400
WALK_RGB = (40, 220, 60)
CURB_RGB = (250, 210, 30)
OCC_RGB = (200, 60, 200)


def cmd_diagnose(args):
    """Contact sheet per face (klone: needs views and label maps). One row per view: the photo
    with the scored band undimmed and walkway pixels tinted, then the whole label map coded
    walkway / curb / occluder / other, so walkway found outside the band shows too."""
    from PIL import Image, ImageDraw
    import band_oracle as bo
    mask, nf_row = bo.band_mask()
    seg = json.loads((Path(args.labels) / 'segment_manifest.json').read_text())
    id2label = {int(k): v for k, v in seg['id2label'].items()}
    lut = np.zeros((256, 3), np.uint8) + 90
    for ids, rgb in ((nz.class_ids(id2label, nz.WALKWAY_CLASSES), WALK_RGB),
                     (nz.class_ids(id2label, nz.CURB_CLASSES), CURB_RGB),
                     (nz.class_ids(id2label, nz.OCCLUDER_CLASSES), OCC_RGB)):
        lut[ids] = rgb
    walk_ids = nz.class_ids(id2label, nz.WALKWAY_CLASSES)
    want = set(Path(args.faces).read_text().split())
    views = [r for f in args.views_csv for r in nz.read_csv(f) if r['face_uid'] in want]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_face = {}
    for v in views:
        by_face.setdefault((v['face_uid'], v['source']), []).append(v)
    bp = nz.band_pixels()
    for (fu, src), vs in sorted(by_face.items()):
        vs.sort(key=lambda v: float(v['s_m']))
        sheet = Image.new('RGB', (2 * PANEL_PX, len(vs) * (PANEL_PX + 18)), 'white')
        dr = ImageDraw.Draw(sheet)
        for i, v in enumerate(vs):
            img = next(iter(Path(args.views).rglob(v['view_id'] + '.jpg')), None)
            lab = Path(args.labels) / v['source'] / (v['view_id'] + '.png')
            y = i * (PANEL_PX + 18)
            if img is None or not lab.exists():
                dr.text((4, y + 4), f"{v['view_id']}: missing", fill='red')
                continue
            a = np.asarray(Image.open(img).convert('RGB')).astype(np.float32)
            L = np.asarray(Image.open(lab))
            walk = np.isin(L, walk_ids)
            a[~mask] *= 0.45
            a[mask & walk] = 0.4 * a[mask & walk] + 0.6 * np.array(WALK_RGB)
            a[nf_row - 1:nf_row + 1, :40] = a[nf_row - 1:nf_row + 1, -40:] = 255
            share = nz.view_score(np.bincount(L[bp['row'], bp['col']], minlength=max(id2label) + 1),
                                  id2label)['walk_share']
            p1 = Image.fromarray(a.clip(0, 255).astype(np.uint8)).resize((PANEL_PX, PANEL_PX))
            p2 = Image.fromarray(lut[L]).resize((PANEL_PX, PANEL_PX), Image.NEAREST)
            sheet.paste(p1, (0, y + 18))
            sheet.paste(p2, (PANEL_PX, y + 18))
            dr.text((4, y + 3), f"{v['view_id']}  s={float(v['s_m']):.0f} m  date={v['date']}  "
                    f"walk_share={share if share is None else round(share, 3)}", fill='black')
        sheet.save(out / f"{fu.replace(':', '_')}_{src}.jpg", quality=80)
    print(f'diagnose: {len(by_face)} face sheets -> {out}')


TRUTH_CHECK = [
    ('laurens:99:right', 'Is the thin strip about 4-5 m behind the curb, at the same depth in every view, a real sidewalk?'),
    ('laurens:116:right', 'Is the parallel strip showing through the gravel and lawn (among the driveways) a real sidewalk?'),
    ('laurens:134:left', 'Mainly the Mapillary view at s = 99 m: only the cross street\'s corner walk, or does sidewalk run along this face at its end?'),
    ('seattle:5922:left', 'Is the paved curb-side strip at s = 61 and 71 m a sidewalk? (Nothing at s = 21-41 m, so partial at most.)'),
    ('seattle:25678:left', 'Is the wide paved strip behind the road edge (s = 20 and 102 m) a sidewalk, or an asphalt shoulder?'),
    ('seattle:186:left', 'Is the narrow strip at the foot of the retaining wall a walk, or a ledge?'),
]
# Neon's symmetric check: the 5 lowest-scoring (baseline, min over sources) dev faces labeled
# full present in each city, rated the same way, so dev truth is not corrected on one side only.
TRUTH_CHECK_PRESENT = ['seattle:6199:left', 'seattle:11723:right', 'seattle:18595:left',
                       'seattle:16973:left', 'seattle:25049:right', 'laurens:82:left',
                       'laurens:46:left', 'laurens:98:right', 'laurens:67:left', 'laurens:131:right']
TRUTH_VERDICTS = [
    ('yes', 'yes', 'sidewalk runs along this side across most of the view'),
    ('some', 'some', 'a piece: it starts, ends, or is a short stretch'),
    ('no', 'no', 'no sidewalk along this side in this view'),
    ('cant_tell', "can't tell", 'blocked, blurry, or not enough to judge'),
]
TRUTH_INTRO = '''<p>Six dev faces labeled <strong>full absent</strong> whose views may show a real sidewalk
(<code>docs/data/whole_face/diagnosis/tags.md</code>). Each card is one plain view toward one side of a
block, from GSV or Mapillary, grouped by face and ordered along the block by <code>s</code> (metres from
the block's start).</p>
<p>For each view: is there a sidewalk (a paved walkway) running along <em>this</em> side of the street?
A cross street's sidewalk, a walk to a door, a driveway, a building-front walk behind a parking lot and a
paved road shoulder do not count. A face's verdict is derived from its views (all no = absent, all yes =
present, otherwise partial). The labeled truth stays as it is; your verdicts only test whether dev's
selection is stable (docs/whole-face.md section 6).</p>'''

TRUTH_INTRO_PRESENT = '''<p>Ten dev faces, in random order. Each card is one plain view toward one side of a
block, from GSV or Mapillary, grouped by face and ordered along the block by <code>s</code> (metres from
the block's start).</p>
<p>For each view: is there a sidewalk (a paved walkway) running along <em>this</em> side of the street?
A cross street's sidewalk, a walk to a door, a driveway, a building-front walk behind a parking lot and a
paved road shoulder do not count.</p>
<p><strong>Occlusion:</strong> if parked cars, trees or bins hide part of a sidewalk that clearly runs
on behind them, answer <strong>yes</strong>. Use <strong>some</strong> only when the sidewalk itself
starts, ends or is a short stretch in the view, and <strong>can't tell</strong> when too much is hidden
to know.</p>'''


def cmd_truth_sheet(args):
    """A review page for Jon's check of the possible truth errors (dev faces only): one card
    per plain view, so the segmenter's output never steers the rating."""
    from review_sheet import build_card_sheet
    import shutil
    raw, out = Path(args.views), Path(args.out)
    (out / 'img').mkdir(parents=True, exist_ok=True)
    csvs = {'laurens': [LAU_DATA / 'views_gsv.csv', LAU_DATA / 'views_mly.csv'],
            'seattle': [nz.DATA_DIR / 'views_gsv.csv']}
    cards = []
    if args.set == 'present':
        import random
        faces = list(TRUTH_CHECK_PRESENT)
        random.Random(SEED).shuffle(faces)     # city and score order hidden
        sheet, export = 'whole_face_truth_present_246', 'whole_face_truth_present_246_verdicts.json'
    else:
        faces = [fu for fu, _q in TRUTH_CHECK]   # the questions describe the segmenter: never shown
        sheet, export = 'whole_face_truth_views_246', 'whole_face_truth_246_verdicts.json'
    for i, fu in enumerate(faces, 1):
        vv = [v for f in csvs[fu.split(':')[0]] for v in nz.read_csv(f) if v['face_uid'] == fu]
        vv.sort(key=lambda v: (v['source'], float(v['s_m'])))
        for v in vv:
            src = next(raw.rglob(v['view_id'] + '.jpg'))
            shutil.copyfile(src, out / 'img' / src.name)
            name = 'GSV' if v['source'] == 'gsv' else 'Mapillary'
            lab = f"Face {i} ({fu}), {name}, s = {float(v['s_m']):.0f} m, {v['date']}"
            cards.append({'id': v['view_id'], 'label': lab, 'img': f'img/{src.name}',
                          'alt': f'{lab}: a plain view toward this side of the street'})
    html = build_card_sheet(sheet=sheet,
                            title='Sidewalk along this side? (whole-face truth check, issue 246)',
                            intro_html=TRUTH_INTRO_PRESENT if args.set == 'present' else TRUTH_INTRO,
                            question='is there sidewalk along this side?',
                            verdicts=TRUTH_VERDICTS, cards=cards,
                            export_name=export, card_min_px=520)
    (out / 'index.html').write_text(html, encoding='utf-8', newline='\n')
    print(f'{out / "index.html"}: {len(cards)} cards')


HOLDOUT_SEED = 20261217
HOLDOUT_DIR = Path(__file__).resolve().parents[1] / 'docs' / 'data' / 'whole_face' / 'seattle_holdout'


def cmd_holdout(args):
    """A fresh Seattle sample for held-out scoring: #201's sampler and strata, a new seed, and
    every street #201 sampled (either face, dev or test) removed from the population first."""
    used = {int(r['street_edge_id']) for r in nz.read_csv(args.exclude)}
    sp = nz.read_csv(args.sp_face)
    streets = nz.load_streets(args.streets)
    faces = [r for r in nz.eligible_faces(sp, streets) if int(r['street_edge_id']) not in used]
    sample, pop, smp = nz.draw_sample(faces, seed=HOLDOUT_SEED)
    for r in sample:                       # built_frac decides the full-face tier later
        src = next(f for f in faces if int(f['street_edge_id']) == r['street_edge_id']
                   and f['ps_side'] == r['street_side'])
        r['built_frac'] = round(float(src['built_frac']), 4)
        r['split'] = 'holdout'        # draw_sample's dev/test split does not apply here
    hit = {r['street_edge_id'] for r in sample} & used
    assert not hit, f'held-out sample reuses #201 streets: {sorted(hit)[:5]}'
    out = Path(args.out)
    nz.write_csv(out / 'face_sample.csv', sample)
    edges = sorted({r['street_edge_id'] for r in sample})
    nz.write_json(out / 'edges.geojson', {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': streets[e]['coords']},
         'properties': {'street_edge_id': e, 'way_type': streets[e]['way_type'],
                        'osm_way_id': streets[e]['osm_way_id'], 'osm_ways': streets[e]['osm_ways'],
                        'region_name': streets[e]['region_name']}} for e in edges]})
    nz.write_json(out / 'population.json', {
        'seed': HOLDOUT_SEED, 'n_excluded_streets': len(used),
        'n_eligible_faces_after_exclusion': len(faces), 'population_by_stratum': pop,
        'sample_by_stratum': smp, 'n_sampled_streets': len(edges),
        'inputs': {'sp_face_sha256': nz.sha256_file(args.sp_face),
                   'streets_sha256': nz.sha256_file(args.streets),
                   'exclude_sha256': nz.sha256_file(args.exclude)}})
    print(f'holdout: excluded {len(used)} streets; eligible faces {len(faces)}; '
          f'population {pop}; sample {smp}; streets {len(edges)}')


# --- city-qc: the truth-independent GIS-QC holdout (DC/Houston plan 2.4; build plan A4) -----------

QC_SEED = 20261218
DENSITY_CUTS = (13.7, 16.4)        # Seattle's 9(c) terciles, km of PS street per km^2 within 400 m
WAY_ORDER = ('residential', 'tertiary', 'secondary', 'primary')
TERCILES = ('low', 'mid', 'high')


def tercile(d, cuts=DENSITY_CUTS):
    """Example:

    >>> tercile(10.0), tercile(15.0), tercile(20.0)
    ('low', 'mid', 'high')
    """
    return 'low' if d < cuts[0] else 'mid' if d < cuts[1] else 'high'


def qc_strata(rows, min_cell=2):
    """way_type x density tercile for each row ({'edge_id', 'way_type', 'density'}), with
    deterministic merges: a way_type with < min_cell streets joins its neighbour in WAY_ORDER,
    then a cell with < min_cell streets joins the middle tercile (or, for 'mid', the larger
    neighbour). Returns ({edge_id: stratum}, [merge notes]).

    >>> rows = [{'edge_id': i, 'way_type': 'residential', 'density': 10.0 + i} for i in range(9)]
    >>> rows.append({'edge_id': 99, 'way_type': 'primary', 'density': 12.0})
    >>> s, notes = qc_strata(rows)
    >>> s[99], s[0], s[8], notes
    ('residential|low', 'residential|low', 'residential|high', ['way_type primary (1) -> secondary', 'way_type secondary (1) -> tertiary', 'way_type tertiary (1) -> residential'])
    """
    notes = []
    wt = {r['edge_id']: r['way_type'] for r in rows}
    for _ in range(len(WAY_ORDER)):
        cnt = Counter(wt.values())
        small = [w for w in reversed(WAY_ORDER) if 0 < cnt.get(w, 0) < min_cell]
        if not small:
            break
        w = small[0]
        i = WAY_ORDER.index(w)
        to = WAY_ORDER[i - 1] if i > 0 else WAY_ORDER[1]
        notes.append(f'way_type {w} ({cnt[w]}) -> {to}')
        for k, v in wt.items():
            if v == w:
                wt[k] = to
    cell = {r['edge_id']: (wt[r['edge_id']], tercile(r['density'])) for r in rows}
    for w in sorted({c[0] for c in cell.values()}):
        for t in ('low', 'high', 'mid'):
            n = sum(1 for c in cell.values() if c == (w, t))
            if 0 < n < min_cell:
                to = 'mid' if t != 'mid' else max(('low', 'high'),
                                                   key=lambda x: sum(1 for c in cell.values() if c == (w, x)))
                notes.append(f'cell {w}|{t} ({n}) -> {w}|{to}')
                for k, v in cell.items():
                    if v == (w, t):
                        cell[k] = (w, to)
    return {k: f'{w}|{t}' for k, (w, t) in cell.items()}, notes


def qc_ranks(strata, city, seed=QC_SEED):
    """Seeded rank within each stratum, independent of input order (edges sorted by id first).

    >>> qc_ranks({3: 'a', 1: 'a', 2: 'b'}, 'dc') == qc_ranks({1: 'a', 2: 'b', 3: 'a'}, 'dc')
    True
    """
    out = {}
    by = defaultdict(list)
    for e in sorted(strata):
        by[strata[e]].append(e)
    for st, edges in sorted(by.items()):
        rng = random.Random(f'{seed}:{city}:{st}')
        perm = edges[:]
        rng.shuffle(perm)
        out.update({e: i for i, e in enumerate(perm)})
    return out


def sainte_lague(sizes, total):
    """Seats one at a time by N_h / (2 s_h + 1), never above N_h. Sequential, so it is house
    monotone: every stratum's quota at total + 1 is >= its quota at total.

    >>> sainte_lague({'a': 50, 'b': 30, 'c': 20}, 10)
    {'a': 5, 'b': 3, 'c': 2}
    >>> all(sainte_lague({'a': 7, 'b': 5, 'c': 1}, t)[k] <= sainte_lague({'a': 7, 'b': 5, 'c': 1}, t + 1)[k]
    ...     for t in range(12) for k in 'abc')
    True
    """
    seats = {k: 0 for k in sizes}
    for _ in range(min(total, sum(sizes.values()))):
        k = max((k for k in sorted(sizes) if seats[k] < sizes[k]),
                key=lambda k: (sizes[k] / (2 * seats[k] + 1), k))
        seats[k] += 1
    return seats


def qc_total(n, frac=None, min_per_half=None, cap_frac=0.2):
    """QC size: DC takes frac of the frame; Houston takes >= 2 * min_per_half, capped at
    cap_frac (the cap wins; the shortfall is reported).

    >>> qc_total(1000, frac=0.2)
    (200, None)
    >>> qc_total(1500, min_per_half=90)
    (180, None)
    >>> qc_total(500, min_per_half=90)
    (100, 'cap 20% of 500 binds: 100 < 180 wanted')
    """
    cap = int(math.floor(cap_frac * n))
    if frac is not None:
        return min(int(round(frac * n)), cap), None
    want = 2 * min_per_half
    if want > cap:
        return cap, f'cap {cap_frac:.0%} of {n} binds: {cap} < {want} wanted'
    return want, None


def qc_carve(strata, ranks, total):
    """{edge_id: 'qc_a' | 'qc_b' | 'study'}: each stratum's rank prefix of its Sainte-Lague
    quota is QC, alternating a/b by rank parity, so growing `total` only extends prefixes."""
    sizes = Counter(strata.values())
    quota = sainte_lague(dict(sizes), total)
    return {e: ('study' if ranks[e] >= quota[strata[e]] else 'qc_a' if ranks[e] % 2 == 0 else 'qc_b')
            for e in strata}


def city_qc_selftest():
    """Synthetic checks for build-plan A4 (called from gis_face_truth.py selftest)."""
    fails = []
    rng = random.Random(1)
    rows = [{'edge_id': i, 'way_type': rng.choice(WAY_ORDER), 'density': rng.uniform(5, 25)} for i in range(400)]
    strata, _ = qc_strata(rows)
    ranks = qc_ranks(strata, 'houston')
    shuffled = rows[:]
    rng.shuffle(shuffled)
    s2, _ = qc_strata(shuffled)
    if qc_ranks(s2, 'houston') != ranks:
        fails.append('city-qc not row-order invariant')
    small, big = qc_carve(strata, ranks, 60), qc_carve(strata, ranks, 80)
    for split in ('qc_a', 'qc_b'):
        if not {e for e, v in small.items() if v == split} <= {e for e, v in big.items() if v == split}:
            fails.append(f'city-qc growth not prefix-stable for {split}')
    if sum(v != 'study' for v in big.values()) != 80:
        fails.append('city-qc total mismatch')
    a = sum(v == 'qc_a' for v in big.values())
    if abs(a - 40) > len(set(strata.values())):
        fails.append(f'city-qc halves unbalanced: {a} of 80')
    if qc_ranks(strata, 'dc') == ranks:
        fails.append('city salt has no effect')
    return fails


def cmd_city_qc(args):
    """Carve the GIS-QC holdout from a city's filtered frame (eligible + in-scope [+ ownership])."""
    import whole_face_followup as fu
    streets = nz.load_streets(args.streets)
    frame = [r for r in nz.read_csv(args.frame) if r['keep'] in ('True', 'true', '1', 't')]
    keep = sorted(int(r['edge_id']) for r in frame)
    assert len(set(keep)) == len(keep), 'duplicate edge_id in the frame'
    lat0 = float(np.mean([c[1] for st in streets.values() for c in st['coords']]))
    at = fu.density_index(streets, lat0=lat0)
    rows = [{'edge_id': e, 'way_type': streets[e]['way_type'], 'density': at(*fu.midpoint(streets[e]['coords']))}
            for e in keep]
    strata, notes = qc_strata(rows)
    ranks = qc_ranks(strata, args.city)
    total, shortfall = qc_total(len(rows), frac=args.frac, min_per_half=args.min_per_half)
    split = qc_carve(strata, ranks, total)
    if args.min_per_half:
        # odd per-stratum quotas put more ranks in QC-a, so grow the prefix until BOTH halves
        # reach min_per_half (plan 2.4: >= 90 streets per half), still under the 20% cap
        cap = qc_total(len(rows), min_per_half=10 ** 9)[0]
        while min(Counter(split.values()).get(h, 0) for h in ('qc_a', 'qc_b')) < args.min_per_half and total < cap:
            total += 1
            split = qc_carve(strata, ranks, total)
        if min(Counter(split.values()).get(h, 0) for h in ('qc_a', 'qc_b')) < args.min_per_half:
            shortfall = (shortfall or '') + f' halves below {args.min_per_half} at the cap'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dens = {r['edge_id']: r['density'] for r in rows}
    path = out / 'qc_holdout.csv'
    nz.write_csv(path, [{'edge_uid': f'{args.city}:{e}', 'edge_id': e, 'qc_split': split[e], 'stratum': strata[e],
                         'rank': ranks[e], 'density': round(dens[e], 3)} for e in keep])
    counts = Counter(split.values())
    nz.write_json(out / 'qc_holdout.json', {
        'city': args.city, 'seed': QC_SEED, 'frame_streets': len(rows), 'qc_total': total, 'shortfall': shortfall,
        'counts': dict(counts), 'by_stratum': {st: dict(Counter(split[e] for e in strata if strata[e] == st))
                                               for st in sorted(set(strata.values()))},
        'merges': notes, 'density_lat0': lat0, 'density_cuts': DENSITY_CUTS,
        'qc_holdout_sha256': nz.sha256_file(path),
        'inputs': {'streets_sha256': nz.sha256_file(args.streets), 'frame_sha256': nz.sha256_file(args.frame)}})
    print(f'city-qc {args.city}: frame {len(rows)}; QC {total} ({dict(counts)}); '
          f'{len(notes)} merges; {shortfall or "no shortfall"}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('grid')
    s.add_argument('--labels', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--limit', type=int, default=0)
    s = sub.add_parser('check')
    s.add_argument('--grid', required=True)
    s.add_argument('--bands', required=True)
    for name in ('reproduce', 'dev', 'power'):
        s = sub.add_parser(name)
        s.add_argument('--grid-seattle', required=True)
        s.add_argument('--grid-laurens', required=True)
        s.add_argument('--sp-face', required=True)
        s.add_argument('--out', default=str(OUT_DIR))
        s.add_argument('--n-boot', type=int, default=N_BOOT)
        s.add_argument('--truth-overrides', help='diagnosis/truth_overrides.json (dev faces only)')
    s = sub.add_parser('heldout')
    s.add_argument('--grid-seattle', required=True)
    s.add_argument('--grid-laurens', required=True)
    s.add_argument('--grid-holdout', help='required unless dev kept the baseline')
    s.add_argument('--holdout-work', help='dir with the hold-out views_gsv.csv (required unless dev kept the baseline)')
    s.add_argument('--sp-face', required=True)
    s.add_argument('--out', default=str(OUT_DIR))
    s.add_argument('--n-boot', type=int, default=N_BOOT)
    s = sub.add_parser('diagnose')
    s.add_argument('--faces', required=True, help='file of face_uids, whitespace-separated')
    s.add_argument('--views-csv', nargs='+', required=True)
    s.add_argument('--views', required=True)
    s.add_argument('--labels', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('truth-sheet')
    s.add_argument('--views', required=True, help='dir holding the raw view JPEGs (searched recursively)')
    s.add_argument('--out', required=True)
    s.add_argument('--set', choices=('misses', 'present'), default='misses',
                   help="misses: the baseline's possible truth errors; present: the symmetric check")
    s = sub.add_parser('holdout')
    s.add_argument('--sp-face', required=True)
    s.add_argument('--streets', required=True)
    s.add_argument('--exclude', default=str(nz.DATA_DIR / 'face_sample.csv'))
    s.add_argument('--out', default=str(HOLDOUT_DIR))
    s = sub.add_parser('city-qc', help='carve the GIS-QC holdout (QC-a / QC-b) from a filtered city frame')
    s.add_argument('--city', required=True, choices=('dc', 'houston'))
    s.add_argument('--streets', required=True, help='the city PS streets geojson (full network: density)')
    s.add_argument('--frame', required=True, help='CSV with edge_id, keep: the eligible + in-scope frame')
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument('--frac', type=float, help='DC: share of the frame (0.2)')
    g.add_argument('--min-per-half', type=int, help='Houston: streets per QC half (90), capped at 20%%')
    s.add_argument('--out', required=True)
    args = p.parse_args(argv)
    {'city-qc': cmd_city_qc, 'grid': cmd_grid, 'check': cmd_check, 'reproduce': cmd_reproduce, 'dev': cmd_dev, 'power': cmd_power, 'heldout': cmd_heldout, 'diagnose': cmd_diagnose, 'holdout': cmd_holdout, 'truth-sheet': cmd_truth_sheet}[args.cmd](args)


if __name__ == '__main__':
    main()
