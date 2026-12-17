"""Crosswalk harvest: training labels from inventory, Vistas paint and Opus verdicts (#244).

The multi-rig Mapillary crosswalk harvest hashed its plan before any scan or fetch. Its training
portion has crosswalk_s4 detections, a Mask2Former Vistas class grid per pano (512 x 1024, classes
1 and 2 are crosswalk paint), inventory crosswalks from city and state GIS layers, and one Opus
answer (crosswalk / not_crosswalk / unsure, with a reason category) per review card. Cards come
in three kinds: `inv` (an inventory centroid projected into the pano), `det` (a crosswalk_s4
detection no inventory explains) and `vis` (a paint piece no inventory or detection explains).
This script turns those into training labels. It reads only CPU inputs and never the sealed split.

Rules (the harvest plan's section 4; the implementation decisions are in
docs/crosswalk-harvest-labels.md):

- Positive: an inventory projection in the sendable band with Vistas paint within 0.02 widths,
  localised by the largest paint component near it, split among every projection near that
  component (flat-cost watershed), cut to 9 m on flat ground and clipped to the band. Opus
  `crosswalk` or `unsure` keeps it; Opus `not_crosswalk` holds it for Jon's review (`--ratings`).
- Negative: a det or vis card Opus called `not_crosswalk` (not lane_marking or stop_line) with
  zero paint within 0.02 widths, unless it sits near a positive, near anything unresolved, or
  its trainer disc touches paint.
- Empty: an `empty_ok` pano with no Opus `crosswalk` card and no projection trains background
  below the gate, with ignore boxes at the far band, at unsure / lane / stop cards and at
  uncarded detections.

Outputs (in --out): labels.jsonl (canonical), pieces/<pano>.png, held/<card>.png (the pieces of
cards held for review), rampnet/<pano>.json (RampNet#274 schema), items_mlyh.jsonl,
next_stage_candidates.csv, VISTAS_SHA256SUMS, MANIFEST.json and SHA256SUMS. The build is
deterministic: --check rebuilds and compares.

Usage:
    python scripts/harvest_labels.py --root <harvest root> --out <out dir>
    python scripts/harvest_labels.py --root <harvest root> --out <out dir> --limit 50     # smoke
    python scripts/harvest_labels.py --root <harvest root> --out <out dir> \\
        --ratings <sheet A export> --trainer-py <RampNet stage_two/train.py>
    python scripts/harvest_labels.py --root <harvest root> --out <out dir> --check
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import tempfile
import types
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import detectors  # noqa: E402
import geo  # noqa: E402
import review_sheet  # noqa: E402
from detectors.registry import CROSSWALK, spec_for  # noqa: E402

# --- constants ------------------------------------------------------------------------------

#: The sendable band: the Crosswalk range gate (5.625 deg below the horizon) to the 49-degree rig
#: mask. prep_opus froze the cards with these literals; a test pins them.
GATE = 0.5 + spec_for(CROSSWALK).min_depression_deg / 180
RIG = detectors.NADIR_MASK_Y
SEND_CONF = spec_for(CROSSWALK).operational_confidence    # det cards: crosswalk_s4 at >= 0.23
GRID_H, GRID_W = 512, 1024                                  # the Vistas grid, = the trainer heatmap
BAND_ROWS = (int(GATE * GRID_H), math.ceil(RIG * GRID_H))   # rows [272, 396), as prep_opus
PAINT_CLASSES = (1, 2)                                      # Lane Marking - Crosswalk, Crosswalk - Plain
R_PAINT = 0.02          # "Vistas paint within 0.02 widths"
R_OPUS = 0.05           # Opus's circle = the scorer's match radius = the trainer's NEGATIVE_MIN_DIST
MIN_SEP = 0.03          # det / vis cards were made more than this from every projection (prep_opus metric)
MIN_PIECE_PX = 16       # a positive piece needs this many in-band grid pixels
PIECE_RADIUS_M = 9.0    # a piece is cut to cells within 9 m of its projection on flat ground
CAMERA_HEIGHT_M = geo.DEFAULT_CAMERA_HEIGHT_M               # 2.6 m, as every harvest projection
INV_RADIUS_M = 25.0     # inventory centroids within 25 m are projected (prep_opus)
NEG_DISC_PX = 30        # the trainer's negative disc: ceil(3 sigma), sigma 10 heatmap px
MIN_DIP_RAD = 1e-3      # rays at or above this dip never reach the ground (prep_gpu's cut)
FLOAT_DP = 6

VERDICTS = ('crosswalk', 'not_crosswalk', 'unsure')
KINDS = ('inv', 'det', 'vis')
REASONS = ('none', 'brick_sidewalk', 'car_roof', 'curb_ramp', 'driveway', 'lane_marking', 'other',
           'shadow', 'stop_line')
LANE_STOP = ('lane_marking', 'stop_line')
SHEET_A = 'harvest_j2_244'
RATING_VERDICTS = ('crosswalk', 'not_crosswalk', 'cant_tell')
NEXT_STAGE_WHYS = ('crosswalk_no_inventory', 'vistas_blank_positive')
BOXED_WHYS = ('unsure', 'lane_or_stop', 'uncarded_detection')
# Everything above the gate. The trainer's box covers rows floor(y_top * 512) to ceil(y_bottom * 512)
# inclusive, so the box must end at row 271: a y_bottom of GATE (row 272) would also ignore the first
# in-band row. 271 / 512 = 0.529296875 itself rounds up to 0.529297 at FLOAT_DP places, which the
# trainer reads as row 272 again (PR 245 review 2), so y_bottom is 271 / 512 rounded DOWN at FLOAT_DP.
FAR_BAND_BOX = (0.0, 1.0, 0.0, math.floor((BAND_ROWS[0] - 1) / GRID_H * 10 ** FLOAT_DP) / 10 ** FLOAT_DP)
# Sparse panos list the ignores within this many heatmap px of a positive point: an ignore point
# zeroes the cells of its 30 px disc that are nearer it than every positive, so one up to twice the
# disc radius away still reaches into a positive's disc. (Dated amendment 2026-12-16: the plan said
# 30 px, PR 245 review finding 1.)
IGNORE_POINT_PX = 2 * NEG_DISC_PX
# Demotions compare raw floats; this margin keeps a negative that rounds to within R_OPUS of a
# positive at FLOAT_DP places from reaching the export's refusal. Rounding moves this metric by up to
# about 1.12e-6 (PR 245 review 2), so the margin is 2e-6.
DEMOTE_EPS = 2e-6

CONSTANTS = {k: globals()[k] for k in (
    'GATE', 'RIG', 'SEND_CONF', 'GRID_H', 'GRID_W', 'BAND_ROWS', 'PAINT_CLASSES', 'R_PAINT', 'R_OPUS',
    'MIN_SEP', 'MIN_PIECE_PX', 'PIECE_RADIUS_M', 'CAMERA_HEIGHT_M', 'INV_RADIUS_M', 'NEG_DISC_PX',
    'MIN_DIP_RAD', 'FLOAT_DP', 'FAR_BAND_BOX', 'IGNORE_POINT_PX', 'DEMOTE_EPS')}

# Input layout under --root (each overridable by its own flag).
LAYOUT = {
    'cards': 'opus/cards.csv',
    'panos': 'opus/panos.csv',
    'opus_results': 'opus/results/mlyh_claude-opus-5-5.jsonl',
    'records': 'train/records.jsonl',
    'dets_s4': 'train/dets_s4.jsonl',
    'sealed_ids': 'selection/sealed_ids.txt',
    'plan': 'PLAN.md',
    'vistas_dir': 'train/vistas/train',
    'vectors_dir': 'vectors',
    'store_dir': 'train/store',
}

PanoResult = namedtuple('PanoResult', 'record pieces held diag')


# --- geometry -------------------------------------------------------------------------------


def wrap_dx(a, b):
    """Seam-wrapped |a - b| for x in pano widths."""
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def dist_w(x1, y1, x2, y2):
    """Distance in pano widths on both axes (y counted half), seam-wrapped. These are also the
    trainer's matcher units (NEGATIVE_MIN_DIST)."""
    return math.hypot(wrap_dx(x1, x2), (y1 - y2) / 2)


def prep_sep(x1, y1, x2, y2):
    """prep_opus.wrap_d: y counted in heights, the metric the cards' 0.03 separation used."""
    return math.hypot(wrap_dx(x1, x2), y1 - y2)


def paint_mask(grid):
    return np.isin(grid, PAINT_CLASSES)


def paint_near(grid, x, y, r=R_PAINT):
    """1 when any paint pixel centre lies within r widths of (x, y), on any row: prep_opus.paint_near,
    the function that froze each card's `vistas_xw_002`."""
    h, w = grid.shape
    rr = r * w
    cx, cy = x * w, y * h
    ys = np.arange(max(0, int(cy - rr) - 1), min(h, int(cy + rr) + 2))
    xs = np.arange(int(cx - rr) - 1, int(cx + rr) + 2)
    sub = np.isin(grid[ys][:, xs % w], PAINT_CLASSES)
    dy, dx = (ys + 0.5 - cy)[:, None], (xs + 0.5 - cx)[None, :]
    return int(bool((sub & (dx ** 2 + dy ** 2 <= rr ** 2)).any()))


def disc_mask(x, y, r, shape=(GRID_H, GRID_W)):
    """Grid cells whose centre is within r widths of (x, y), seam-wrapped: paint_near's disc."""
    h, w = shape
    rr = r * w
    dx = np.abs(np.arange(w) + 0.5 - x * w)
    dx = np.minimum(dx, w - dx)
    dy = np.arange(h) + 0.5 - y * h
    return dy[:, None] ** 2 + dx[None, :] ** 2 <= rr * rr


def trainer_disc(x, y, shape=(GRID_H, GRID_W), radius=NEG_DISC_PX):
    """The cells the trainer's negative disc covers: centre rounded and clamped as in
    train._nearest_dist_sq, radius 30 heatmap px, no seam wrap."""
    h, w = shape
    cx = max(0, min(int(round(x * w)), w - 1))
    cy = max(0, min(int(round(y * h)), h - 1))
    yy, xx = np.ogrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius


def label_components(mask):
    """8-connected components of a bool grid, joined across the 0/360 seam (also diagonally).
    Labels are 1..n in the raster order of each component's first pixel.

        >>> m = np.zeros((4, 8), bool); m[1, 0] = m[2, 7] = True
        >>> label_components(m)[1]
        1
    """
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return lab, 0
    parent = list(range(n + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    h = mask.shape[0]
    left, right = lab[:, 0], lab[:, -1]
    for r in np.nonzero(right)[0]:
        for rr in (r - 1, r, r + 1):
            if 0 <= rr < h and left[rr]:
                a, b = find(int(right[r])), find(int(left[rr]))
                if a != b:
                    parent[max(a, b)] = min(a, b)
    roots = np.array([find(i) for i in range(n + 1)])
    lab2 = roots[lab]
    flat = lab2.ravel()
    nz = np.flatnonzero(flat)
    uniq, first = np.unique(flat[nz], return_index=True)
    order = uniq[np.argsort(nz[first])]
    mapping = np.zeros(n + 1, np.int32)
    mapping[order] = np.arange(1, len(order) + 1)
    return mapping[lab2], len(order)


def near_components(lab, x, y, r=R_PAINT):
    """Sorted labels of the components with a pixel inside (x, y)'s r disc."""
    return sorted(int(k) for k in np.unique(lab[disc_mask(x, y, r, lab.shape)]) if k)


def _nearest_pixel(mask, x, y):
    """(row, col, squared px distance) of mask's nearest cell centre to (x, y), seam-wrapped;
    ties go to the first in raster order."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    dx = np.abs(xs + 0.5 - x * w)
    dx = np.minimum(dx, w - dx)
    d2 = dx ** 2 + (ys + 0.5 - y * h) ** 2
    i = int(np.argmin(d2))
    return int(ys[i]), int(xs[i]), float(d2[i])


def choose_largest(lab, comps, x, y):
    """Among `comps`, the one with the most in-band pixels; ties go to the smaller nearest-pixel
    distance to (x, y), then to the lower first pixel. 0 when `comps` is empty."""
    best, best_key = 0, None
    r0, r1 = BAND_ROWS
    for k in comps:
        m = lab == k
        key = (-int(m[r0:r1].sum()), _nearest_pixel(m, x, y)[2], int(np.flatnonzero(m.ravel())[0]))
        if best_key is None or key < best_key:
            best, best_key = k, key
    return best


def split_component(comp, seeds):
    """Split a component among seed points by flat-cost watershed: a multi-source breadth-first
    flood, 8-connected and wrapping the 0/360 seam, from each seed's nearest component cell. A cell
    goes to the seed that reaches it in the fewest steps; ties go to the earlier seed. Returns one
    mask per seed. A seed whose nearest cell an earlier seed already took gets nothing.

    Not scipy.ndimage.watershed_ift: with a flat cost it hands the whole component to the last
    marker (scipy 1.18.1, checked 2026-12-16), so it does not split at all.
    """
    if len(seeds) == 1:
        return [comp.copy()]
    h, w = comp.shape
    owner = np.zeros(comp.shape, np.int32)
    queue = []
    for m, (x, y) in enumerate(seeds, start=1):
        r, c, _ = _nearest_pixel(comp, x, y)
        if owner[r, c] == 0:
            owner[r, c] = m
            queue.append((r, c))
    steps = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    head = 0
    while head < len(queue):
        r, c = queue[head]
        head += 1
        m = owner[r, c]
        for dr, dc in steps:
            rr, cc = r + dr, (c + dc) % w
            if 0 <= rr < h and comp[rr, cc] and owner[rr, cc] == 0:
                owner[rr, cc] = m
                queue.append((rr, cc))
    return [owner == m for m in range(1, len(seeds) + 1)]


def ground_xy(x, y, height=CAMERA_HEIGHT_M):
    """(east, north) in metres of a pano point on flat ground, in the pano's own frame (x = 0.5 is
    straight ahead); inf when the ray does not reach the ground. Closed form, no pose:
    range = h / tan(dip), azimuth = (x - 0.5) * 2 pi."""
    dip = (y - 0.5) * math.pi
    if dip <= MIN_DIP_RAD:
        return math.inf, math.inf
    rng, az = height / math.tan(dip), (x - 0.5) * 2 * math.pi
    return rng * math.sin(az), rng * math.cos(az)


def ground_distance_m(x1, y1, x2, y2, height=CAMERA_HEIGHT_M):
    e1, n1 = ground_xy(x1, y1, height)
    e2, n2 = ground_xy(x2, y2, height)
    if math.isinf(e1) or math.isinf(e2):
        return math.inf
    return math.hypot(e1 - e2, n1 - n2)


_GROUND = {}


def _ground_grid(shape):
    if shape not in _GROUND:
        h, w = shape
        gx, gy = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
        dip = (gy - 0.5) * np.pi
        with np.errstate(divide='ignore', invalid='ignore'):
            rng = np.where(dip > MIN_DIP_RAD, CAMERA_HEIGHT_M / np.tan(dip), np.inf)
        az = (gx - 0.5) * 2 * np.pi
        with np.errstate(invalid='ignore'):
            _GROUND[shape] = (rng * np.sin(az), rng * np.cos(az))
    return _GROUND[shape]


def ground_cap_mask(x, y, radius_m=PIECE_RADIUS_M, shape=(GRID_H, GRID_W)):
    """Cells within radius_m of (x, y) on flat ground (closed form, image frame)."""
    e0, n0 = ground_xy(x, y)
    if math.isinf(e0):
        return np.ones(shape, bool)
    e, n = _ground_grid(shape)
    with np.errstate(invalid='ignore'):
        return np.hypot(e - e0, n - n0) <= radius_m


def cap_piece(piece, x, y):
    """The piece cut to PIECE_RADIUS_M around (x, y); the whole piece when the cut would empty it.
    Returns (piece, fallback), fallback True when the whole piece was kept."""
    out = piece & ground_cap_mask(x, y, shape=piece.shape)
    return (out, False) if out.any() or not piece.any() else (piece, True)


def clip_band(piece):
    out = np.zeros_like(piece)
    out[BAND_ROWS[0]:BAND_ROWS[1]] = piece[BAND_ROWS[0]:BAND_ROWS[1]]
    return out


def piece_point(piece):
    """The piece's centre (circular mean of cell centres in x, mean in y), snapped to the nearest
    piece cell centre when it falls off the piece."""
    h, w = piece.shape
    ys, xs = np.nonzero(piece)
    ang = (xs + 0.5) / w * 2 * math.pi
    x = wrap01(math.atan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * math.pi))
    y = (ys.mean() + 0.5) / h
    if piece[min(int(y * h), h - 1), int(x * w) % w]:
        return x, y
    r, c, _ = _nearest_pixel(piece, x, y)
    return (c + 0.5) / w, (r + 0.5) / h


def wrap01(x):
    """x folded into [0, 1), and still below 1 after rounding to FLOAT_DP places (so 0.9999999 -> 0.0).

        >>> wrap01(1.0), wrap01(-0.25), wrap01(0.9999999)
        (0.0, 0.75, 0.0)
    """
    x = x % 1.0
    return 0.0 if round(x, FLOAT_DP) >= 1.0 else x


def ignore_box(x, y, half=R_OPUS):
    """[x_left, x_right, y_top, y_bottom] around (x, y): half widths on both axes (so 2 * half in
    heights), x seam-wrapped (x_left > x_right wraps), y clamped to [0, 1]."""
    return [wrap01(x - half), wrap01(x + half), max(0.0, y - 2 * half), min(1.0, y + 2 * half)]


# --- one pano -------------------------------------------------------------------------------


def _entry(c, why, **extra):
    e = {'card_id': c['card_id'], 'kind': c['kind'], 'x': c['x'], 'y': c['y'], 'why': why,
         'verdict': c['verdict'], 'reason_category': c['reason_category']}
    if c.get('feature') not in (None, ''):
        e['feature'] = str(c['feature'])
    if c.get('conf') not in (None, ''):
        e['conf'] = float(c['conf'])
    e.update(extra)
    return e


def build_pano(pano_id, grid, projections, cards, dets=(), empty_ok=False, ratings=None):
    """Labels for one pano.

    Args:
        grid: the 512 x 1024 Vistas class grid.
        projections: every in-band inventory projection, dicts x, y, feature, card_id (None when
            the projection lost its card to the separation cap).
        cards: dicts card_id, kind (inv/det/vis), x, y, conf, feature, vistas_xw_002 (the frozen
            flag), verdict, reason_category.
        dets: the pano's crosswalk_s4 detections, [x, y, conf].
        empty_ok: the pano passed the hashed empty rule (no paint below the horizon).
        ratings: Jon's sheet A verdicts {card_id: verdict or None}, or None before he rates.

    Returns a PanoResult: the labels record (raw floats), the pieces image (0 nothing, 1..n
    positive piece n, 255 other paint), held {card_id: piece mask} for the cards held for review,
    and per-pano diagnostics. Raises ValueError on a frozen flag that does not reproduce, an inv
    card without its projection, or a det / vis card within MIN_SEP of a projection.
    """
    if grid.shape != (GRID_H, GRID_W):
        raise ValueError(f'{pano_id}: Vistas grid is {grid.shape}, not {(GRID_H, GRID_W)}')
    pm = paint_mask(grid)
    lab, _ = label_components(pm)
    projections = sorted(projections, key=lambda p: (p['x'], p['y'], str(p['feature'])))
    cards = sorted(cards, key=lambda c: c['card_id'])
    for c in cards:
        if c['kind'] not in KINDS:
            raise ValueError(f"{c['card_id']}: unknown card kind {c['kind']!r}; known: {KINDS}")
        if c['verdict'] not in VERDICTS or c['reason_category'] not in REASONS:
            raise ValueError(f"{c['card_id']}: unknown verdict / reason_category "
                             f"{c['verdict']!r} / {c['reason_category']!r}")
        got = paint_near(grid, c['x'], c['y'])
        if int(c['vistas_xw_002']) != got:
            raise ValueError(f"{c['card_id']}: frozen vistas_xw_002 = {c['vistas_xw_002']} but the grid "
                             f'gives {got}')
    proj_of = {}
    for i, p in enumerate(projections):
        if p.get('card_id'):
            proj_of[p['card_id']] = i
    for c in cards:
        if c['kind'] == 'inv':
            i = proj_of.get(c['card_id'])
            if i is None or wrap_dx(projections[i]['x'], c['x']) > 1e-9 or abs(projections[i]['y'] - c['y']) > 1e-9:
                raise ValueError(f"{c['card_id']}: inv card has no projection at its (x, y)")
        else:
            for p in projections:
                if prep_sep(c['x'], c['y'], p['x'], p['y']) <= MIN_SEP:
                    raise ValueError(f"{c['card_id']}: {c['kind']} card within {MIN_SEP} of the "
                                     f"projection of feature {p['feature']}")

    # pieces for carded projections with paint near them
    near = [near_components(lab, p['x'], p['y']) for p in projections]
    chosen = {}
    for c in cards:
        if c['kind'] == 'inv' and c['vistas_xw_002']:
            i = proj_of[c['card_id']]
            if not near[i]:
                raise ValueError(f"{c['card_id']}: flag 1 but no component in its disc")
            chosen[c['card_id']] = choose_largest(lab, near[i], projections[i]['x'], projections[i]['y'])
    pieces_of, no_piece_why, diag = {}, {}, Counter()
    for comp_label in sorted(set(chosen.values())):
        seeds = [j for j, nr in enumerate(near) if comp_label in nr]
        shares = split_component(lab == comp_label, [(projections[j]['x'], projections[j]['y']) for j in seeds])
        for cid, k in chosen.items():
            if k != comp_label:
                continue
            i = proj_of[cid]
            share = shares[seeds.index(i)]
            capped, fallback = cap_piece(share, projections[i]['x'], projections[i]['y'])
            piece = clip_band(capped)                              # the cap first, then the clip
            n_piece, n_share = int(piece.sum()), int(clip_band(share).sum())
            if 1 <= n_piece < MIN_PIECE_PX <= n_share:
                # The cap left a 1-15 cell in-band sliver: keep the whole band-clipped share, as
                # when the cap empties the piece (Jon's blind rating, 2026-12-16). A cap with no
                # in-band cell was not rated and still gives no piece.
                piece, n_piece = clip_band(share), n_share
                diag['cap_sliver_fallback_pieces'] += 1
            if n_piece >= MIN_PIECE_PX:
                pieces_of[cid] = piece
                if fallback:
                    diag['cap_fallback_pieces'] += 1
            elif int(clip_band(lab == comp_label).sum()) < MIN_PIECE_PX:
                no_piece_why[cid] = 'component_lt16'
            elif n_share < MIN_PIECE_PX:
                no_piece_why[cid] = 'share_lt16'
            else:
                no_piece_why[cid] = 'cap_out_of_band'              # the cap kept no in-band cell

    positives, negatives, ignores, cand, held = [], [], [], [], {}
    for c in cards:
        v, why = c['verdict'], None
        if c['kind'] == 'inv':
            if not c['vistas_xw_002']:
                why = 'vistas_blank_positive' if v == 'crosswalk' else 'inventory_unconfirmed'
                if paint_near(grid, c['x'], c['y'], R_OPUS):
                    diag['inv_paint_002_005'] += 1
            elif c['card_id'] not in pieces_of:
                why = 'paint_no_piece'
                diag['paint_no_piece_' + no_piece_why[c['card_id']]] += 1
            elif v in ('crosswalk', 'unsure'):
                positives.append(_entry(c, 'inventory_paint'))
            else:
                held[c['card_id']] = pieces_of[c['card_id']]
                r = (ratings or {}).get(c['card_id'])
                if r == 'crosswalk':
                    positives.append(_entry(c, 'jon_review'))
                else:
                    why = {'not_crosswalk': 'jon_not_crosswalk', 'cant_tell': 'jon_cant_tell'}.get(r, 'pending_review')
        elif v == 'crosswalk':
            why = 'crosswalk_no_inventory'
        elif v == 'unsure':
            why = 'unsure'
        elif c['reason_category'] in LANE_STOP:
            why = 'lane_or_stop'
        elif c['vistas_xw_002']:
            why = 'not_crosswalk_on_paint'
        else:
            cand.append(c)
        if why:
            ignores.append(_entry(c, why))

    # positive points and the pieces image
    pieces = np.where(pm, 255, 0).astype(np.uint8)
    pos_mask = np.zeros(pm.shape, bool)
    if len(positives) > 254:
        raise ValueError(f'{pano_id}: {len(positives)} positives do not fit a uint8 piece map')
    for n, e in enumerate(positives, start=1):
        piece = pieces_of[e['card_id']]
        e['x_card'], e['y_card'] = e['x'], e['y']
        e['x'], e['y'] = piece_point(piece)
        e['piece'], e['piece_px'] = n, int(piece.sum())
        pieces[piece] = n
        pos_mask |= piece
    pos_comps = set(int(k) for k in np.unique(lab[pos_mask]) if k)
    for e in ignores:
        if e['kind'] in ('det', 'vis'):
            e['on_positive_component'] = bool(pos_comps & set(near_components(lab, e['x'], e['y'])))

    # negatives and their demotions
    cand_ids = {c['card_id'] for c in cand}
    unresolved = [(c['x'], c['y']) for c in cards if c['card_id'] not in cand_ids] + \
                 [(p['x'], p['y']) for p in projections]
    demoted = {}                           # card_id -> (why, round)
    for c in cand:
        disc = trainer_disc(c['x'], c['y'])
        if any(dist_w(c['x'], c['y'], e['x'], e['y']) <= R_OPUS + DEMOTE_EPS for e in positives) or \
                (disc & pos_mask).any():
            demoted[c['card_id']] = ('negative_near_positive', 0)
        elif any(dist_w(c['x'], c['y'], x, y) <= R_OPUS + DEMOTE_EPS for x, y in unresolved):
            demoted[c['card_id']] = ('negative_near_unresolved', 0)
        elif (disc & pm).any():
            demoted[c['card_id']] = ('negative_disc_on_paint', 0)
    # Strict demotion 2 (Jon, 2026-12-16): a demoted candidate is a card that is not a negative, so it
    # demotes the candidates within R_OPUS of it in turn. Each round tests every remaining candidate
    # against the set demoted before the round, so the order of cards never matters; the set of
    # negatives only shrinks, so the rounds reach the one fixpoint.
    rnd = 0
    while True:
        rnd += 1
        gone = [c for c in cand if c['card_id'] in demoted]
        new = [c for c in cand if c['card_id'] not in demoted
               and any(dist_w(c['x'], c['y'], d['x'], d['y']) <= R_OPUS + DEMOTE_EPS for d in gone)]
        if not new:
            break
        for c in new:
            demoted[c['card_id']] = ('negative_near_unresolved', rnd)
    for c in cand:
        if c['card_id'] in demoted:
            why, r = demoted[c['card_id']]
            ignores.append(_entry(c, why, **({'demotion_round': r} if r else {})))
        else:
            negatives.append(_entry(c, 'opus_not_crosswalk'))
    for e in ignores:
        if e['kind'] in ('det', 'vis') and 'on_positive_component' not in e:
            e['on_positive_component'] = bool(pos_comps & set(near_components(lab, e['x'], e['y'])))
    ignores.sort(key=lambda e: e['card_id'])
    for p in projections:
        if not p.get('card_id'):
            ignores.append({'feature': str(p['feature']), 'kind': 'proj', 'x': p['x'], 'y': p['y'],
                            'why': 'uncarded_projection'})

    # supervision
    has_xw = any(c['verdict'] == 'crosswalk' for c in cards)
    if empty_ok and not has_xw and not projections:
        supervision = 'empty'
        carded = {(c['x'], c['y']) for c in cards if c['kind'] == 'det'}
        for x, y, conf in dets:
            if GATE <= y <= RIG and conf >= SEND_CONF and (x, y) not in carded:
                ignores.append({'kind': 'det_uncarded', 'x': x, 'y': y, 'conf': conf, 'why': 'uncarded_detection'})
        for e in ignores:
            if e['why'] in BOXED_WHYS:
                e['box'] = ignore_box(e['x'], e['y'])
            else:
                diag['empty_unboxed_ignores'] += 1
        ignores.insert(0, {'kind': 'band', 'why': 'far_band', 'box': list(FAR_BAND_BOX)})
    else:
        if empty_ok:
            diag['empty_ok_demoted'] += 1
        supervision = 'sparse' if positives or negatives else 'none'
    record = {'pano_id': pano_id, 'supervision': supervision, 'positives': positives,
              'negatives': negatives, 'ignores': ignores}
    return PanoResult(record, pieces, held, diag)


# --- exports --------------------------------------------------------------------------------


def rounded(obj, dp=FLOAT_DP):
    """Floats rounded to dp places, recursively."""
    if isinstance(obj, float):
        return round(obj, dp)
    if isinstance(obj, dict):
        return {k: rounded(v, dp) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, dp) for v in obj]
    return obj


def _px_dist(x1, y1, x2, y2):
    return math.hypot(wrap_dx(x1, x2) * GRID_W, (y1 - y2) * GRID_H)


def rampnet_json(rec, pano, area):
    """The RampNet#274 pano JSON for a labels record (sparse -> 'sparse', empty -> 'dense_ignore').

    Positives go to curb_ramp_points_normalized, negatives to supervision.negative_points. In a
    sparse pano only the ignores within IGNORE_POINT_PX of a positive point are listed (nothing else
    trains there), minus det / vis cards on a positive's component; in an empty pano the ignores
    are its boxes. Raises ValueError on a negative within the trainer's NEGATIVE_MIN_DIST of a
    positive, and on a record that trains nothing.
    """
    rec = rounded(rec)
    pos = [[e['x'], e['y']] for e in rec['positives']]
    neg = [[e['x'], e['y']] for e in rec['negatives']]
    for nx, ny in neg:
        for px, py in pos:
            if dist_w(nx, ny, px, py) < R_OPUS:
                raise ValueError(f"{rec['pano_id']}: negative ({nx}, {ny}) within {R_OPUS} of positive ({px}, {py})")
    sup = {'city': area, 'label_type': CROSSWALK,
           'sources': ['mly_harvest:' + e['why'] for e in rec['positives']],
           'point_ids': ['mlyh:' + e['card_id'] for e in rec['positives']]}
    if rec['supervision'] == 'sparse':
        sup['mode'] = 'sparse'
        sup['ignore_points'] = [[e['x'], e['y']] for e in rec['ignores']
                                if 'box' not in e and not e.get('on_positive_component')
                                and any(_px_dist(e['x'], e['y'], px, py) <= IGNORE_POINT_PX for px, py in pos)]
    elif rec['supervision'] == 'empty':
        if pos:
            raise ValueError(f"{rec['pano_id']}: an empty pano with positives")
        sup['mode'] = 'dense_ignore'
        sup['ignore_boxes'] = [e['box'] for e in rec['ignores'] if 'box' in e]
    else:
        raise ValueError(f"{rec['pano_id']}: supervision {rec['supervision']!r} exports nothing")
    if neg:
        sup['negative_points'] = neg
        sup['negative_ids'] = ['mlyh:' + e['card_id'] for e in rec['negatives']]
    return {'pano_id': rec['pano_id'], 'curb_ramp_points_normalized': pos,
            'pano_coord': [pano['lat'], pano['lng']], 'capture_date': pano.get('capture_date'),
            'supervision': sup}


def items_row(rec, area, path):
    """One row in the DINOv3 pilot's items schema."""
    rec = rounded(rec)
    role = ('harvest_pos' if rec['positives'] else
            'harvest_empty' if rec['supervision'] == 'empty' else 'harvest_neg')
    return {'key': 'mlyh:' + rec['pano_id'], 'city': area, 'country': 'US', 'role': role, 'path': path,
            'pos': [[e['x'], e['y']] for e in rec['positives']],
            'pos_ids': ['mlyh:' + e['card_id'] for e in rec['positives']],
            'n_merged': [1] * len(rec['positives']),
            'neg': [[e['x'], e['y']] for e in rec['negatives']],
            'neg_ids': ['mlyh:' + e['card_id'] for e in rec['negatives']],
            'source': 'mly_harvest'}


# --- inputs ---------------------------------------------------------------------------------


def check_not_sealed_path(path):
    """Refuse any path with a component named `sealed` (the sealed split's directory). The id list
    selection/sealed_ids.txt passes: it is the one sealed artefact this builder reads."""
    if 'sealed' in Path(path).parts:
        raise SystemExit(f'refusing a path inside a sealed directory: {path}')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def piece_hash(mask):
    """12 hex characters of sha256 over a piece mask's bits and shape: the same for the mask in
    memory and the mask read back from held/<card>.png, whatever the PNG encoder."""
    m = np.asarray(mask, bool)
    return hashlib.sha256(np.packbits(m).tobytes() + repr(m.shape).encode()).hexdigest()[:12]


def sheet_a_id(card_id, phash):
    """Sheet A's card id: the card id and its piece hash, so the export's items hash (and each
    verdict's key) binds a rating to the exact piece that was shown."""
    return f'{card_id}.{phash}'


def parse_rating_verdicts(path):
    """A sheet A export's verdicts {card_id: verdict or None}, values checked. The binding to the
    held pieces is checked by load_ratings once the build knows them."""
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    verdicts = d.get('verdicts')
    if not isinstance(verdicts, dict):
        raise SystemExit(f'{path}: no verdicts object')
    out = {}
    for sid, v in verdicts.items():
        if v is not None and v not in RATING_VERDICTS:
            raise SystemExit(f'{path}: unknown verdict {v!r} for {sid}; known: {RATING_VERDICTS}')
        out[str(sid).rsplit('.', 1)[0]] = v
    return d, out


def load_ratings(path, held):
    """Jon's sheet A export, checked against this build's held pieces ({card_id: piece_hash}): its
    sheet slug, its items hash (the review-sheet module's items_sha of the sheet ids, which carry
    the piece hashes), every rated id a held card with the same piece, every verdict known.
    Returns {card_id: verdict or None}."""
    d, _ = parse_rating_verdicts(path)
    ids = {sheet_a_id(c, h) for c, h in held.items()}
    if d.get('sheet') != SHEET_A:
        raise SystemExit(f"{path}: sheet {d.get('sheet')!r}, not {SHEET_A}")
    if d.get('items_sha256_16') != review_sheet.items_sha(ids):
        raise SystemExit(f'{path}: items_sha256_16 does not match the {len(held)} held pieces of this build '
                         '(a held card or its piece differs from the build the sheet was made from)')
    extra = sorted(set(d['verdicts']) - ids)
    if extra:
        raise SystemExit(f'{path}: {len(extra)} rated ids are not held pieces of this build, e.g. {extra[0]}')
    return {sid.rsplit('.', 1)[0]: v for sid, v in d['verdicts'].items()}


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_inventory(path):
    """[(lat, lng, feature id)] of the centroids, as prep_opus read them."""
    from shapely.geometry import shape
    pts = []
    for f in json.loads(Path(path).read_text(encoding='utf-8'))['features']:
        if f.get('geometry'):
            c = shape(f['geometry']).centroid
            pts.append((c.y, c.x, str(f.get('id') or (f.get('properties') or {}).get('OBJECTID'))))
    return pts


def project_inventory(pano, pts):
    """Every inventory centroid within INV_RADIUS_M projected into the pano (flat, 2.6 m, pose not
    applied) and kept in the band: prep_opus's projection, recomputed."""
    if not pts:
        return []
    arr = np.array([(la, lo) for la, lo, _ in pts])
    dlat = (arr[:, 0] - pano['lat']) * 111320.0
    dlon = (arr[:, 1] - pano['lng']) * 111320.0 * math.cos(math.radians(pano['lat']))
    pose = geo.pano_pose(pano)
    out = []
    for k in np.nonzero(dlat ** 2 + dlon ** 2 <= INV_RADIUS_M ** 2)[0]:
        q = geo.ground_point_to_pano(pose, float(arr[k, 0]), float(arr[k, 1]))
        if q is None or not (GATE <= q.y_norm <= RIG):
            continue
        out.append({'x': q.x_norm % 1.0, 'y': q.y_norm, 'feature': pts[k][2], 'card_id': None})
    return out


def match_projections(pid, projs, inv_cards):
    """Attach each inv card to its recomputed projection (same feature, same x and y)."""
    for c in inv_cards:
        hit = [p for p in projs if p['card_id'] is None and p['feature'] == str(c['feature'])
               and wrap_dx(p['x'], c['x']) <= 1e-9 and abs(p['y'] - c['y']) <= 1e-9]
        if not hit:
            raise SystemExit(f"pano {pid}: inv card {c['card_id']} has no recomputed projection at its (x, y)")
        hit[0]['card_id'] = c['card_id']
    return projs


def resolve_inputs(a):
    root = Path(a.root) if a.root else None
    paths = {}
    for k, rel in LAYOUT.items():
        v = getattr(a, k)
        if v is None:
            if root is None:
                raise SystemExit(f'--{k.replace("_", "-")} or --root is required')
            v = root / rel
        paths[k] = Path(v)
    for p in list(paths.values()) + [Path(a.out)] + ([Path(a.ratings)] if a.ratings else []):
        check_not_sealed_path(p)
    return paths


def _rig_make_model(rig):
    return '|'.join(str(rig).split('|')[:2])


# --- build ----------------------------------------------------------------------------------


CODE_FILES = ('scripts/harvest_labels.py', 'geo.py', 'detectors/__init__.py', 'detectors/registry.py',
              'scripts/review_sheet.py')


def _code_hashes():
    """sha256 of every repo file whose code decides the output: the builder, geo (projections),
    detectors (the band, the send threshold) and review_sheet (the ratings hash). Recorded even
    outside a git checkout, where the commit is None."""
    return {f: sha256_file(REPO / f) for f in CODE_FILES}


def _repo_state():
    try:
        commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', *CODE_FILES],
                               capture_output=True, text=True, check=True).stdout.strip()
        return {'commit': commit, 'code_modified': bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'code_modified': None}


def _versions():
    import scipy
    import shapely
    import PIL
    return {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'pillow': PIL.__version__, 'shapely': shapely.__version__}


TRAINER_FUNCS = ('_point_list', 'supervision_mode', 'supervision_ignore_boxes', 'supervision_negative_points')
TRAINER_NAMES = ('SUPERVISION_MODES', 'NEGATIVE_MIN_DIST')


def load_trainer_validators(train_py):
    """The pinned train.py's own supervision validators, as source lifted out of the file with ast.

    train.py cannot be imported: it parses sys.argv at module level and needs torch. These
    functions are pure (math only), so running their exact source is the same check the trainer
    makes when it reads a pano JSON. Raises SystemExit if any is missing."""
    import ast
    src = Path(train_py).read_text(encoding='utf-8')
    keep = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in TRAINER_FUNCS:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(getattr(t, 'id', None) in TRAINER_NAMES for t in node.targets):
            keep.append(node)
    found = {getattr(n, 'name', None) or n.targets[0].id for n in keep}
    missing = sorted(set(TRAINER_FUNCS + TRAINER_NAMES) - found)
    if missing:
        raise SystemExit(f'trainer gate: {train_py} has no {missing}')
    ns = {'math': math}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(train_py), 'exec'), ns)  # noqa: S102
    return types.SimpleNamespace(**{k: ns[k] for k in TRAINER_FUNCS + TRAINER_NAMES})


def trainer_gate(train_py, rampnet_dir):
    """Run the pinned trainer's own validators over every exported JSON; any error stops the build."""
    mod = load_trainer_validators(train_py)
    n = Counter()
    for p in sorted(Path(rampnet_dir).glob('*.json')):
        data = json.loads(p.read_text(encoding='utf-8'))
        pts = [tuple(q) for q in data.get('curb_ramp_points_normalized', [])]
        try:
            mode, _ = mod.supervision_mode(data, pts)
            if mode == 'dense_ignore':
                mod.supervision_ignore_boxes(data)
            if (data.get('supervision') or {}).get('negative_points'):
                mod.supervision_negative_points(data, pts)
        except Exception as e:  # noqa: BLE001 -- any trainer complaint is a stop
            raise SystemExit(f'trainer gate: {p.name}: {e}') from e
        n[mode] += 1
    return {'train_py_sha256': sha256_file(train_py), 'checked': dict(sorted(n.items()))}


def build(a, out):
    """Build everything into `out` (which must not exist). Returns the manifest."""
    paths = resolve_inputs(a)
    inputs = {}
    for k in ('cards', 'panos', 'opus_results', 'records', 'dets_s4', 'sealed_ids', 'plan'):
        inputs[k] = {'path': str(paths[k]), 'sha256': sha256_file(paths[k]), 'bytes': paths[k].stat().st_size}
    if a.ratings:
        inputs['ratings'] = {'path': str(a.ratings), 'sha256': sha256_file(a.ratings),
                             'bytes': Path(a.ratings).stat().st_size}

    recs = sorted(read_jsonl(paths['records']), key=lambda r: r['pano_id'])
    sealed = set(paths['sealed_ids'].read_text(encoding='utf-8').split())
    for r in recs:
        if r.get('split') != 'train':
            raise SystemExit(f"record {r['pano_id']} has split {r.get('split')!r}, not train")
    hit = sorted({r['pano_id'] for r in recs} & sealed)
    if hit:
        raise SystemExit(f'{len(hit)} training records are in the sealed id list')
    if len({r['pano_id'] for r in recs}) != len(recs):
        raise SystemExit('duplicate pano_id in records')
    with open(paths['panos'], newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    panos = {row['pano_id']: row for row in rows}
    if len(panos) != len(rows):
        raise SystemExit('duplicate pano_id in panos.csv')
    if set(panos) != {r['pano_id'] for r in recs}:
        raise SystemExit('panos.csv and records.jsonl list different panos')
    with open(paths['cards'], newline='', encoding='utf-8') as f:
        cards = list(csv.DictReader(f))
    results = {}
    for r in read_jsonl(paths['opus_results']):
        if r['id'] in results:
            raise SystemExit(f"duplicate Opus result for {r['id']}")
        if r.get('type') != 'succeeded':
            raise SystemExit(f"Opus result for {r['id']} is {r.get('type')!r}, not succeeded")
        if r.get('verdict') not in VERDICTS:
            raise SystemExit(f"unknown Opus verdict {r.get('verdict')!r} for {r['id']}")
        if r.get('reason_category') not in REASONS:
            raise SystemExit(f"unknown Opus reason_category {r.get('reason_category')!r} for {r['id']}")
        results[r['id']] = r
    card_ids = [c['card_id'] for c in cards]
    if len(set(card_ids)) != len(card_ids):
        raise SystemExit('duplicate card_id in cards.csv')
    for cid in card_ids:
        if cid not in results:
            raise SystemExit(f'{cid}: no Opus result')
    if set(results) - set(card_ids):
        raise SystemExit(f'{len(set(results) - set(card_ids))} Opus results have no card')
    by_pano = defaultdict(list)
    for c in cards:
        if c['pano_id'] not in panos:
            raise SystemExit(f"{c['card_id']}: pano not in the training records")
        r = results[c['card_id']]
        by_pano[c['pano_id']].append({
            'card_id': c['card_id'], 'kind': c['kind'], 'x': float(c['x']), 'y': float(c['y']),
            'conf': float(c['conf']) if c['conf'] not in ('', None) else '', 'feature': c['feature'],
            'vistas_xw_002': int(c['vistas_xw_002']), 'verdict': r['verdict'],
            'reason_category': r['reason_category'], 'rig': c['rig'], 'seq': c['seq']})
    det_rows = read_jsonl(paths['dets_s4'])
    dets = {d['pano_id']: d['detections'] for d in det_rows}
    if len(dets) != len(det_rows) or set(dets) != set(panos):
        raise SystemExit('dets_s4.jsonl must list every training pano exactly once')
    inventory = {}
    for area in sorted({r['area'] for r in recs}):
        p = paths['vectors_dir'] / area / 'inventory.geojson'
        if p.exists():
            inputs[f'inventory:{area}'] = {'path': str(p), 'sha256': sha256_file(p), 'bytes': p.stat().st_size}
            inventory[area] = load_inventory(p)
        else:
            inventory[area] = []
    ratings = parse_rating_verdicts(a.ratings)[1] if a.ratings else None
    expect = dict(a.expect_sha256 or [])
    names = [k for k, _ in a.expect_sha256 or []]
    if len(names) != len(expect):
        raise SystemExit(f'--expect-sha256 names {sorted({k for k in names if names.count(k) > 1})} more than once')

    def check_expected(names):
        for k in names:
            if k in expect and inputs[k]['sha256'] != expect[k]:
                raise SystemExit(f"input {k} hashes to {inputs[k]['sha256']}, expected {expect[k]}")

    unknown = sorted(set(expect) - set(inputs) - {'vistas'})
    if unknown:
        raise SystemExit(f'--expect-sha256 names {unknown}, not inputs: {sorted(inputs) + ["vistas"]}')
    check_expected(sorted(inputs))
    if a.limit is not None:
        if a.limit < 1:
            raise SystemExit('--limit must be at least 1')
        recs = recs[:a.limit]

    out.mkdir(parents=True)
    for d in ('pieces', 'rampnet', 'held'):
        (out / d).mkdir()
    counts = defaultdict(Counter)
    vistas_sums, held_ids, items, next_rows, held_hash = [], [], [], [], {}
    neg_seq = Counter()
    n_proj_total = 0
    with open(out / 'labels.jsonl', 'w', encoding='utf-8', newline='\n') as lf:
        for r in recs:
            pid, pano = r['pano_id'], r['pano']
            vp = paths['vistas_dir'] / f'{pid}.png'
            if not vp.exists():
                raise SystemExit(f'pano {pid}: no Vistas grid')
            vistas_sums.append(f'{sha256_file(vp)}  {pid}.png')
            grid = np.array(Image.open(vp))
            pcards = by_pano.get(pid, [])
            projs = project_inventory(pano, inventory[r['area']])
            n_proj_total += len(projs)
            if len(projs) != int(panos[pid]['n_inv_proj']):
                raise SystemExit(f"pano {pid}: {len(projs)} recomputed projections, panos.csv has "
                                 f"{panos[pid]['n_inv_proj']}")
            match_projections(pid, projs, [c for c in pcards if c['kind'] == 'inv'])
            try:
                res = build_pano(pid, grid, projs, pcards, dets=dets.get(pid, []),
                                 empty_ok=panos[pid]['empty_ok'] == '1', ratings=ratings)
            except ValueError as e:
                raise SystemExit(f'pano {pid}: {e}') from e
            rec = dict(res.record, area=r['area'], stratum=r['stratum'], empty_ok=panos[pid]['empty_ok'] == '1')
            lf.write(json.dumps(rounded(rec), sort_keys=True) + '\n')
            meta = {c['card_id']: c for c in pcards}
            for cid, mask in sorted(res.held.items()):
                held_ids.append(cid)
                held_hash[cid] = piece_hash(mask)
                Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(out / 'held' / f'{cid}.png')
            counts['supervision'][rec['supervision']] += 1
            for k, v in res.diag.items():
                counts['diagnostics'][k] += v
            for e in rec['positives']:
                counts['outcomes'][f"{e['kind']}|positive|{e['why']}"] += 1
            for e in rec['negatives']:
                counts['outcomes'][f"{e['kind']}|negative|{e['why']}"] += 1
                counts['negatives_by_reason'][e['reason_category']] += 1
                counts['negatives_by_rig'][_rig_make_model(meta[e['card_id']]['rig'])] += 1
                neg_seq[meta[e['card_id']]['seq']] += 1
            for e in rec['ignores']:
                counts['outcomes'][f"{e['kind']}|ignore|{e['why']}"] += 1
                if e['why'] in NEXT_STAGE_WHYS:
                    next_rows.append({'card_id': e['card_id'], 'pano_id': pid, 'kind': e['kind'],
                                      'x': round(e['x'], FLOAT_DP), 'y': round(e['y'], FLOAT_DP), 'why': e['why'],
                                      'verdict': e['verdict'], 'reason_category': e['reason_category'],
                                      'feature': e.get('feature', ''),
                                      'on_positive_component': int(bool(e.get('on_positive_component'))),
                                      'area': r['area'], 'seq': meta[e['card_id']]['seq']})
            for c in pcards:
                counts['cards_by_kind_verdict_flag'][f"{c['kind']}|{c['verdict']}|{c['vistas_xw_002']}"] += 1
            if rec['supervision'] == 'none':
                continue
            if rec['positives']:
                counts['totals']['panos_with_positive'] += 1
            Image.fromarray(res.pieces).save(out / 'pieces' / f'{pid}.png')
            js = rampnet_json(res.record, pano, r['area'])
            (out / 'rampnet' / f'{pid}.json').write_text(json.dumps(js, sort_keys=True) + '\n', encoding='utf-8')
            store = paths['store_dir'] / pid[:2] / f'{pid}.jpg'
            items.append(items_row(res.record, r['area'], str(store)))
            counts['totals']['positives'] += len(rec['positives'])
            counts['totals']['negatives'] += len(rec['negatives'])
    counts['totals']['projections'] = n_proj_total
    counts['totals']['held_for_review'] = len(held_ids)
    counts['held_pieces_sha256_16'] = review_sheet.items_sha(sheet_a_id(c, h) for c, h in held_hash.items())
    if ratings is not None:
        verdicts = load_ratings(a.ratings, held_hash)
        counts['ratings'] = Counter(str(verdicts.get(c)) for c in held_ids)
    counts['negative_sequences'] = {'sequences': len(neg_seq),
                                    'max_per_sequence': max(neg_seq.values(), default=0),
                                    'top5_per_sequence': sorted(neg_seq.values(), reverse=True)[:5]}
    if a.expect_projections is not None and n_proj_total != a.expect_projections:
        raise SystemExit(f'{n_proj_total} projections, expected {a.expect_projections}')

    with open(out / 'items_mlyh.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for it in items:
            f.write(json.dumps(it, sort_keys=True) + '\n')
    cols = ['card_id', 'pano_id', 'kind', 'x', 'y', 'why', 'verdict', 'reason_category', 'feature',
            'on_positive_component', 'area', 'seq']
    with open(out / 'next_stage_candidates.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(next_rows, key=lambda row: row['card_id']))
    (out / 'VISTAS_SHA256SUMS').write_text(''.join(s + '\n' for s in vistas_sums), encoding='utf-8')
    inputs['vistas'] = {'sha256': sha256_file(out / 'VISTAS_SHA256SUMS'), 'grids': len(vistas_sums),
                        'path': str(paths['vistas_dir'])}
    check_expected(['vistas'])
    gate = trainer_gate(a.trainer_py, out / 'rampnet') if a.trainer_py else None
    manifest = {
        'builder': {'sha256': sha256_file(Path(__file__)), 'code_sha256': _code_hashes(), **_repo_state()},
        'constants': CONSTANTS, 'inputs': dict(sorted(inputs.items())), 'limit': a.limit,
        'versions': _versions(), 'trainer_gate': gate,
        'counts': {k: (dict(sorted(v.items())) if isinstance(v, Counter) else v) for k, v in sorted(counts.items())},
    }
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file())
    (out / 'SHA256SUMS').write_text(''.join(f'{sha256_file(out / f)}  {f}\n' for f in files), encoding='utf-8')
    return manifest


def _expect(value):
    k, sep, v = value.partition('=')
    if not sep or len(v) != 64:
        raise argparse.ArgumentTypeError('--expect-sha256 takes name=<64 hex>')
    return k, v.lower()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', help='harvest root; the other inputs default to its layout')
    for k, rel in LAYOUT.items():
        ap.add_argument('--' + k.replace('_', '-'), help=f'default <root>/{rel}')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ratings', help="Jon's sheet A export (harvest_j2_244)")
    ap.add_argument('--trainer-py', help='RampNet stage_two/train.py to validate every exported JSON with')
    ap.add_argument('--expect-sha256', action='append', type=_expect, metavar='NAME=HASH')
    ap.add_argument('--expect-projections', type=int, help='refuse unless the projection total is this')
    ap.add_argument('--limit', type=int, help='first N panos by id only (smoke run)')
    ap.add_argument('--check', action='store_true', help='rebuild and compare with --out instead of writing it')
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    if a.check:
        if not (out / 'SHA256SUMS').exists():
            raise SystemExit(f'--check: {out} has no SHA256SUMS')
        tmp = Path(tempfile.mkdtemp(prefix='harvest_check_', dir=out.parent))
        try:
            build(a, tmp / 'out')
            want, got = (out / 'SHA256SUMS').read_text(), (tmp / 'out' / 'SHA256SUMS').read_text()
            if want != got:
                diff = sorted(set(want.splitlines()) ^ set(got.splitlines()))
                raise SystemExit(f'--check: rebuild differs in {len(diff)} lines, e.g. {diff[:3]}')
            listed = set()
            for line in want.splitlines():
                h, f = line.split('  ', 1)
                listed.add(f)
                if not (out / f).is_file() or sha256_file(out / f) != h:
                    raise SystemExit(f'--check: {f} no longer matches SHA256SUMS')
            present = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()} - {'SHA256SUMS'}
            if present != listed:
                raise SystemExit(f'--check: files not in SHA256SUMS: {sorted(present - listed)[:3]}')
        finally:
            shutil.rmtree(tmp)
        print(f'--check: {out} reproduces')
        return
    if out.exists():
        raise SystemExit(f'{out} exists; pick a new --out (builds are never overwritten)')
    tmp = out.with_name(out.name + '.partial')
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        manifest = build(a, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tmp.rename(out)
    print(json.dumps(manifest['counts'].get('supervision'), sort_keys=True))
    print(json.dumps(manifest['counts'].get('totals'), sort_keys=True))


if __name__ == '__main__':
    main()
