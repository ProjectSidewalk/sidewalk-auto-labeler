"""Do a contributor's detections land too far ahead of, or behind, where the crossings are? A report, not a gate.

`position_check.py` measures distance ACROSS the street, and `gps_lag.py` needs an image-derived heading and
turns. Neither sees a position that is off ALONG the street by a fixed distance, and Panoramax has no second
fix for either to compare. This check uses OSM's `highway=crossing` nodes as the reference: a node is mid-street
and its ramps are at the two ends, so only the along-street coordinate votes, and a contributor's best shift is
the one at which most detections line up with a crossing on the street being driven.

    offset > 0: labels land too far AHEAD in the direction of travel (the fix leads the camera)
    offset < 0: they trail it

One row per contributor and camera, on the SUBMITTED position, with one of three verdicts:
  fine         the interval is inside +-LIMIT_M, for all panos and for the faster ones
  hold         the interval is wholly past LIMIT_M on one side: a person should look before this is sent
  cannot_tell  `reason` says why. It is NOT a clean bill. It covers too few crossings, a best fit at the end of
               the search, a peak no higher than chance (below), and an interval too wide for either answer.

What keeps `hold` honest:
- SHIFTED CROSSINGS. Every crossing is moved along its own street by its own random 35 to 90 m, N_NULL times. The
  real peak must beat every one of them.
- MANY CONTRIBUTORS. The interval level is Bonferroni-corrected over the readings taken in the run.
- A delay grows with speed and can average out over slow and fast panos, so panos at FAST_MPS or more are read again.
- A shift of the map itself changes sign with the direction of travel; the four directions are read and a
  sign flip past the limit is `cannot_tell`.

- ODD DRIVES. The fit finds what most detections agree on, so a bad minority can hide behind a good majority. Drives
  that line up clearly better past the limit on their own turn `fine` into `cannot_tell`. Short drives cannot be
  read alone, so `fine` is about the contributor, never about each drive.

It cannot say WHY the offset is there (a pattern with speed can be two rigs, not a delay), and a systematic error shared by the detector and every rig would not show.
GSV is not covered (no sequence or capture time). Mapillary's raw fix is reported beside the submitted position.
numpy only. `python crossing_offset.py runs/<name>`; docs/crossing-offset.md has the validation.
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import geo  # noqa: E402
import position_check  # noqa: E402

RULE = 'crossing-offset-v1 (report only)'
OVERPASS = 'https://overpass-api.de/api/interpreter'
USER_AGENT = 'sidewalk-auto-labeler crossing_offset'
RETRY_S = (30, 60, 120, 240)   # one host, no mirror hopping

CONFIDENCE = 0.55              # firm detections only: this is a measurement, not a labeling tier
DIP_DEG = (9.0, 49.0)          # nearer is the vehicle, farther is too uncertain in range
HEIGHTS_M = np.round(np.arange(1.2, 5.41, 0.2), 1)     # fitted with the offset: a wrong height is not an offset
SEARCH_M = 30.0
STEP_M = 0.5
OFFSETS_M = np.arange(-SEARCH_M, SEARCH_M + 0.01, STEP_M)
SIGMA_M = 2.0
SIDE_M = 12.0                  # a detection this far to the side of a crossing node still belongs to it
PARALLEL_COS = math.cos(math.radians(25))   # the crossed street must be the one being driven
MATCH_M = 3.0
LIMIT_M = 3.0
EDGE_M = 3.0                   # a fit or interval this close to the end of the search is no answer
MIN_CROSSINGS = 20
MIN_DETECTIONS = 40
FAST_MPS = 5.0
N_NULL = 19
NULL_SHIFT_M = (35.0, 90.0)
BOOT_PER_READING = 1000        # keeps 25 draws in each corrected tail
MIN_DRIVES = 5                 # below this, resample 200 m blocks instead of drives; fewer units is no answer
BLOCK_M = 200
ODD_CROSSINGS = 10             # a drive read alone: this many crossings, and this much better than at the
ODD_GAIN = 1.25                # contributor's offset; `fine` needs such drives to hold under ODD_SHARE
ODD_SHARE = 0.10
_BIN = 0.25
_EDGES = np.arange(-SEARCH_M - 8, SEARCH_M + 8 + _BIN / 2, _BIN)
_KERNEL = np.exp(-(OFFSETS_M[:, None] - (_EDGES[1:] + _EDGES[:-1])[None] / 2) ** 2 / (2 * SIGMA_M ** 2))


# --------------------------------------------------------------------------- inputs
def capture_time(pano):
    """Seconds, or None. Mapillary: captured_at (ms). Panoramax: datetime (ISO)."""
    meta = pano.get('source_metadata')
    meta = meta if isinstance(meta, dict) else {}
    try:
        if pano.get('source') == 'mapillary':
            return float(meta['captured_at']) / 1000
        if pano.get('source') == 'panoramax':
            stamp = datetime.fromisoformat(str(meta['datetime']).replace('Z', '+00:00'))
            return (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).timestamp()
    except (KeyError, TypeError, ValueError):
        pass
    return None


def contributor(pano):
    creator = (pano.get('source_metadata') or {}).get('creator')
    return str((creator.get('username') if isinstance(creator, dict) else None) or pano.get('copyright') or '?')


def travel(t, xy, when, half_s=2.0, min_move_m=3.0, max_gap_s=8.0):
    """(unit direction of travel, speed) at each `when` on one sequence's track; NaN where it is unknown."""
    times, inverse = np.unique(t, return_inverse=True)
    out, speed = np.full((len(when), 2), np.nan), np.full(len(when), np.nan)
    if len(times) < 3:
        return out, speed
    n = np.bincount(inverse)
    track = [np.bincount(inverse, xy[:, c]) / n for c in (0, 1)]
    a, b = np.clip(when - half_s, times[0], times[-1]), np.clip(when + half_s, times[0], times[-1])
    d = np.column_stack([np.interp(b, times, c) - np.interp(a, times, c) for c in track])
    moved = np.hypot(d[:, 0], d[:, 1])
    i = np.clip(np.searchsorted(times, when), 1, len(times) - 1)
    ok = (moved >= min_move_m) & (times[i] - times[i - 1] <= max_gap_s) & (b - a >= 1.9)
    out[ok], speed[ok] = d[ok] / moved[ok, None], moved[ok] / (b - a)[ok]
    return out, speed


def frame_of(records):
    lats, lngs = [r['pano']['lat'] for r in records], [r['pano']['lng'] for r in records]
    return geo.LocalFrame(sum(lats) / len(lats), sum(lngs) / len(lngs))


def load_tracks(records, frame):
    """Everything the fit needs, as arrays: one entry per detection on a pano moving straight."""
    cols = defaultdict(list)
    for r in records:
        p = r['pano']
        t = capture_time(p)
        if t is None or not p.get('sequence_id') or p.get('camera_heading') is None:
            continue
        where = position_check.pano_positions(p)
        cols['xy'].append(frame.to_enu(p['lat'], p['lng']))
        cols['raw'].append(frame.to_enu(*where['raw']) if where.get('raw') else (np.nan, np.nan))
        cols['t'].append(t)
        cols['seq'].append(str(p['sequence_id']))
        cols['heading'].append(float(p['camera_heading']))
        cols['who'].append((contributor(p), f"{p.get('camera_make') or '?'} {p.get('camera_model') or '?'}"))
        cols['det'].append([(d['x_normalized'], d['y_normalized']) for d in r['detections'] if d['confidence'] >= CONFIDENCE])
    if not cols['t']:
        return None
    xy, raw, t = np.array(cols['xy'], float), np.array(cols['raw'], float), np.array(cols['t'], float)
    heading, seq = np.array(cols['heading'], float), np.array(cols['seq'])
    # travel is read on the raw fix where there is one: it does not jump between reconstructions
    base = np.where(np.isfinite(raw), raw, xy)
    direction, speed, straight = np.full((len(t), 2), np.nan), np.full(len(t), np.nan), np.zeros(len(t), bool)
    for s in np.unique(seq):
        ix = np.flatnonzero(seq == s)
        direction[ix], speed[ix] = travel(t[ix], base[ix], t[ix])
        before, after = (travel(t[ix], base[ix], t[ix] + k)[0] for k in (-2.5, 2.5))
        straight[ix] = (before * after).sum(axis=1) >= math.cos(math.radians(15))
    return assemble(cols['who'], seq, xy, raw, heading, direction, speed, straight, cols['det'])


def assemble(who, seq, xy, raw, heading, direction, speed, straight, detections):
    own = np.array([i for i, ds in enumerate(detections) for _ in ds], int)
    points = np.array([d for ds in detections for d in ds], float).reshape(-1, 2)
    dip = (points[:, 1] - 0.5) * 180
    use = straight[own] & np.isfinite(direction[own]).all(axis=1) & (dip > DIP_DEG[0]) & (dip < DIP_DEG[1])
    own, points, dip = own[use], points[use], dip[use]
    bearing = np.radians(heading[own] + (points[:, 0] - 0.5) * 360)
    u = direction[own]
    turn = bearing - np.arctan2(u[:, 0], u[:, 1])
    return {'who': who, 'panos': len(seq), 'own': own, 'u': u, 'speed': speed[own], 'seq': np.asarray(seq)[own],
            'xy': xy[own], 'raw': raw[own], 'ahead': np.cos(turn), 'right': np.sin(turn), 'cot': 1 / np.tan(np.radians(dip))}


# --------------------------------------------------------------------------- crossings
def crossing_query(bbox, pad_deg=0.003):
    lng0, lat0, lng1, lat1 = bbox
    box = f'({lat0 - pad_deg},{lng0 - pad_deg},{lat1 + pad_deg},{lng1 + pad_deg})'
    return (f'[out:json][timeout:240];way["highway"~"{position_check.STREET_HIGHWAY_RE}"]{box}->.s;.s out geom;'
            f'node(w.s)["highway"="crossing"];out body;')


def fetch_crossings(bbox, sleep=time.sleep):
    """One Overpass answer, complete or nothing. Backs off from 30 s on any failure."""
    request = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({'data': crossing_query(bbox)}).encode(),
                                     headers={'User-Agent': USER_AGENT})
    problem = None
    for wait in RETRY_S + (None,):
        try:
            with urllib.request.urlopen(request, timeout=300) as resp:
                payload = json.loads(resp.read().decode('utf-8'))
            problem = position_check.validate_osm_payload(payload)
            if problem is None:
                return payload
        except (urllib.error.URLError, OSError, ValueError) as exc:
            problem = str(exc)
        if wait is not None:
            print(f'-> Overpass: {problem}; waiting {wait} s')
            sleep(wait)
    raise RuntimeError(f'Overpass query for crossings failed: {problem}')


def load_or_fetch_crossings(run_dir, area, osm_path=None):
    path = Path(osm_path) if osm_path else Path(run_dir) / 'osm_crossings.json'
    if path.exists():
        payload = json.loads(path.read_text(encoding='utf-8'))
        problem = position_check.validate_osm_payload(payload)
        if problem is None:
            return payload
        if osm_path:
            raise RuntimeError(f'{path}: {problem}')
    payload = fetch_crossings(position_check.area_bbox(area))
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')
    os.replace(tmp, path)
    return payload


def crossing_nodes(payload, frame):
    """(n, 4): east, north and the unit direction of the street, for each crossing node on a driven street."""
    marked = {e['id'] for e in payload['elements'] if e.get('type') == 'node'
              and (e.get('tags') or {}).get('highway') == 'crossing'}
    out = {}
    for way in payload['elements']:
        if way.get('type') != 'way' or not way.get('geometry') or 'footway' in (way.get('tags') or {}):
            continue
        ids = way.get('nodes') or []
        for i, node in enumerate(ids):
            if node in marked and node not in out:
                pts = [frame.to_enu(way['geometry'][j]['lat'], way['geometry'][j]['lon'])
                       for j in (max(i - 1, 0), i, min(i + 1, len(ids) - 1))]
                d = np.subtract(pts[2], pts[0])
                length = math.hypot(*d)
                if length > 0:
                    out[node] = (*pts[1], *(d / length))
    return np.array(list(out.values()), float).reshape(-1, 4)


def shifted(nodes, rng):
    """The control: each crossing moved along its own street by its own distance, so nothing lines up."""
    move = rng.uniform(*NULL_SHIFT_M, len(nodes)) * rng.choice([-1, 1], len(nodes))
    out = nodes.copy()
    out[:, :2] += nodes[:, 2:] * move[:, None]
    return out


# --------------------------------------------------------------------------- the fit
def pairs(d, ix, nodes, field):
    """(detection, crossing, along, right): each crossing on the driven street near each detection's pano."""
    reach = SEARCH_M + 8 + HEIGHTS_M[-1] / math.tan(math.radians(DIP_DEG[0]))
    cells = defaultdict(list)
    for j, (cx, cy) in enumerate(np.floor(nodes[:, :2] / reach).astype(int)):
        cells[cx, cy].append(j)
    where = d[field][ix]
    near = defaultdict(list)
    for k in np.flatnonzero(np.isfinite(where).all(axis=1)):
        near[tuple(np.floor(where[k] / reach).astype(int))].append(k)
    det, node = [], []
    for (cx, cy), ks in near.items():
        js = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in cells.get((cx + a, cy + b), ())]
        if js:
            det.append(np.repeat(ks, len(js)))
            node.append(np.tile(js, len(ks)))
    if not det:
        return tuple(np.zeros(0, int) for _ in range(2)) + (np.zeros(0), np.zeros(0))
    det, node = np.concatenate(det), np.concatenate(node)
    u, gap = d['u'][ix][det], nodes[node, :2] - where[det]
    along, right = (gap * u).sum(axis=1), gap[:, 0] * u[:, 1] - gap[:, 1] * u[:, 0]
    keep = (np.abs((nodes[node, 2:] * u).sum(axis=1)) >= PARALLEL_COS) & (np.hypot(along, right) < reach + 1)
    return det[keep], node[keep], along[keep], right[keep]


def votes(d, ix, pair, unit):
    """(units, heights, offsets): how well detections line up with crossings at each offset."""
    det, _, along, right = pair
    out = np.zeros((unit.max() + 1, len(HEIGHTS_M), len(OFFSETS_M)), np.float32)
    ahead, side = (d['ahead'] * d['cot'])[ix][det], (d['right'] * d['cot'])[ix][det]
    for k, h in enumerate(HEIGHTS_M):
        e = h * ahead - along
        ok = (np.abs(h * side - right) <= SIDE_M) & (e > _EDGES[0]) & (e < _EDGES[-1])
        hist = np.zeros((len(out), len(_EDGES) - 1))
        np.add.at(hist, (unit[det[ok]], ((e[ok] - _EDGES[0]) / _BIN).astype(int)), 1)
        out[:, k] = hist @ _KERNEL.T
    return out


def resampling_units(d, ix):
    """Whole drives where MIN_DRIVES or more hold 20 detections, else BLOCK_M blocks."""
    unit = np.unique(d['seq'][ix], return_inverse=True)[1].ravel()
    if (np.bincount(unit) >= 20).sum() >= MIN_DRIVES:
        return unit
    return np.unique(np.floor(d['xy'][ix] / BLOCK_M).astype(int), axis=0, return_inverse=True)[1].ravel()


def best(total):
    k, i = np.unravel_index(int(np.argmax(total)), total.shape)
    return int(k), int(i)


def fit(d, ix, nodes, field='xy', n_null=N_NULL, n_boot=0, seed=0):
    """One reading: the offset, matched crossings, the shifted-crossings control and bootstrap draws."""
    out = {'detections': int(len(ix)), 'crossings': 0, 'offset_m': None}
    pair = pairs(d, ix, nodes, field) if len(ix) and len(nodes) else ((),)
    if not len(pair[0]):
        return out
    unit = resampling_units(d, ix)
    table = votes(d, ix, pair, unit)
    total = table.sum(axis=0)
    if total.max() <= 0:
        return out
    k, i = best(total)
    h, offset = float(HEIGHTS_M[k]), float(OFFSETS_M[i])
    det, node, along, right = pair
    e = h * (d['ahead'] * d['cot'])[ix][det] - along - offset
    side = h * (d['right'] * d['cot'])[ix][det] - right
    out.update(offset_m=offset, height_m=h, units=len(table), crossings=int(len(set(node[(np.abs(e) <= MATCH_M) & (np.abs(side) <= SIDE_M)]))))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_null):
        q = pairs(d, ix, shifted(nodes, rng), field)
        null.append(float(votes(d, ix, q, unit).sum(axis=0).max()) if len(q[0]) else 0.0)
    out['peak_over_shifted'] = round(float(total.max()) / max(max(null, default=0.0), 1e-9), 2)
    if n_boot:
        flat, draws = table.reshape(len(table), -1), []
        for start in range(0, n_boot, 200):
            w = rng.multinomial(len(table), np.full(len(table), 1 / len(table)), min(200, n_boot - start))
            draws.append((w.astype(np.float32) @ flat).argmax(axis=1) % len(OFFSETS_M))
        out['draws'] = OFFSETS_M[np.concatenate(draws)]
    return out


def odd_drives(d, ix, nodes, r, field='xy'):
    """(share of detections, drives) in drives that, read alone at the contributor's camera height, line up
    clearly better past LIMIT_M than at the contributor's offset."""
    names, unit = np.unique(d['seq'][ix], return_inverse=True)
    unit, pair = unit.ravel(), pairs(d, ix, nodes, field)
    k, i = int(np.argmin(np.abs(HEIGHTS_M - r['height_m']))), int(np.argmin(np.abs(OFFSETS_M - r['offset_m'])))
    curve = votes(d, ix, pair, unit)[:, k]
    det, node, along, right = pair
    e = HEIGHTS_M[k] * (d['ahead'] * d['cot'])[ix][det] - along
    beside = np.abs(HEIGHTS_M[k] * (d['right'] * d['cot'])[ix][det] - right) <= SIDE_M
    odd = []
    for s in range(len(names)):
        j = int(np.argmax(curve[s]))
        if abs(OFFSETS_M[j]) > LIMIT_M and curve[s, j] >= ODD_GAIN * curve[s, i]:
            hit = beside & (unit[det] == s) & (np.abs(e - OFFSETS_M[j]) <= MATCH_M)
            if len(set(node[hit])) >= ODD_CROSSINGS:
                odd.append(s)
    return float(np.isin(unit, odd).mean()), [str(names[s]) for s in odd]


def readable(r):
    """Why a reading is no answer, or None."""
    if r['detections'] < MIN_DETECTIONS:
        return f"too few detections: {r['detections']} (needs {MIN_DETECTIONS})"
    if r['crossings'] < MIN_CROSSINGS:
        return f"too few crossings: {r['crossings']} matched (needs {MIN_CROSSINGS})"
    if r['units'] < MIN_DRIVES:
        return 'too few separate drives or places to give an interval'
    if r['peak_over_shifted'] <= 1:
        return 'no better than with the crossings shifted at random'
    if abs(r['offset_m']) > SEARCH_M - EDGE_M or r['height_m'] in (HEIGHTS_M[0], HEIGHTS_M[-1]):
        return 'best fit is at the end of the range searched'
    return None


def interval(r, readings):
    """The offset's interval at 95% over all `readings` taken in the run (Bonferroni)."""
    tail = 100 * 0.05 / max(readings, 1) / 2
    return [round(float(v), 1) for v in np.percentile(r['draws'], [tail, 100 - tail])]


def judge(whole, fast, directions, odd_share=0.0):
    """(verdict, reason) of one contributor. Each argument is a reading with 'ci' and 'reason', or None."""
    if whole['reason']:
        return 'cannot_tell', whole['reason']
    at_edge = max(abs(v) for v in whole['ci']) > SEARCH_M - EDGE_M
    if at_edge:
        return 'cannot_tell', 'the interval reaches the end of the range searched'
    signs = {math.copysign(1, q['offset_m']) for q in directions if not q['reason'] and abs(q['offset_m']) > LIMIT_M}
    if len(signs) > 1:
        return 'cannot_tell', 'the offset changes sign with the direction of travel: the map or the mix of drives, not one lead'
    past = lambda r: r['ci'][0] > LIMIT_M or r['ci'][1] < -LIMIT_M  # noqa: E731
    if past(whole):
        return 'hold', f"{abs(whole['offset_m']):g} m too far {'ahead' if whole['offset_m'] > 0 else 'behind'}"
    if fast and not fast['reason'] and past(fast) and max(abs(v) for v in fast['ci']) <= SEARCH_M - EDGE_M:
        return 'hold', (f"{abs(fast['offset_m']):g} m too far {'ahead' if fast['offset_m'] > 0 else 'behind'} "
                        f"among panos at {FAST_MPS:g} m/s or more")
    if max(abs(v) for v in whole['ci']) > LIMIT_M:
        return 'cannot_tell', f'the interval is too wide to call either way at {LIMIT_M:g} m'
    if fast and (fast['reason'] or max(abs(v) for v in fast['ci']) > LIMIT_M):
        return 'cannot_tell', f'all panos together look fine, but those at {FAST_MPS:g} m/s or more cannot be read'
    if odd_share >= ODD_SHARE:
        return 'cannot_tell', f'most drives look fine, but drives holding {odd_share:.0%} of the detections read off on their own'
    return 'fine', None


def check(d, nodes, groups, readings=None):
    """Judge every group ({key: detection indices}). `readings` sets the interval level: by default, every
    group and fast subset big enough to be read."""
    rows = []
    fast_of = {key: ix[d['speed'][ix] >= FAST_MPS] for key, ix in groups.items()}
    if readings is None:
        readings = sum(len(ix) >= MIN_DETECTIONS for ix in groups.values())
        readings += sum(MIN_DETECTIONS <= len(f) < len(groups[key]) for key, f in fast_of.items())
    n_boot = BOOT_PER_READING * max(readings, 4)
    for key, ix in groups.items():
        quick = lambda sel: fit(d, sel, nodes, n_boot=0)  # noqa: E731
        fast_ix = fast_of[key]
        mixed = MIN_DETECTIONS <= len(fast_ix) < len(ix)
        u = d['u'][ix]
        quarter = ((np.degrees(np.arctan2(u[:, 0], u[:, 1])) % 360 + 45) // 90).astype(int) % 4
        small = {'detections': int(len(ix)), 'crossings': 0, 'offset_m': None}
        whole = fit(d, ix, nodes, n_boot=n_boot) if len(ix) >= MIN_DETECTIONS else small
        rows.append({'key': key, 'ix': ix, 'whole': whole,
                     'fast': fit(d, fast_ix, nodes, n_boot=n_boot) if mixed else None,
                     'directions': [quick(ix[quarter == q]) for q in range(4)] if whole is not small else []})
    for row in rows:
        for r in [row['whole'], *row['directions'], *([row['fast']] if row['fast'] else [])]:
            r['reason'] = readable(r)
    for row in rows:
        for r in (row['whole'], row['fast']):
            if r is not None:
                draws = r.pop('draws', None)
                r['ci'] = interval({'draws': draws}, readings) if draws is not None and not r['reason'] else None
        w = row['whole']
        row['odd_share'], row['odd_drives'] = (0.0, []) if w['reason'] else odd_drives(d, row['ix'], nodes, w)
        row['verdict'], row['reason'] = judge(w, row['fast'], row['directions'], row['odd_share'])
    return rows, readings


def check_records(records, payload):
    """The report for one run, or None where the source has no sequences or times (GSV)."""
    if not records:
        return None
    frame = frame_of(records)
    d = load_tracks(records, frame)
    if d is None:
        return None
    nodes = crossing_nodes(payload, frame)
    by, panos, sequences = defaultdict(list), defaultdict(int), defaultdict(lambda: defaultdict(int))
    for i, name in enumerate(d['who']):
        panos[name] += 1
    for k, i in enumerate(d['own']):
        by[d['who'][i]].append(k)
        sequences[d['who'][i]][d['seq'][k]] += 1
    order = sorted(panos, key=lambda n: (-panos[n], n))
    groups = {n: np.array(by.get(n, []), int) for n in order}
    rows, readings = check(d, nodes, groups)
    out = []
    for i, (name, row) in enumerate(zip(order, rows), 1):
        raw = None
        if np.isfinite(d['raw'][groups[name]]).all() and len(groups[name]) and row['whole']['offset_m'] is not None:
            r = fit(d, groups[name], nodes, field='raw', n_boot=0)
            raw = None if readable(r) else r['offset_m']
        seqs = sequences[name]
        out.append({'contributor': i, 'camera': name[1], 'panos': panos[name],
                    'largest_sequences': sorted(seqs, key=lambda s: (-seqs[s], s))[:3],
                    'verdict': row['verdict'], 'reason': row['reason'], 'submitted': row['whole'], 'fast': row['fast'],
                    'odd_drives': row['odd_drives'], 'raw_offset_m': raw, 'by_direction': dict(zip('NESW', (
                        None if q['reason'] else q['offset_m'] for q in row['directions'])))})
    return {'rule': RULE, 'limit_m': LIMIT_M, 'crossings_in_area': len(nodes), 'readings': readings, 'contributors': out}


# --------------------------------------------------------------------------- the report
def print_report(result):
    if result is None:
        print('-> crossing offset: not covered (this source has no sequences or capture times)')
        return
    print(f"-> crossing offset, {result['crossings_in_area']} OSM crossings (reported only; + is too far ahead):")
    for c in result['contributors']:
        s = c['submitted']
        value = 'no reading' if s['offset_m'] is None else f"{s['offset_m']:+g} m" + (f" [{s['ci'][0]:g}, {s['ci'][1]:g}]" if s.get('ci') else '')
        print(f"   {c['verdict'].upper():<12} contributor {c['contributor']} ({c['camera']}, {c['panos']} panos): {value}, "
              f"{s['crossings']} crossings{'; ' + c['reason'] if c['reason'] else ''}")


def run_check(run_dir, results_path=None, osm_path=None):
    """Load a run, judge it, write crossing_offset.json beside the results file and return the result."""
    results_path = Path(results_path) if results_path else Path(run_dir) / 'results.jsonl'
    _manifest, area, records = position_check.load_run(Path(run_dir), results_path)
    covered = any(capture_time(r['pano']) is not None for r in records)
    result = check_records(records, load_or_fetch_crossings(run_dir, area, osm_path)) if covered else None
    print_report(result)
    if result is not None:
        result['results_sha256'] = position_check.file_sha256(results_path)
        name = 'crossing_offset.json' if results_path.name == 'results.jsonl' else results_path.stem + '.crossing_offset.json'
        out = results_path.with_name(name)
        out.write_text(json.dumps(result, indent=1), encoding='utf-8')
        print(f'-> wrote {out}')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir')
    ap.add_argument('--results', metavar='FILE', help='another results file of the same run')
    ap.add_argument('--osm', metavar='FILE', help='use this Overpass JSON instead of runs/<name>/osm_crossings.json')
    args = ap.parse_args(argv)
    run_check(args.run_dir, args.results, args.osm)
    return 0      # a report: the verdict never sets the exit code


if __name__ == '__main__':
    sys.exit(main())
