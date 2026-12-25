"""How far ahead of, or behind, the mapped crossings do a photo contributor's labels land? A report, not a gate.

position_check.py's cross-track check cannot see a position that is off ALONG the street. OSM's `highway=crossing`
nodes are mid-street with their curb ramps at both ends, so here only the along-street coordinate votes: the offset is
the shift along travel (plus = too far ahead) at which most detected curb ramps line up with a crossing on the street
being driven. `look`: a person should look before a send. `none_found`: not a clearance, since a faulty minority of
drives or one camera can hide. `cannot_check`: `reason` says why. Validation: docs/contributor-offset.md. numpy only.
"""
import http.client
import json
import math
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import geo
import position_check
from detectors import registry

CONFIDENCE = 0.55              # the released model's detections, as validated: a measurement, not a labeling tier
DIP_DEG = (9.0, 49.0)          # nearer is the vehicle, farther is too uncertain in range
HEIGHTS_M = np.round(np.arange(1.2, 5.41, 0.2), 1)     # fitted with the offset: a wrong height is not an offset
SEARCH_M, EDGE_M = 30.0, 3.0   # a fit or interval within EDGE_M of the end of the search is no answer
OFFSETS_M = np.arange(-SEARCH_M, SEARCH_M + 0.01, 0.5)
SIDE_M = 12.0                  # a detection this far to the side of a crossing node still belongs to it
PARALLEL_COS = math.cos(math.radians(25))   # the crossed street must be the one being driven
MATCH_M = LIMIT_M = 3.0
MIN_CROSSINGS, MIN_DETECTIONS = 20, 40
MIN_UNITS = 5                  # drives; with fewer, 200 m blocks are resampled, and fewer blocks is no answer
_BIN = 0.25
_EDGES = np.arange(-SEARCH_M - 8, SEARCH_M + 8 + _BIN / 2, _BIN)
_KERNEL = np.exp(-(OFFSETS_M[:, None] - (_EDGES[1:] + _EDGES[:-1])[None] / 2) ** 2 / (2 * 2.0 ** 2))


def curb_ramp_detector(records):
    """(registry key, confidence) of the run's curb-ramp detector, or None. Released model: CONFIDENCE. Any other
    detector whose spec sends CurbRamp labels: its own operational cut-off, since its scores are on another scale."""
    for t in sorted({t for r in records for t in registry.record_types(r)}):
        spec = registry.SPECS.get(t)
        if spec and spec.label_type == registry.CURB_RAMP:
            return t, CONFIDENCE if t == registry.CURB_RAMP else spec.operational_confidence
    return None


def contributor(pano):
    creator = (pano.get('source_metadata') or {}).get('creator') or {}
    return str(creator.get('username') or pano.get('copyright') or '?')


def capture_time(pano):
    """Seconds, or None. Mapillary: captured_at (ms). Panoramax: datetime (ISO)."""
    meta = pano.get('source_metadata') or {}
    try:
        if pano.get('source') == 'mapillary':
            return float(meta['captured_at']) / 1000
        return datetime.fromisoformat(str(meta['datetime']).replace('Z', '+00:00')).timestamp()
    except (KeyError, TypeError, ValueError):
        return None


def travel(t, xy, when):
    """Unit direction of travel at each `when` on one drive's track; NaN inside a pause, or when not moving."""
    times, inverse = np.unique(t, return_inverse=True)
    out = np.full((len(when), 2), np.nan)
    if len(times) < 3:
        return out
    track = [np.bincount(inverse, xy[:, c]) / np.bincount(inverse) for c in (0, 1)]
    a, b = (np.clip(when + k, times[0], times[-1]) for k in (-2, 2))
    d = np.column_stack([np.interp(b, times, c) - np.interp(a, times, c) for c in track])
    moved = np.hypot(d[:, 0], d[:, 1])
    i = np.clip(np.searchsorted(times, when), 1, len(times) - 1)
    ok = (moved >= 3) & (times[i] - times[i - 1] <= 8) & (b - a >= 1.9)
    out[ok] = d[ok] / moved[ok, None]
    return out


def load_tracks(records, frame, detector):
    """{contributor: arrays with one entry per curb ramp seen from a pano that is moving straight}."""
    kind, floor = detector
    drives = defaultdict(list)
    for r in records:
        p = r['pano']
        t = capture_time(p)
        if t is None or not p.get('sequence_id') or p.get('camera_heading') is None:
            continue
        where = position_check.pano_positions(p)
        points = [(d['x_normalized'], (d['y_normalized'] - 0.5) * 180)
                  for d in registry.detections_of_type(r, kind) if d['confidence'] >= floor]
        # travel is read on the raw fix where there is one: it does not jump between reconstructions
        drives[contributor(p), str(p['sequence_id'])].append(
            (t, frame.to_enu(*where['submitted']), frame.to_enu(*where.get('raw', where['submitted'])),
             float(p['camera_heading']), [q for q in points if DIP_DEG[0] < q[1] < DIP_DEG[1]]))
    rows = defaultdict(list)       # seq, east, north, travel east, travel north, ahead, right (both per metre of height)
    for (who, seq), panos in drives.items():
        t, track = np.array([p[0] for p in panos]), np.array([p[2] for p in panos])
        u, before, after = (travel(t, track, t + k) for k in (0, -2.5, 2.5))
        straight = (before * after).sum(axis=1) >= math.cos(math.radians(15))
        for i in np.flatnonzero(straight & np.isfinite(u).all(axis=1)):
            for x, dip in panos[i][4]:
                turn = math.radians(panos[i][3] + (x - 0.5) * 360) - math.atan2(*u[i])
                cot = 1 / math.tan(math.radians(dip))
                rows[who].append((seq, *panos[i][1], *u[i], math.cos(turn) * cot, math.sin(turn) * cot))
    out = {}
    for who, found in rows.items():
        a = np.array([q[1:] for q in found])
        out[who] = {'seq': np.array([q[0] for q in found]), 'xy': a[:, :2], 'u': a[:, 2:4], 'ahead': a[:, 4], 'right': a[:, 5]}
    return out


def fetch_crossings(bbox, pad_deg=0.003, sleep=time.sleep):
    """The ids of the crossing nodes in the box, from one complete Overpass answer."""
    lng0, lat0, lng1, lat1 = bbox
    query = (f'[out:json][timeout:60];node["highway"="crossing"]'
             f'({lat0 - pad_deg},{lng0 - pad_deg},{lat1 + pad_deg},{lng1 + pad_deg});out ids;')
    request = urllib.request.Request('https://overpass-api.de/api/interpreter', data=urllib.parse.urlencode({'data': query}).encode(),
                                     headers={'User-Agent': 'sidewalk-auto-labeler contributor_offset'})
    for wait in (30, 60, None):      # one host, no mirror hopping
        try:
            with urllib.request.urlopen(request, timeout=90) as resp:
                payload = json.loads(resp.read().decode('utf-8'))
            if payload.get('remark'):
                raise ValueError(f"a partial answer, {payload['remark']}")
            return [e['id'] for e in payload['elements'] if e['type'] == 'node']
        except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
            if wait is None or getattr(exc, 'code', None) in (400, 403):    # asking those again will not help
                raise
            print(f'-> Overpass (crossings): {exc}; waiting {wait} s')
            sleep(wait)


def load_or_fetch_crossings(run_dir, area):
    """The crossing node ids, cached beside the run's streets. An empty answer is used but not kept."""
    path = Path(run_dir) / 'osm_crossings.json'
    try:
        return set(json.loads(path.read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError):
        ids = fetch_crossings(position_check.area_bbox(area))
        if ids:
            position_check.write_check(path, ids)
        return set(ids)


def crossing_nodes(streets, ids, frame):
    """(n, 4): east, north and the unit direction of the street, for each crossing node on a driven street. `streets`
    is position_check's own payload; the crossings are joined to it by node id."""
    out = {}
    for way in streets['elements']:
        points = way.get('geometry') or ()
        for i, node in enumerate(way.get('nodes') or () if points else ()):
            if node in ids and node not in out:
                a, here, b = (frame.to_enu(points[j]['lat'], points[j]['lon'])
                              for j in (max(i - 1, 0), i, min(i + 1, len(points) - 1)))
                d = np.subtract(b, a)
                if d.any():
                    out[node] = (*here, *(d / math.hypot(*d)))
    return np.array(list(out.values()), float).reshape(-1, 4)


def pairs(d, nodes):
    """(detection, crossing, along, right): each crossing on the driven street near each detection's pano."""
    reach = SEARCH_M + 8 + HEIGHTS_M[-1] / math.tan(math.radians(DIP_DEG[0]))
    cells, near = defaultdict(list), defaultdict(list)
    for j, cell in enumerate(np.floor(nodes[:, :2] / reach).astype(int)):
        cells[tuple(cell)].append(j)
    for k, cell in enumerate(np.floor(d['xy'] / reach).astype(int)):
        near[tuple(cell)].append(k)
    det, node = [np.zeros(0, int)], [np.zeros(0, int)]
    for (cx, cy), ks in near.items():
        js = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in cells.get((cx + a, cy + b), ())]
        det.append(np.repeat(ks, len(js)).astype(int))
        node.append(np.tile(js, len(ks)).astype(int))
    det, node = np.concatenate(det), np.concatenate(node)
    u, gap = d['u'][det], nodes[node, :2] - d['xy'][det]
    along, right = (gap * u).sum(axis=1), gap[:, 0] * u[:, 1] - gap[:, 1] * u[:, 0]
    keep = (np.abs((nodes[node, 2:] * u).sum(axis=1)) >= PARALLEL_COS) & (np.hypot(along, right) < reach + 1)
    return det[keep], node[keep], along[keep], right[keep]


def votes(d, pair, unit):
    """(units, heights, offsets): how well detections line up with crossings at each offset."""
    det, _, along, right = pair
    out = np.zeros((unit.max() + 1, len(HEIGHTS_M), len(OFFSETS_M)), np.float32)
    for k, h in enumerate(HEIGHTS_M):
        e = h * d['ahead'][det] - along
        ok = (np.abs(h * d['right'][det] - right) <= SIDE_M) & (e > _EDGES[0]) & (e < _EDGES[-1])
        hist = np.zeros((len(out), len(_EDGES) - 1))
        np.add.at(hist, (unit[det[ok]], np.minimum((e[ok] - _EDGES[0]) / _BIN, hist.shape[1] - 1).astype(int)), 1)
        out[:, k] = hist @ _KERNEL.T
    return out


def fit(d, nodes, readings, seed=0):
    """One contributor's reading, with its interval at 95% over all `readings` taken in the run."""
    out = {'offset_m': None, 'ci': None, 'crossings': 0, 'detections': len(d['seq'])}
    no = lambda why: {**out, 'verdict': 'cannot_check', 'reason': why}  # noqa: E731
    if out['detections'] < MIN_DETECTIONS:
        return no(f"too few curb ramps: {out['detections']} (needs {MIN_DETECTIONS})")
    pair = pairs(d, nodes)
    # resample whole drives; 200 m blocks where few drives are long enough
    unit = np.unique(d['seq'], return_inverse=True)[1].ravel()
    if (np.bincount(unit) >= 20).sum() < MIN_UNITS:
        unit = np.unique(np.floor(d['xy'] / 200).astype(int), axis=0, return_inverse=True)[1].ravel()
    table = votes(d, pair, unit)
    total = table.sum(axis=0)
    k, i = np.unravel_index(int(np.argmax(total)), total.shape)
    det, node, along, right = pair
    hit = ((np.abs(HEIGHTS_M[k] * d['ahead'][det] - along - OFFSETS_M[i]) <= MATCH_M)
           & (np.abs(HEIGHTS_M[k] * d['right'][det] - right) <= SIDE_M))
    out['crossings'] = len(set(node[hit]))
    if out['crossings'] < MIN_CROSSINGS:
        return no(f"too few crossings: {out['crossings']} matched (needs {MIN_CROSSINGS})")
    table = table.reshape(len(table), -1)
    table = table[table.any(axis=1)]          # a drive or block that casts no vote is not evidence
    if len(table) < MIN_UNITS:
        return no('too few separate drives or places to give an interval')
    rng = np.random.default_rng(seed)
    for _ in range(19):
        moved = nodes.copy()
        moved[:, :2] += nodes[:, 2:] * (rng.uniform(35, 90, len(nodes)) * rng.choice([-1, 1], len(nodes)))[:, None]
        if votes(d, pairs(d, moved), unit).sum(axis=0).max() >= total.max():
            return no('no better than with the crossings moved at random')
    draws = []
    for _ in range(5 * max(readings, 4)):     # 1000 draws a reading keeps 25 in each corrected tail
        w = rng.multinomial(len(table), np.full(len(table), 1 / len(table)), 200)
        draws.append((w.astype(np.float32) @ table).argmax(axis=1) % len(OFFSETS_M))
    tail = 100 * 0.05 / max(readings, 1) / 2
    ci = [round(float(v), 1) for v in np.percentile(OFFSETS_M[np.concatenate(draws)], [tail, 100 - tail])]
    if max(map(abs, (OFFSETS_M[i], *ci))) > SEARCH_M - EDGE_M or k in (0, len(HEIGHTS_M) - 1):
        return no('the best fit or its interval is at the end of the range searched')
    out.update(offset_m=float(OFFSETS_M[i]), ci=ci)
    if ci[0] > LIMIT_M or ci[1] < -LIMIT_M:
        return {**out, 'verdict': 'look',
                'reason': f"{abs(out['offset_m']):g} m too far {'ahead' if out['offset_m'] > 0 else 'behind'}"}
    if max(map(abs, ci)) > LIMIT_M:
        return no(f'the interval is too wide to call either way at {LIMIT_M:g} m')
    return {**out, 'verdict': 'none_found', 'reason': None}


def run(run_dir, area, records, streets):
    """The report for a loaded run: JSON-serializable, contributors numbered by size and never named."""
    report = {'rule': position_check.OFFSET_RULE, 'contributors': []}
    detector = curb_ramp_detector(records)
    if detector is None:
        types = sorted({t for r in records for t in registry.record_types(r)})
        return {**report, 'reason': f"no curb-ramp detector this version can read (the run has {', '.join(types) or 'none'})"}
    frame = geo.LocalFrame(*(sum(r['pano'][k] for r in records) / len(records) for k in ('lat', 'lng')))
    tracks = load_tracks(records, frame, detector)
    readings = sum(len(d['seq']) >= MIN_DETECTIONS for d in tracks.values())
    # nothing is fetched for a run in which no contributor has enough curb ramps
    nodes = crossing_nodes(streets, load_or_fetch_crossings(run_dir, area) if readings else (), frame)
    panos, ramps, sequences = Counter(), Counter(), defaultdict(Counter)
    for r in records:
        who = contributor(r['pano'])
        panos[who] += 1
        ramps[who] += sum(d['confidence'] >= detector[1] for d in registry.detections_of_type(r, detector[0]))
        sequences[who][str(r['pano'].get('sequence_id'))] += 1
    for who, n in panos.most_common():
        report['contributors'].append({'row': len(report['contributors']) + 1, 'panos': n, 'curb_ramps': ramps[who],
                                       'largest_sequence': sequences[who].most_common(1)[0][0],
                                       **fit(tracks.get(who, {'seq': ()}), nodes, readings)})
    return {**report, 'detector': detector[0], 'confidence': detector[1], 'crossings': len(nodes), 'readings': readings}
