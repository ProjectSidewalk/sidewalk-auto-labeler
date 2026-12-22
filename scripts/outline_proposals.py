"""Suggested shapes and seed points for an outline ground-truth page (issue 252): outline_proposals/1 files.

Each source writes one file in the same schema, `merge` joins them, and scripts/outline_gt.py build puts the
result on a page. Sources:

- marks: points the rater made on an earlier page. They say that something is there; they carry no shape.
- vistas_grid: paint of a Mapillary Vistas segmenter, one uint8 PNG per pano (0 other, 1 'Lane Marking -
  Crosswalk', 2 'Crosswalk - Plain', 3 'Lane Marking - General'; any 2:1 size). For each seed the paint component
  nearest it, plus fragments close by; and, with no seed, every paint group that reaches below the range gate.
- file: anything already in the schema (a point-prompted segmenter's output, hand-made shapes). `merge` reads it.

Schema: {"schema": "outline_proposals/1", "label_type", "frame": "equirect_norm", "edge": "great_circle",
"sources": [{"id", ...}], "panos": {pano_id: {"mode": "seeded" | "upfront" | "cold", "seeds": [{"id", "kind",
"x", "y", "unsure"}], "proposals": [{"id", "source", "seed", "vertices", "score"}]}}}. A proposal's id names its
content (shape_id), so a rebuilt file never gives an old id to a new shape.

Usage:
    python scripts/outline_proposals.py marks --export verdicts.json --ids ids.txt --out marks.json
    python scripts/outline_proposals.py vistas_grid --seeds marks.json --grids <dir of pano.png> --out vistas.json
    python scripts/outline_proposals.py merge marks.json vistas.json --out proposals.json

--sealed (any command) is for a set whose evaluation is still running: an error says nothing that could name a pano,
and vistas_grid makes no unprompted shape and leaves a mark bare when its paint fails at_mark.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import geo  # noqa: E402
import outline_geom as og  # noqa: E402
from harvest_labels import GATE, PAINT_CLASSES, _nearest_pixel, label_components, split_component  # noqa: E402

SCHEMA = 'outline_proposals/1'
MODES = ('seeded', 'upfront', 'cold')
VISTAS_MODEL = 'facebook/mask2former-swin-large-mapillary-vistas-semantic'
VISTAS_REVISION = '4772b6bf101d91f2534c106dc524d906aeb3c68a'
R_SNAP = 0.02               # a seed takes the nearest paint within this many pano widths
GAP_DEG = 1.0               # fragments with at most this much blank between them are one crosswalk
MIN_CELLS = 4               # less paint than this under a seed gives no shape
MIN_CELLS_UPFRONT = 16      # ... and with no seed
MAX_VERTICES = 12
SIMPLIFY_FRAC = 0.005       # a hull corner that adds less than this share of the area is dropped
MAX_HALF_WIDTH_DEG = 60     # a group wider than 120 deg gives no shape
SEALED_NEAR_DEG = 3.0       # --sealed: a shape holds its mark or passes this close to it, ...
SEALED_REACH_DEG = 5.0      # ... and none of its corners is both further than this from the mark
SEALED_REACH_M = 15.0       # ... and further than this over flat ground
QUESTIONS = {'recall285': 'Click the centre of each marked crosswalk, or confirm that there is none.',
             'exh244': 'Click each marked crosswalk once.'}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_files(paths):
    """One hash over several files' names and hashes, in name order."""
    lines = ''.join(f'{Path(p).name} {sha256_file(p)}\n' for p in sorted(paths, key=lambda p: Path(p).name))
    return hashlib.sha256(lines.encode('utf-8')).hexdigest()


def shape_id(source, seed, vertices):
    """'v' + 8 hex of the content, so equal ids mean the same shape for the same seed."""
    text = json.dumps([source, seed, vertices], separators=(',', ':'))
    return 'v' + hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]


def proposal(source, seed, vertices, score=None):
    ring = [[round(x, 6), round(y, 6)] for x, y in og.unwrap(vertices)]
    return {'id': shape_id(source, seed, ring), 'source': source, 'seed': seed, 'vertices': ring, 'score': score}


def document(sources, panos, label_type='Crosswalk'):
    return {'schema': SCHEMA, 'label_type': label_type, 'frame': 'equirect_norm', 'edge': 'great_circle',
            'sources': sources, 'panos': panos}


def load(path):
    """A proposals file, checked. Proposal ids are recomputed from the content."""
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    if doc.get('schema') != SCHEMA:
        raise ValueError(f'{Path(path).name}: schema is {doc.get("schema")!r}, expected {SCHEMA}')
    if (doc.get('frame'), doc.get('edge')) != ('equirect_norm', 'great_circle'):
        raise ValueError(f'{Path(path).name}: frame / edge must be equirect_norm / great_circle')
    known = {s['id'] for s in doc['sources']}
    for p in doc['panos'].values():
        if p.setdefault('mode', 'seeded') not in MODES:
            raise ValueError(f'mode {p["mode"]!r} is not one of {MODES}')
        p.setdefault('seeds', [])
        for q in p.setdefault('proposals', []):
            if q['source'] not in known:
                raise ValueError(f'a proposal names source {q["source"]!r}, which the file does not describe')
            if len(q['vertices']) < 3 or not all(math.isfinite(x) and 0 <= y <= 1 for x, y in q['vertices']):
                raise ValueError('a proposal needs three or more vertices with y in 0 to 1')
        p['proposals'] = [proposal(q['source'], q.get('seed'), q['vertices'], q.get('score')) for q in p['proposals']]
    return doc


def _ground_xy(x, y):
    """(east, north) metres of a point on flat ground under the camera; None at or above the horizon."""
    dip = (y - 0.5) * math.pi
    if dip <= 0:
        return None
    r, yaw = geo.DEFAULT_CAMERA_HEIGHT_M / math.tan(dip), x * 2 * math.pi
    return r * math.sin(yaw), r * math.cos(yaw)


def at_mark(vertices, x, y):
    """Whether a shape is at the mark (x, y) and nowhere else: it holds the mark or passes within SEALED_NEAR_DEG,
    and every corner is within SEALED_REACH_DEG of it or within SEALED_REACH_M of it on flat ground. (Degrees alone
    would refuse a crosswalk underfoot, metres alone one near the horizon.)"""
    if og.distance_deg(vertices, x, y) > SEALED_NEAR_DEG:
        return False
    mark = _ground_xy(x, y)
    for vx, vy in vertices:
        if og.angle_deg((vx, vy), (x, y)) > SEALED_REACH_DEG:
            at = _ground_xy(vx, vy)
            if mark is None or at is None or math.dist(mark, at) > SEALED_REACH_M:
                return False
    return True


def guarded(fn, sealed):
    """Run fn(). With sealed, any error becomes one that cannot carry a pano id: only our own --sealed refusals keep
    their text."""
    try:
        return fn()
    except Exception as e:
        if not sealed:
            raise
        text = str(e) if str(e).startswith('--sealed') else 'details withheld: they could name a sealed pano'
        raise SystemExit(f'{type(e).__name__}: {text}') from None


# --- marks ----------------------------------------------------------------------------------


def parse_marks(doc):
    """(adapter, {pano_id: [{'x', 'y', 'unsure'}]}) from an earlier export of the rater's points: the recall
    page's `missed` points (RampNet#285) or the exhaustive pass's `marks` pairs (#244)."""
    entries = doc['panos']
    if any('marks' in e for e in entries.values()):
        return 'exh244', {k: [{'x': x, 'y': y, 'unsure': False} for x, y in e.get('marks', [])]
                          for k, e in entries.items()}
    if any('missed' in e for e in entries.values()):
        return 'recall285', {k: [{'x': m['x'], 'y': m['y'], 'unsure': bool(m.get('unsure'))}
                                 for m in e.get('missed', [])] for k, e in entries.items()}
    raise ValueError('neither adapter reads this export: its panos have no `marks` and no `missed`')


def marks_source(export, ids, question=None):
    adapter, marks = parse_marks(json.loads(Path(export).read_text(encoding='utf-8')))
    gone = [i for i in ids if i not in marks]
    if gone:
        raise ValueError(f'{len(gone)} of {len(ids)} panos are not in the marks export')
    panos = {i: {'mode': 'seeded', 'proposals': [], 'seeds': [
        {'id': f's{k}', 'kind': 'mark', 'x': round(og.wrap(m['x']), 6), 'y': round(m['y'], 6), 'unsure': m['unsure']}
        for k, m in enumerate(marks[i], 1)]} for i in ids}
    return document([{'id': 'marks', 'adapter': adapter, 'export_sha256': sha256_file(export),
                      'question': question or QUESTIONS[adapter]}], panos)


# --- vistas_grid ----------------------------------------------------------------------------


def _vectors(rows, cols, shape):
    """Unit vectors (east, up, north) of fractional grid positions."""
    h, w = shape
    lon, lat = (cols / w - 0.5) * 2 * np.pi, (0.5 - rows / h) * np.pi
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)


def _joined(lab, n, gap_deg):
    """{component: set of components with at most gap_deg of blank between them}."""
    h = lab.shape[0]
    reach = 2 * math.sin(math.radians(gap_deg + 180 / h) / 2)      # chord between cell centres that far apart
    pts = {k: _vectors(*(np.array(np.nonzero(lab == k)) + 0.5), lab.shape) for k in range(1, n + 1)}
    trees = {k: cKDTree(p) for k, p in pts.items()}
    near = {k: set() for k in pts}
    for a in pts:
        for b in pts:
            if a < b and np.isfinite(trees[a].query(pts[b], distance_upper_bound=reach)[0]).any():
                near[a].add(b)
                near[b].add(a)
    return near


def _grow(start, near, blocked=frozenset()):
    group, queue = set(start), list(start)
    while queue:
        for k in near[queue.pop()] - group - blocked:
            group.add(k)
            queue.append(k)
    return group


def _hull(pts):
    """Counter-clockwise convex hull of 2-D points (monotone chain)."""
    pts = np.unique(pts, axis=0).tolist()

    def chain(seq):
        out = []
        for p in seq:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]
    return chain(pts) + chain(pts[::-1])


def _simplify(ring):
    """Drop the corners that add least: down to MAX_VERTICES, then while the loss is under SIMPLIFY_FRAC."""
    def cost(i):
        (ax, ay), (bx, by), (cx, cy) = ring[i - 1], ring[i], ring[(i + 1) % len(ring)]
        return abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2
    area = abs(sum(ring[i - 1][0] * ring[i][1] - ring[i][0] * ring[i - 1][1] for i in range(len(ring)))) / 2
    while len(ring) > 4:
        i = min(range(len(ring)), key=cost)
        if len(ring) <= MAX_VERTICES and cost(i) > SIMPLIFY_FRAC * area:
            break
        ring = ring[:i] + ring[i + 1:]
    return ring


def shape_of(mask):
    """The outline of a bool grid's True cells: their convex hull in the plane tangent at their centroid, at most
    MAX_VERTICES corners, as [[x, y], ...]; None for a group more than 120 deg wide."""
    r, c = np.nonzero(mask)
    centre = _vectors(r + 0.5, c + 0.5, mask.shape).sum(0)
    centre /= np.linalg.norm(centre)
    corners = np.concatenate([_vectors(r + dr, c + dc, mask.shape) for dr in (0, 1) for dc in (0, 1)])
    z = corners @ centre
    if z.min() < math.cos(math.radians(MAX_HALF_WIDTH_DEG)):
        return None
    right = np.cross([0.0, 1.0, 0.0], centre)
    right /= np.linalg.norm(right)
    up = np.cross(centre, right)
    ring = _simplify(_hull(np.stack([corners @ right / z, corners @ up / z], -1)))
    return og.unwrap([og._xy(centre + a * right + b * up) for a, b in ring])


def seeded_shapes(paint, seeds, gap_deg=GAP_DEG):
    """One bool grid or None per seed (x, y): the component nearest it within R_SNAP, grown over fragments. A
    component that is another seed's own is never grown into; one that two seeds reach is split between them."""
    lab, n = label_components(paint)
    own = []
    for x, y in seeds:
        r, c, d2 = _nearest_pixel(paint, x, y) if n else (0, 0, math.inf)
        own.append(int(lab[r, c]) if d2 <= (R_SNAP * paint.shape[1]) ** 2 else 0)
    near = _joined(lab, n, gap_deg) if any(own) else {}
    groups = [_grow({k}, near, frozenset(own) - {k}) if k else set() for k in own]
    out = [np.zeros(paint.shape, bool) if k else None for k in own]
    for k in sorted(set().union(*groups)) if groups else []:
        takers = [i for i, g in enumerate(groups) if k in g]
        for i, part in zip(takers, split_component(lab == k, [seeds[i] for i in takers])):
            out[i] |= part
    return [m if m is not None and m.sum() >= MIN_CELLS else None for m in out]


def upfront_shapes(paint, gap_deg=GAP_DEG):
    """One bool grid per paint group of MIN_CELLS_UPFRONT cells or more that reaches below the range gate."""
    lab, n = label_components(paint)
    near, left, out = _joined(lab, n, gap_deg), set(range(1, n + 1)), []
    while left:
        group = _grow({min(left)}, near)
        left -= group
        m = np.isin(lab, sorted(group))
        if m.sum() >= MIN_CELLS_UPFRONT and (np.nonzero(m)[0].max() + 0.5) / m.shape[0] >= GATE:
            out.append(m)
    return out


def vistas_source(seeds_doc, grids, seeded_only=False, model=VISTAS_MODEL, revision=VISTAS_REVISION, gap_deg=GAP_DEG,
                  sealed=False):
    """Shapes for every pano of a marks file: one per seed, and (unless seeded_only) the unprompted ones. sealed:
    seeded only, and a shape that fails at_mark is left out."""
    panos, used = {}, []
    for pid, p in seeds_doc['panos'].items():
        path = Path(grids) / f'{pid}.png'
        used.append(path)
        grid = np.asarray(Image.open(path))
        if grid.ndim != 2 or grid.shape[1] != 2 * grid.shape[0]:
            raise ValueError(f'a grid is {grid.shape}, expected one 2:1 band')
        paint = np.isin(grid, PAINT_CLASSES)
        found = list(zip([s['id'] for s in p['seeds']], seeded_shapes(paint, [(s['x'], s['y']) for s in p['seeds']], gap_deg)))
        if not (seeded_only or sealed):
            found += [(None, m) for m in upfront_shapes(paint, gap_deg)]
        rings = [(sid, shape_of(m)) for sid, m in found if m is not None]
        if sealed:
            at = {s['id']: (s['x'], s['y']) for s in p['seeds']}
            rings = [(sid, ring) for sid, ring in rings if ring and at_mark(ring, *at[sid])]
        panos[pid] = {'mode': 'seeded', 'seeds': p['seeds'],
                      'proposals': [proposal('vistas_grid', sid, ring) for sid, ring in rings if ring]}
    params = {'r_snap': R_SNAP, 'gap_deg': gap_deg, 'min_cells': MIN_CELLS, 'min_cells_upfront': MIN_CELLS_UPFRONT,
              'max_vertices': MAX_VERTICES, 'simplify_frac': SIMPLIFY_FRAC}
    if sealed:
        params.update(sealed_near_deg=SEALED_NEAR_DEG, sealed_reach_deg=SEALED_REACH_DEG, sealed_reach_m=SEALED_REACH_M)
    return document(seeds_doc['sources'] + [{'id': 'vistas_grid', 'model': model, 'revision': revision,
                                             'params': params, 'input_sha256': sha256_files(used)}], panos,
                    seeds_doc['label_type'])


# --- merge ----------------------------------------------------------------------------------


def merge(docs):
    """One document: every source once, each pano's seeds (which must agree) and all shapes offered."""
    sources, panos = [], {}
    if len({d['label_type'] for d in docs}) != 1:
        raise ValueError('the files have different label types')
    for d in docs:
        for s in d['sources']:
            same = [t for t in sources if t['id'] == s['id']]
            if same and same[0] != s:
                raise ValueError(f'two files describe source {s["id"]!r} differently')
            sources += [] if same else [s]
        for pid, p in d['panos'].items():
            q = panos.setdefault(pid, {'mode': p['mode'], 'seeds': [], 'proposals': []})
            if q['seeds'] and p['seeds'] and q['seeds'] != p['seeds']:
                raise ValueError('two files give one pano different seeds')
            q['seeds'] = q['seeds'] or p['seeds']
            q['mode'] = p['mode'] if p['mode'] != 'seeded' else q['mode']
            have = {v['id'] for v in q['proposals']}
            q['proposals'] += [v for v in p['proposals'] if v['id'] not in have]
    for p in panos.values():
        if {v['seed'] for v in p['proposals']} - {s['id'] for s in p['seeds']} - {None}:
            raise ValueError('a proposal names a seed its pano does not have')
    return document(sources, panos, docs[0]['label_type'])


def write(doc, path):
    Path(path).write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8', newline='\n')
    n = [len(p['proposals']) for p in doc['panos'].values()]
    print(f'{len(n)} panos, {sum(len(p["seeds"]) for p in doc["panos"].values())} seeds, {sum(n)} shapes '
          f'({sum(v["seed"] is not None for p in doc["panos"].values() for v in p["proposals"])} at a seed)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('marks', help="the rater's earlier points, as seeds")
    m.add_argument('--export', required=True)
    m.add_argument('--ids', required=True, help='one pano id per line')
    m.add_argument('--question', help='what that page asked, if not the adapter\'s usual text')
    v = sub.add_parser('vistas_grid', help='shapes from segmenter paint grids')
    v.add_argument('--seeds', required=True, help='a marks file; its panos are the ones read')
    v.add_argument('--grids', required=True, help='directory of <pano>.png')
    v.add_argument('--seeded-only', action='store_true', help='no unprompted shapes (sealed sets)')
    v.add_argument('--model', default=VISTAS_MODEL)
    v.add_argument('--revision', default=VISTAS_REVISION)
    v.add_argument('--gap-deg', type=float, default=GAP_DEG)
    g = sub.add_parser('merge', help='join files, any that already follow the schema included')
    g.add_argument('files', nargs='+')
    for p in (m, v, g):
        p.add_argument('--out', required=True)
        p.add_argument('--sealed', action='store_true', help='for a set whose evaluation is still running')
    a = ap.parse_args(argv)
    guarded(lambda: run(a), a.sealed)


def run(a):
    if a.cmd == 'marks':
        doc = marks_source(a.export, Path(a.ids).read_text(encoding='utf-8').split(), a.question)
    elif a.cmd == 'vistas_grid':
        doc = vistas_source(load(a.seeds), a.grids, a.seeded_only, a.model, a.revision, a.gap_deg, a.sealed)
    else:
        doc = merge([load(f) for f in a.files])
    write(doc, a.out)


if __name__ == '__main__':
    main()
