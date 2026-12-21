"""Whole-face sidewalk truth from municipal GIS layers (issue 246, B5).

Builds per-face `built_frac` truth in new cities from public sidewalk layers, mirroring the
SDOT study that gave Seattle its truth (Planning reference/sidewalk-presence-sdot-study,
study.sql). Plan: docs/data/whole_face/multicity_dc_houston/plan_dc_houston_gt.md; build
order: docs/data/whole_face/multicity_dc_houston/build/build_plan.md (Neon-reviewed r4).

Phase A (this file today) is city-independent and offline:

    # G1: the line recipe ported from study.sql, checked against the committed sp_face.csv.gz
    python scripts/gis_face_truth.py g1 \\
        --streets <streets_seattle.geojson> \\
        --sdot ../Planning/reference/sidewalk-presence-sdot-study/data/sidewalks.geojson.gz \\
        --sp-face ../Planning/reference/sidewalk-presence-sdot-study/results/sp_face.csv.gz
    # offline synthetic checks (seconds); run before every klone job
    python scripts/gis_face_truth.py selftest

Phases B (Houston P0-H) and C (DC ray-caster, G1b, G2) add their subcommands here.

Conventions (build plan, "Conventions used everywhere"):
- A face is (city, street_edge_id, side); side is #5222's: 'left' = left of the edge's
  digitized direction (positive cross product), as label_point.street_side.
- Ids are per city: face_uid = city:edge:side, edge_uid = city:edge. Never key on a bare
  street_edge_id across cities.
- All geometry is handled in a local metric CRS (CITY_CRS); EPSG:3857 is refused.
- Every external pull writes a manifest entry (url, params, time, sha256, bytes, count).

Analysis-only deps: shapely >= 2, pyproj, numpy (not in requirements.txt, by policy).
"""
import argparse
import csv
import doctest
import gzip
import hashlib
import io
import json
import math
import platform
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

OUT_DIR = REPO_ROOT / 'docs' / 'data' / 'whole_face' / 'multicity_dc_houston'
USER_AGENT = ('sidewalk-auto-labeler gis_face_truth '
              '(+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)')

# --- CRS ------------------------------------------------------------------------------------
# Local metric CRS per city. Seattle uses UTM 10N for the G1 port (study.sql measured
# geodesically; UTM's scale error there is < 0.04%, far below any threshold here).
CITY_CRS = {'seattle': 'EPSG:32610', 'dc': 'EPSG:26985', 'houston': 'EPSG:32615'}
REFUSED_CRS = {3857, 102100, 900913}
# Units of the source CRSs we expect. EPSG:2278 (Texas South Central) is in US survey feet.
SOURCE_UNITS = {4326: 'degree', 2278: 'US survey foot', 26985: 'metre', 32610: 'metre',
                32615: 'metre'}

# --- SDOT study.sql parameters (primary configuration) ---------------------------------------
SQL_CORRIDOR_M = 20.0     # clipped unit midpoint within this of the edge
SQL_END_M = 30.0          # both clipped endpoints within this
SQL_TRIM_M = 10.0         # corner zone, capped at L/4
SQL_MIN_CLIP_M = 5.0      # clipped unit length
SQL_MIN_OVERLAP_M = 5.0   # projected overlap with the edge
SQL_TANGENT_FRAC = 0.02   # side tangent: edge fraction +- this around the clipped midpoint
SQL_FULL_THR, SQL_NONE_THR, SQL_UNIMP_THR = 0.8, 0.2, 0.5
SQL_MIN_EDGE_M = 5.0

# --- plan recipe (plan 2.1 / 2.3) ------------------------------------------------------------
PARALLEL_MAX_DEG = 30.0
GAP_BRIDGE_M = 8.0
FULL_PRESENT, FULL_ABSENT, ABSENT_EVIDENCE = 0.9, 0.1, 0.5
FAR_CURB_M = 13.0
# A built line this close to the PS centerline means a mis-registered centerline: geometry can't
# side it, so both faces of the edge are side-ambiguous (unknown). Jon, 2026-12-18, after G1 (b).
SIDE_AMBIGUOUS_M = 3.0
CURVED_CHORD_RATIO = 0.97
ELIGIBLE_WAY_TYPES = ('residential', 'tertiary', 'secondary', 'primary')
MIN_ELIGIBLE_M = 40.0

# --- in-scope filter (plan 2.1) ---------------------------------------------------------------
OSM_DIRECT_MIN = 0.95
FALLBACK_DIST_M, FALLBACK_DEG = 5.0, 15.0
DUAL_MAX_M, DUAL_MIN_DEG, DUAL_MIN_OVERLAP = 40.0, 150.0, 0.5
DUAL_SAMPLE_M = 10.0


# =============================================================================================
# Small utilities
# =============================================================================================

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def open_text(path):
    path = str(path)
    return gzip.open(path, 'rt', encoding='utf-8') if path.endswith('.gz') else open(path, encoding='utf-8')


def read_json(path):
    with open_text(path) as f:
        return json.load(f)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n', encoding='utf-8')
    tmp.replace(path)


def face_uid(city, edge_id, side):
    """Per-city face id.

    >>> face_uid('dc', 12, 'left')
    'dc:12:left'
    """
    assert side in ('left', 'right'), side
    return f'{city}:{int(edge_id)}:{side}'


def edge_uid(city, edge_id):
    """Example:

    >>> edge_uid('houston', 7)
    'houston:7'
    """
    return f'{city}:{int(edge_id)}'


def assert_unique(keys, what):
    """Raise if any key repeats (ids are per city; a repeat means a bad concat).

    >>> assert_unique(['a', 'b'], 'faces')
    >>> assert_unique(['a', 'a'], 'faces')
    Traceback (most recent call last):
    ...
    AssertionError: faces: 1 duplicate keys, e.g. ['a']
    """
    c = Counter(keys)
    dup = [k for k, n in c.items() if n > 1]
    assert not dup, f'{what}: {len(dup)} duplicate keys, e.g. {dup[:3]}'


def git_state():
    """(sha, dirty) of the repo, or (None, None) outside git."""
    try:
        sha = subprocess.run(['git', '-C', str(REPO_ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', str(REPO_ROOT), 'status', '--porcelain', '--untracked-files=no'],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return sha, dirty
    except Exception:
        # klone runs a `git archive` of an exact commit, which records it in COMMIT (clean by construction)
        commit = REPO_ROOT / 'COMMIT'
        if commit.exists():
            return commit.read_text().strip(), False
        return None, None


def run_manifest(argv, seed=None, frozen=False):
    """Provenance of a run: git SHA, library versions, argv, seed. A frozen-gate run refuses
    a dirty tree, so every committed gate result maps to an exact commit."""
    import pyproj
    import shapely
    sha, dirty = git_state()
    if frozen and dirty:
        raise SystemExit('refusing a frozen-gate run on a dirty tree: commit first')
    return {'git_sha': sha, 'git_dirty': dirty, 'argv': list(argv), 'seed': seed,
            'python': platform.python_version(), 'shapely': shapely.__version__,
            'pyproj': pyproj.__version__, 'proj': pyproj.proj_version_str,
            'numpy': np.__version__, 'host': platform.node(),
            'time_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}


def pull_entry(url, params, body, n_features, extra=None):
    """One manifest entry for an external pull (ArcGIS, PS API, Overpass, Postgres extract)."""
    e = {'url': url, 'params': params, 'fetched_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
         'sha256': sha256_bytes(body), 'bytes': len(body), 'features': n_features}
    if extra:
        e.update(extra)
    return e


# =============================================================================================
# CRS
# =============================================================================================

def check_source_crs(wkid, expected_unit=None):
    """Assert a source CRS is one we know, with the unit we expect; refuse Web Mercator.

    >>> check_source_crs(2278, 'US survey foot')
    'US survey foot'
    >>> check_source_crs(3857)
    Traceback (most recent call last):
    ...
    ValueError: EPSG:3857 (Web Mercator) is refused: no threshold may be applied in it
    >>> check_source_crs(2278, 'metre')
    Traceback (most recent call last):
    ...
    ValueError: EPSG:2278 unit is US survey foot, expected metre
    """
    wkid = int(wkid)
    if wkid in REFUSED_CRS:
        raise ValueError(f'EPSG:{wkid} (Web Mercator) is refused: no threshold may be applied in it')
    if wkid not in SOURCE_UNITS:
        raise ValueError(f'EPSG:{wkid} is not a known source CRS; add it to SOURCE_UNITS after checking its unit')
    unit = SOURCE_UNITS[wkid]
    if expected_unit and unit != expected_unit:
        raise ValueError(f'EPSG:{wkid} unit is {unit}, expected {expected_unit}')
    return unit


def transformer(src, dst):
    """pyproj transformer with always_xy (lng/lat order, never lat/lng)."""
    import pyproj
    for c in (src, dst):
        code = int(str(c).split(':')[-1])
        if code in REFUSED_CRS:
            raise ValueError(f'EPSG:{code} (Web Mercator) is refused')
    return pyproj.Transformer.from_crs(src, dst, always_xy=True)


def to_metric(geom, tf):
    """Reproject a shapely geometry with a pyproj transformer."""
    import shapely
    return shapely.transform(geom, lambda xy: np.column_stack(tf.transform(xy[:, 0], xy[:, 1])))


# =============================================================================================
# ArcGIS REST fetch (f=json, OID batches, count check, Esri rings)
# =============================================================================================

def _ring_area(ring):
    """Shoelace signed area: positive = counter-clockwise (y up).

    >>> _ring_area([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    1.0
    """
    a = 0.0
    for (x1, y1), (x2, y2) in zip(ring[:-1], ring[1:]):
        a += x1 * y2 - x2 * y1
    return a / 2


def esri_to_shapely(g, geometry_type):
    """Esri JSON geometry -> shapely. Polygons: outer rings are clockwise and holes
    counter-clockwise (Esri convention); each hole goes to the outer ring containing it,
    then make_valid. Polylines: paths -> (Multi)LineString.

    >>> from shapely.geometry import Polygon
    >>> outer = [(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)]       # clockwise
    >>> hole = [(2, 2), (4, 2), (4, 4), (2, 4), (2, 2)]             # counter-clockwise
    >>> p = esri_to_shapely({'rings': [outer, hole]}, 'esriGeometryPolygon')
    >>> round(p.area, 1)
    96.0
    >>> two = esri_to_shapely({'rings': [outer, [(20, 0), (20, 5), (25, 5), (25, 0), (20, 0)]]},
    ...                       'esriGeometryPolygon')
    >>> two.geom_type, round(two.area, 1)
    ('MultiPolygon', 125.0)
    >>> esri_to_shapely({'paths': [[(0, 0), (1, 1)]]}, 'esriGeometryPolyline').geom_type
    'LineString'
    """
    from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
    from shapely.validation import make_valid
    if g is None:
        return None
    if geometry_type == 'esriGeometryPolygon':
        outers, holes = [], []
        for ring in g.get('rings', []):
            if len(ring) < 4:
                continue
            (outers if _ring_area(ring) < 0 else holes).append(ring)
        polys = [[Polygon(o), []] for o in outers]
        for h in holes:
            hp = Polygon(h)
            host = next((p for p in polys if p[0].contains(hp.representative_point())), None)
            if host is None:      # an orphan CCW ring: treat as its own outer (bad orientation upstream)
                polys.append([hp, []])
            else:
                host[1].append(h)
        parts = [Polygon(p.exterior.coords, hs) for p, hs in polys]
        geom = parts[0] if len(parts) == 1 else MultiPolygon(parts)
        return geom if geom.is_valid else make_valid(geom)
    if geometry_type == 'esriGeometryPolyline':
        paths = [p for p in g.get('paths', []) if len(p) >= 2]
        if not paths:
            return None
        return LineString(paths[0]) if len(paths) == 1 else MultiLineString(paths)
    if geometry_type == 'esriGeometryPoint':
        return Point(g['x'], g['y'])
    raise ValueError(f'unsupported geometry type {geometry_type}')


class ArcGISLayer:
    """Read-only pull of one ArcGIS REST layer.

    `http` is a callable (method, url, params) -> bytes, injected so selftest can mock the
    server. Flow: layer metadata (maxRecordCount, spatial reference, fields, coded
    domains), returnCountOnly + returnIdsOnly, then OID batches by POST with f=json and
    explicit inSR/outSR (never f=geojson, which silently reprojects to 4326). The fetched
    unique OIDs must equal the id list, or the pull refuses. Batches are cached to `cache_dir`
    one file each, so a preempted job resumes.
    """

    def __init__(self, url, http, cache_dir=None, batch=None):
        self.url = url.rstrip('/')
        self.http = http
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.meta = json.loads(http('GET', self.url, {'f': 'json'}))
        if 'error' in self.meta:
            raise RuntimeError(f'{self.url}: {self.meta["error"]}')
        self.max_records = int(self.meta.get('maxRecordCount') or 1000)
        self.batch = min(batch or self.max_records, self.max_records)
        sr = (self.meta.get('extent') or {}).get('spatialReference') or self.meta.get('spatialReference') or {}
        self.wkid = sr.get('latestWkid') or sr.get('wkid')
        self.geometry_type = self.meta.get('geometryType')
        self.oid_field = next((f['name'] for f in self.meta.get('fields', []) if f.get('type') == 'esriFieldTypeOID'),
                              self.meta.get('objectIdField') or 'OBJECTID')
        self.pulls = []

    def coded_domains(self):
        """{field: {code: name}} for every coded-value domain (schema parity, plan 2.2)."""
        out = {}
        for f in self.meta.get('fields', []):
            d = f.get('domain') or {}
            if d.get('type') == 'codedValue':
                out[f['name']] = {str(c['code']): c['name'] for c in d.get('codedValues', [])}
        return out

    def _query(self, params, method='POST'):
        p = dict(params, f='json')
        body = self.http(method, self.url + '/query', p)
        obj = json.loads(body)
        if 'error' in obj:
            raise RuntimeError(f'{self.url}/query: {obj["error"]}')
        return obj, body

    def object_ids(self, where='1=1', geometry=None, in_sr=None):
        """(count, sorted oids) for a filter; the two must agree."""
        base = {'where': where}
        if geometry is not None:
            if in_sr is None:
                raise ValueError('a spatial filter needs an explicit inSR')
            base.update({'geometry': json.dumps(geometry), 'geometryType': 'esriGeometryEnvelope',
                         'inSR': in_sr, 'spatialRel': 'esriSpatialRelIntersects'})
        cnt, _ = self._query(dict(base, returnCountOnly='true'))
        ids, _ = self._query(dict(base, returnIdsOnly='true'))
        oids = sorted(set(ids.get('objectIds') or []))
        if int(cnt.get('count', -1)) != len(oids):
            raise RuntimeError(f'{self.url}: count {cnt.get("count")} != {len(oids)} ids')
        return oids

    def fetch(self, oids, out_sr, out_fields='*'):
        """Features for these OIDs, in out_sr: list of (attributes, shapely geometry)."""
        check_source_crs(out_sr)
        feats, seen = [], set()
        for i in range(0, len(oids), self.batch):
            chunk = oids[i:i + self.batch]
            cache = self.cache_dir / f'batch_{i // self.batch:05d}.json' if self.cache_dir else None
            if cache and cache.exists():
                body = cache.read_bytes()
                obj = json.loads(body)
            else:
                obj, body = self._query({'objectIds': ','.join(map(str, chunk)), 'outFields': out_fields,
                                         'outSR': out_sr, 'returnGeometry': 'true'})
                if obj.get('exceededTransferLimit'):
                    raise RuntimeError(f'{self.url}: exceededTransferLimit inside an OID batch; lower the batch')
                if cache:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_bytes(body)
            got_sr = (obj.get('spatialReference') or {})
            got = got_sr.get('latestWkid') or got_sr.get('wkid')
            if got is not None and int(got) != int(out_sr):
                raise RuntimeError(f'{self.url}: asked outSR {out_sr}, got {got}')
            self.pulls.append(pull_entry(self.url + '/query', {'batch': i // self.batch, 'outSR': out_sr},
                                         body, len(obj.get('features', []))))
            for f in obj.get('features', []):
                a = f.get('attributes', {})
                oid = a.get(self.oid_field)
                if oid in seen:
                    continue
                seen.add(oid)
                feats.append((a, esri_to_shapely(f.get('geometry'), self.geometry_type)))
        if seen != set(oids):
            raise RuntimeError(f'{self.url}: fetched {len(seen)} unique OIDs, expected {len(oids)}')
        return feats


def requests_http(timeout=120, retries=5):
    """Real HTTP for ArcGIS/PS: GET for metadata, POST for queries, a real User-Agent,
    exponential backoff from 30 s on 429/5xx."""
    import requests
    s = requests.Session()
    s.headers['User-Agent'] = USER_AGENT

    def http(method, url, params):
        for attempt in range(retries):
            try:
                r = (s.get(url, params=params, timeout=timeout) if method == 'GET'
                     else s.post(url, data=params, timeout=timeout))
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f'HTTP {r.status_code}')
                r.raise_for_status()
                return r.content
            except Exception as e:
                if attempt == retries - 1:
                    raise
                wait = backoff_delay(attempt)
                print(f'  {url}: {e}; retry in {wait:.0f} s', flush=True)
                time.sleep(wait)
    return http


# =============================================================================================
# Overpass (real UA, backoff from 30 s, refuse remark / missing elements)
# =============================================================================================

OVERPASS_ENDPOINT = 'https://overpass-api.de/api/interpreter'


def backoff_delay(attempt, base=30.0, cap=960.0):
    """Exponential backoff from 30 s (Jon's Overpass rule), capped.

    >>> [backoff_delay(i) for i in range(6)]
    [30.0, 60.0, 120.0, 240.0, 480.0, 960.0]
    """
    return min(cap, base * 2 ** attempt)


def overpass_problem(payload):
    """Why an Overpass payload can't be trusted, or None. A 200 is trusted only with
    `elements` and no `remark` (position_check.validate_osm_payload, minus its non-empty rule,
    because an empty tile is legitimate).

    >>> overpass_problem({'elements': []}) is None
    True
    >>> overpass_problem({'elements': [], 'remark': 'runtime error: timeout'})
    'Overpass remark: runtime error: timeout'
    >>> overpass_problem({'osm3s': {}})
    'no elements key in the response'
    """
    if not isinstance(payload, dict) or 'elements' not in payload:
        return 'no elements key in the response'
    if payload.get('remark'):
        return f"Overpass remark: {payload['remark']}"
    return None


def overpass_post(query, post=None, sleep=time.sleep, max_attempts=6):
    """POST one Overpass query; returns (payload, raw bytes). `post(query) -> (status, bytes)`
    is injectable for selftest. Retries 429/502/504 and 'at capacity' with backoff; a payload
    with a remark is a failure, never a result."""
    if post is None:
        import requests

        def post(q):
            r = requests.post(OVERPASS_ENDPOINT, data={'data': q}, timeout=300,
                              headers={'User-Agent': USER_AGENT})
            return r.status_code, r.content
    last = None
    for attempt in range(max_attempts):
        status, body = post(query)
        if status == 200:
            try:
                payload = json.loads(body)
            except ValueError:
                payload = None
            problem = overpass_problem(payload)
            if problem is None:
                return payload, body
            last = problem
        else:
            last = f'HTTP {status}'
        if status not in (200, 429, 502, 503, 504) and b'capacity' not in (body or b''):
            raise RuntimeError(f'Overpass refused: {last}')
        sleep(backoff_delay(attempt))
    raise RuntimeError(f'Overpass failed after {max_attempts} attempts: {last}')


def overpass_tiles(bbox, tile_deg=0.05):
    """Split (min_lng, min_lat, max_lng, max_lat) into tiles for `way[highway](bbox)` queries.

    >>> len(overpass_tiles((0, 0, 0.12, 0.05)))
    3
    """
    x0, y0, x1, y1 = bbox
    out = []
    y = y0
    while y < y1:
        x = x0
        while x < x1:
            out.append((x, y, min(x + tile_deg, x1), min(y + tile_deg, y1)))
            x += tile_deg
        y += tile_deg
    return out


def fetch_osm_ways(bbox, cache_dir, post=None, sleep=time.sleep):
    """All highway ways in bbox, tiled, `out geom` (tags + geometry), de-duplicated by id.
    Each tile is cached; the manifest records osm3s.timestamp_osm_base per tile."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ways, pulls = {}, []
    for i, (x0, y0, x1, y1) in enumerate(overpass_tiles(bbox)):
        q = f'[out:json][timeout:180];way["highway"]({y0},{x0},{y1},{x1});out geom;'
        f = cache_dir / f'tile_{i:04d}.json'
        if f.exists():
            body = f.read_bytes()
            payload = json.loads(body)
            if overpass_problem(payload):
                raise RuntimeError(f'cached tile {f} is unusable')
        else:
            payload, body = overpass_post(q, post=post, sleep=sleep)
            f.write_bytes(body)
        pulls.append(pull_entry(OVERPASS_ENDPOINT, {'query': q}, body, len(payload['elements']),
                                {'timestamp_osm_base': (payload.get('osm3s') or {}).get('timestamp_osm_base')}))
        for el in payload['elements']:
            if el.get('type') == 'way' and el.get('geometry'):
                ways[int(el['id'])] = {'tags': el.get('tags', {}),
                                       'coords': [(p['lon'], p['lat']) for p in el['geometry']]}
    return ways, pulls


# =============================================================================================
# Edges, faces, intervals
# =============================================================================================

def load_ps_streets(path):
    """PS /v3/api/streets geojson -> {edge_id: dict} with lng/lat coords and the fields the
    filters need."""
    g = read_json(path)
    out = {}
    for ft in g['features']:
        p = ft['properties']
        if ft['geometry']['type'] != 'LineString':
            continue
        eid = int(p['street_edge_id'])
        out[eid] = {'coords': [tuple(c[:2]) for c in ft['geometry']['coordinates']],
                    'status': p.get('status'), 'way_type': p.get('way_type'),
                    'osm_way_id': p.get('osm_way_id'), 'osm_ways': p.get('osm_ways') or [],
                    'region_id': p.get('region_id'), 'region_name': p.get('region_name')}
    assert_unique(list(out), 'street_edge_id')
    return out


def trim_m(length_m, trim=SQL_TRIM_M):
    """Corner trim: min(10 m, L/4) (SDOT 3.5).

    >>> trim_m(100), trim_m(20)
    (10.0, 5.0)
    """
    return float(min(trim, length_m / 4))


def chord_ratio(line):
    """Chord / length: 1 for a straight edge; below CURVED_CHORD_RATIO counts as curved."""
    return line.length and math.dist(line.coords[0], line.coords[-1]) / line.length


def cross_sign(ax, ay, bx, by, px, py):
    """Sign of (b - a) x (p - a): +1 = p left of a->b (#5222 'left').

    >>> cross_sign(0, 0, 1, 0, 0.5, 1)   # north of an eastbound edge = left
    1
    >>> cross_sign(0, 0, 1, 0, 0.5, -1)
    -1
    """
    v = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    return (v > 0) - (v < 0)


def side_name(sign):
    return 'left' if sign > 0 else 'right' if sign < 0 else None


def union_intervals(iv):
    """Union of [lo, hi] intervals.

    >>> union_intervals([(0, 2), (1, 3), (5, 6)])
    [(0, 3), (5, 6)]
    """
    out = []
    for lo, hi in sorted(iv):
        if hi <= lo:
            continue
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def clip_intervals(iv, lo, hi):
    """Example:

    >>> clip_intervals([(0, 3), (5, 12)], 2, 10)
    [(2, 3), (5, 10)]
    """
    return [(max(a, lo), min(b, hi)) for a, b in iv if min(b, hi) > max(a, lo)]


def bridge_gaps(iv, gap_m):
    """Join intervals separated by at most gap_m (driveways). Input must be a union.

    >>> bridge_gaps([(0, 10), (16, 30), (40, 50)], 8)
    [(0, 30), (40, 50)]
    >>> bridge_gaps([(0, 10), (16, 30)], 0)
    [(0, 10), (16, 30)]
    """
    out = []
    for lo, hi in iv:
        if out and lo - out[-1][1] <= gap_m:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def covered(iv):
    return float(sum(b - a for a, b in iv))


def classify_truth3(built, unimp):
    """study.sql truth3 at its primary thresholds.

    >>> classify_truth3(0.85, 0), classify_truth3(0.5, 0), classify_truth3(0.05, 0.6), classify_truth3(0.05, 0.1)
    ('full', 'partial', 'none', 'unknown')
    """
    if built >= SQL_FULL_THR:
        return 'full'
    if built >= SQL_NONE_THR:
        return 'partial'
    if unimp >= SQL_UNIMP_THR:
        return 'none'
    return 'unknown'


def classify_whole_face(built, absent_evidence):
    """Plan 2.1 whole-face class.

    >>> [classify_whole_face(*a) for a in ((0.95, 0), (0.05, 0.7), (0.5, 0), (0.05, 0.2))]
    ['full_present', 'full_absent', 'partial', 'unknown']
    """
    if built >= FULL_PRESENT:
        return 'full_present'
    if built < FULL_ABSENT and absent_evidence >= ABSENT_EVIDENCE:
        return 'full_absent'
    if FULL_ABSENT <= built < FULL_PRESENT:
        return 'partial'
    return 'unknown'


def face_class(v):
    """Whole-face class of a recipe output, honouring the side-ambiguous flag.

    Example:

    >>> face_class({'built_frac': 1.0, 'unimproved_frac': 0, 'side_ambiguous': True})
    'unknown'
    """
    if v.get('side_ambiguous'):
        return 'unknown'
    return classify_whole_face(v['built_frac'], v['unimproved_frac'])


# --- the study.sql port (G1 parity) -----------------------------------------------------------

def sql_pairs(edge, unit, corridor_m=SQL_CORRIDOR_M, end_m=SQL_END_M, edge_m=None, to_m=None):
    """study.sql sp_pair for one (edge, unit). Returns (side, flo, fhi) in edge fractions, or
    None when a filter drops the pair.

    Faithful to the SQL: `edge` and `unit` are in the frame the SQL located fractions in
    (lon/lat for the G1 parity run: ST_LineLocatePoint on 4326 geometry is planar in degrees,
    which stretches E-W against N-S on curved edges); distances are metric, through `edge_m`
    (the metric edge) and `to_m` (a point transform). With both omitted the frame is metric.

    The unit is clipped between the points where the edge's ends locate on it; the side is
    the cross sign against the edge tangent over fmid +- 0.02 of the edge; filters: midpoint
    within corridor_m, both ends within end_m, clip >= 5 m, projected overlap >= 5 m.

    >>> from shapely.geometry import LineString
    >>> e = LineString([(0, 0), (100, 0)])
    >>> sql_pairs(e, LineString([(-20, 6), (120, 6)]))
    ('left', 0.0, 1.0)
    >>> sql_pairs(e, LineString([(10, -8), (60, -8)]))[0]
    'right'
    >>> sql_pairs(e, LineString([(10, 25), (60, 25)])) is None     # midpoint beyond 20 m
    True
    """
    from shapely.ops import substring
    edge_m = edge if edge_m is None else edge_m
    to_m = to_m or (lambda p: p)
    g1 = unit.project(_pt(edge.coords[0]), normalized=True)
    g2 = unit.project(_pt(edge.coords[-1]), normalized=True)
    if g1 == g2:
        return None
    c = substring(unit, min(g1, g2), max(g1, g2), normalized=True)
    if c.is_empty or _line_len_m(c, to_m) < SQL_MIN_CLIP_M:
        return None
    mid = c.interpolate(0.5, normalized=True)
    if edge_m.distance(to_m(mid)) > corridor_m:
        return None
    s, t = _pt(c.coords[0]), _pt(c.coords[-1])
    if max(edge_m.distance(to_m(s)), edge_m.distance(to_m(t))) > end_m:
        return None
    f1, f2 = edge.project(s, normalized=True), edge.project(t, normalized=True)
    flo, fhi = min(f1, f2), max(f1, f2)
    if (fhi - flo) * edge_m.length < SQL_MIN_OVERLAP_M:
        return None
    fmid = edge.project(mid, normalized=True)
    a, b, m = (to_m(edge.interpolate(max(fmid - SQL_TANGENT_FRAC, 0), normalized=True)),
               to_m(edge.interpolate(min(fmid + SQL_TANGENT_FRAC, 1), normalized=True)), to_m(mid))
    sign = cross_sign(a.x, a.y, b.x, b.y, m.x, m.y)
    if sign == 0:
        return None
    return side_name(sign), flo, fhi


def _line_len_m(line, to_m):
    from shapely.geometry import LineString
    return LineString([(q.x, q.y) for q in (to_m(_pt(c)) for c in line.coords)]).length


def _pt(c):
    from shapely.geometry import Point
    return Point(c[0], c[1])


# --- the plan recipe (Houston; G1 run b) -------------------------------------------------------

def plan_pieces(edge, line, corridor_m=SQL_CORRIDOR_M, max_deg=PARALLEL_MAX_DEG, min_overlap_m=SQL_MIN_OVERLAP_M):
    """Plan 2.3 line recipe for one (edge, sidewalk line), both metric. Clip the line to the
    edge's flat-capped corridor FIRST, split each clipped piece into 2-vertex segments, and
    keep a segment if it runs within max_deg of the nearest edge segment (undirected). Each
    clipped piece gets ONE side (plan 2.3: side per clipped piece, against the local edge
    segment): the length-weighted majority of its kept segments' local cross signs. Local
    signs keep curves and cul-de-sacs from flipping; one side per piece keeps a sidewalk
    line that drifts across a mis-registered centerline from being split between faces. Returns
    [(side, lo_m, hi_m, lateral_m, seg_len_m)] along the edge, in metres; a clipped piece whose
    kept projected overlap is under min_overlap_m is dropped whole.

    >>> from shapely.geometry import LineString
    >>> e = LineString([(0, 0), (100, 0)])
    >>> [p[:3] for p in plan_pieces(e, LineString([(10, 6), (60, 6)]))]
    [('left', 10.0, 60.0)]
    >>> # an L-shaped corner wrap: the cross-street leg is not parallel and is dropped
    >>> [p[:3] for p in plan_pieces(e, LineString([(50, -6), (94, -6), (94, -19)]))]
    [('right', 50.0, 94.0)]
    """
    from shapely.geometry import LineString
    zone = edge.buffer(corridor_m, cap_style='flat')
    clipped = line.intersection(zone)
    out = []
    for piece in _lines(clipped):
        kept, ov = [], 0.0
        pc = list(piece.coords)
        for p, q in zip(pc[:-1], pc[1:]):
            seg = LineString([p, q])
            if seg.length < 1e-6:
                continue
            mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
            f = edge.project(_pt((mx, my)))
            ea, eb = _edge_segment_at(edge, f)
            if _undirected_diff(_bearing(p, q), _bearing(ea, eb)) > max_deg:
                continue
            sign = cross_sign(ea[0], ea[1], eb[0], eb[1], mx, my)
            lo, hi = sorted((edge.project(_pt(p)), edge.project(_pt(q))))
            kept.append((sign, lo, hi, edge.distance(_pt((mx, my))), seg.length))
            ov += hi - lo
        vote = sum(k[0] * k[4] for k in kept)
        if ov >= min_overlap_m and vote != 0:
            side = side_name(1 if vote > 0 else -1)
            piece_lat = weighted_median([k[3] for k in kept], [k[4] for k in kept])
            out.extend((side, lo, hi, lat, ln, piece_lat) for _, lo, hi, lat, ln in kept)
    return out


def _lines(g):
    if g.is_empty:
        return []
    if g.geom_type == 'LineString':
        return [g]
    if g.geom_type in ('MultiLineString', 'GeometryCollection'):
        return [x for x in g.geoms if x.geom_type == 'LineString' and not x.is_empty]
    return []


def _edge_segment_at(edge, dist):
    """The edge's 2-vertex segment containing distance `dist` along it."""
    c = list(edge.coords)
    acc = 0.0
    for p, q in zip(c[:-1], c[1:]):
        L = math.dist(p, q)
        if acc + L >= dist or q == c[-1]:
            return p, q
        acc += L
    return c[-2], c[-1]


def _bearing(p, q):
    return math.degrees(math.atan2(q[0] - p[0], q[1] - p[1])) % 360


def _undirected_diff(a, b):
    """Example:

    >>> _undirected_diff(10, 190), _undirected_diff(10, 50)
    (0.0, 40.0)
    """
    d = abs(a - b) % 180
    return float(min(d, 180 - d))


def _directed_diff(a, b):
    """Example:

    >>> _directed_diff(10, 190)
    180.0
    """
    d = abs(a - b) % 360
    return float(min(d, 360 - d))


def face_values(length_m, intervals_m, gap_m=0.0):
    """Coverage of the trimmed interior [t, L - t] by a union of intervals (metres along the
    edge), bridging gaps <= gap_m after trimming. Returns (frac, merged intervals).

    >>> face_values(100, [(0, 40), (46, 100)], gap_m=8)[0]
    1.0
    >>> round(face_values(100, [(0, 40), (46, 100)])[0], 3)
    0.925
    """
    t = trim_m(length_m)
    lo, hi = t, length_m - t
    iv = clip_intervals(union_intervals(intervals_m), lo, hi)
    if gap_m:
        iv = bridge_gaps(iv, gap_m)
    return (covered(iv) / (hi - lo) if hi > lo else 0.0), iv


def weighted_median(values, weights):
    """Example:

    >>> weighted_median([1, 10, 20], [1, 1, 5])
    20
    """
    if not values:
        return None
    order = sorted(zip(values, weights))
    half, acc = sum(weights) / 2, 0.0
    for v, w in order:
        acc += w
        if acc >= half:
            return v
    return order[-1][0]


# =============================================================================================
# Line-recipe faces for a set of edges and layer lines
# =============================================================================================

def line_faces(edges_m, lines_m, recipe, gap_m=0.0, edges_d=None, lines_d=None, to_m=None):
    """Per-face coverage for every edge.

    edges_m: {edge_id: metric LineString}; lines_m: [(unit_class, metric LineString)].
    recipe 'sql' = the study.sql port (gap must be 0); 'plan' = plan_pieces + gap bridging.
    For 'sql', edges_d / lines_d are the same geometries in the frame the SQL located
    fractions in (lon/lat), and to_m maps a point of that frame to metres.
    Returns {(edge_id, side): {'built_frac', 'unimproved_frac', 'far_curb', 'lateral_m'}}.
    """
    from shapely.strtree import STRtree
    if recipe == 'sql' and gap_m:
        raise ValueError('study.sql does not bridge gaps; the parity run uses gap 0')
    geoms = [g for _, g in lines_m]
    tree = STRtree(geoms)
    out = {}
    for eid, e in edges_m.items():
        L = e.length
        iv = {('left', 'built'): [], ('right', 'built'): [], ('left', 'unimproved'): [],
              ('right', 'unimproved'): []}
        lat = {'left': ([], []), 'right': ([], [])}
        ambiguous = False
        for j in tree.query(e, predicate='dwithin', distance=SQL_END_M + 15):
            cls, ln = lines_m[j]
            if recipe == 'sql':
                r = (sql_pairs(edges_d[eid], lines_d[j][1], edge_m=e, to_m=to_m) if edges_d is not None
                     else sql_pairs(e, ln))
                if r:
                    side, flo, fhi = r
                    iv[(side, cls)].append((flo * L, fhi * L))
            else:
                for side, lo, hi, lat_m, seg_len, piece_lat in plan_pieces(e, ln):
                    iv[(side, cls)].append((lo, hi))
                    if cls == 'built' and piece_lat < SIDE_AMBIGUOUS_M:
                        ambiguous = True
                    if cls == 'built':
                        lat[side][0].append(lat_m)
                        lat[side][1].append(seg_len)
        for side in ('left', 'right'):
            b, _ = face_values(L, iv[(side, 'built')], gap_m)
            u, _ = face_values(L, iv[(side, 'unimproved')], gap_m)
            med = weighted_median(*lat[side]) if recipe == 'plan' else None
            out[(eid, side)] = {'built_frac': b, 'unimproved_frac': u, 'lateral_m': med,
                                'far_curb': bool(med is not None and med > FAR_CURB_M),
                                'side_ambiguous': ambiguous}
    return out


# =============================================================================================
# In-scope filter (plan 2.1): eligibility, OSM match, bridges/tunnels, roundabouts, dual carriageways
# =============================================================================================

def eligible(st, length_m):
    """Example:

    >>> eligible({'status': 'open', 'way_type': 'residential'}, 41)
    True
    >>> eligible({'status': 'open', 'way_type': 'service'}, 100)
    False
    """
    return st.get('status') == 'open' and st.get('way_type') in ELIGIBLE_WAY_TYPES and length_m >= MIN_ELIGIBLE_M


def edge_way_ids(st):
    """OSM way ids a PS edge was imported from (osm_way_id and every osm_ways entry), with the
    share of the edge each covers.

    >>> edge_way_ids({'osm_way_id': 5, 'osm_ways': [{'osm_way_id': 5, 'street_from_frac': 0,
    ...   'street_to_frac': 0.7}, {'osm_way_id': 6, 'street_from_frac': 0.7, 'street_to_frac': 1}]})
    {5: 0.7, 6: 0.30000000000000004}
    >>> edge_way_ids({'osm_way_id': 5, 'osm_ways': [{'osm_way_id': 5, 'street_from_frac': 0, 'street_to_frac': 1},
    ...   {'osm_way_id': 7, 'street_from_frac': None, 'street_to_frac': None}]})
    {5: 1.0, 7: 0.0}
    """
    out = {}
    for w in st.get('osm_ways') or []:
        wid = int(w['osm_way_id'])
        lo, hi = w.get('street_from_frac', 0), w.get('street_to_frac', 1)
        # PS lists some ways with null fractions (no recorded overlap): a candidate with share 0
        out[wid] = out.get(wid, 0) + (0.0 if lo is None or hi is None else float(hi) - float(lo))
    if st.get('osm_way_id') and int(st['osm_way_id']) not in out:
        out[int(st['osm_way_id'])] = 1.0 if not out else 0.0
    return out


def tag_drop_reason(tags):
    """Why a way's tags put an edge out of scope, or None.

    >>> tag_drop_reason({'bridge': 'yes'}), tag_drop_reason({'bridge': 'no'})
    ('bridge', None)
    >>> tag_drop_reason({'tunnel': 'building_passage'}), tag_drop_reason({'junction': 'circular'})
    ('tunnel', 'roundabout')
    """
    for k in ('bridge', 'tunnel'):
        if k in tags and tags[k] != 'no':
            return k
    if tags.get('junction') in ('roundabout', 'circular'):
        return 'roundabout'
    return None


def oneway_dir(tags):
    """+1 forward, -1 reversed, 0 two-way.

    >>> oneway_dir({'oneway': 'yes'}), oneway_dir({'oneway': '-1'}), oneway_dir({})
    (1, -1, 0)
    """
    v = tags.get('oneway')
    if v in ('yes', 'true', '1'):
        return 1
    if v in ('-1', 'reverse'):
        return -1
    return 0


def dual_carriageway_ways(ways_m):
    """OSM way ids that belong to a dual carriageway, by geometry (plan 2.1): two oneway ways
    of any type, same name, travel directions > 150 deg apart, within 40 m, the shorter
    overlapping the other along >= 50% of its length (so end-to-end ways never pair).

    ways_m: {way_id: {'tags': {...}, 'line': metric LineString}}.

    >>> from shapely.geometry import LineString
    >>> w = {1: {'tags': {'name': 'A', 'oneway': 'yes'}, 'line': LineString([(0, 0), (200, 0)])},
    ...      2: {'tags': {'name': 'A', 'oneway': 'yes'}, 'line': LineString([(200, 20), (0, 20)])},
    ...      3: {'tags': {'name': 'A', 'oneway': '-1'}, 'line': LineString([(0, 60), (200, 60)])},
    ...      4: {'tags': {'name': 'A', 'oneway': 'yes'}, 'line': LineString([(200, 0), (400, 0)])}}
    >>> sorted(dual_carriageway_ways(w))   # 3 (oneway=-1) travels the same way as 2; 4 is end-to-end with 1
    [1, 2]
    """
    by_name = defaultdict(list)
    for wid, w in ways_m.items():
        d = oneway_dir(w['tags'])
        if d and w['tags'].get('name'):
            by_name[w['tags']['name']].append(wid)
    paired = set()
    for name, ids in by_name.items():
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if _dual_pair(ways_m[a], ways_m[b]):
                    paired.update((a, b))
    return paired


def _dual_pair(wa, wb):
    la, lb = wa['line'], wb['line']
    if la.distance(lb) > DUAL_MAX_M:
        return False
    short, long_, ws, wl = (la, lb, wa, wb) if la.length <= lb.length else (lb, la, wb, wa)
    ds, dl = oneway_dir(ws['tags']), oneway_dir(wl['tags'])
    n = max(2, int(short.length // DUAL_SAMPLE_M) + 1)
    hit = 0
    for k in range(n):
        d = short.length * k / (n - 1)
        p = short.interpolate(d)
        if long_.distance(p) > DUAL_MAX_M:
            continue
        bs = _local_bearing(short, d) + (180 if ds < 0 else 0)
        bl = _local_bearing(long_, long_.project(p)) + (180 if dl < 0 else 0)
        if _directed_diff(bs % 360, bl % 360) > DUAL_MIN_DEG:
            hit += 1
    return hit / n >= DUAL_MIN_OVERLAP


def _local_bearing(line, d, h=5.0):
    a = line.interpolate(max(d - h, 0))
    b = line.interpolate(min(d + h, line.length))
    return _bearing((a.x, a.y), (b.x, b.y))


def in_scope_frame(streets, edges_m, ways, tf):
    """Apply eligibility + the in-scope rules to a city's PS streets.

    streets: load_ps_streets output; edges_m: {edge_id: metric LineString}; ways:
    fetch_osm_ways output (lng/lat); tf: lng/lat -> metric transformer.
    Returns (rows, report). Each row: edge_id, keep (bool), reason, matched_way, match
    ('direct' | 'spatial' | None). Asserts the direct-hit rate >= 95% over eligible edges.
    """
    from shapely.geometry import LineString
    from shapely.strtree import STRtree
    ways_m = {wid: {'tags': w['tags'], 'line': to_metric(LineString(w['coords']), tf)}
              for wid, w in ways.items() if len(w['coords']) >= 2}
    dual = dual_carriageway_ways(ways_m)
    ids = list(ways_m)
    tree = STRtree([ways_m[i]['line'] for i in ids])
    rows, n_elig, n_direct = [], 0, 0
    reasons = Counter()
    for eid, st in sorted(streets.items()):
        e = edges_m[eid]
        if not eligible(st, e.length):
            rows.append({'edge_id': eid, 'keep': False, 'reason': 'ineligible', 'matched_way': None, 'match': None})
            reasons['ineligible'] += 1
            continue
        n_elig += 1
        cand = edge_way_ids(st)
        direct = [w for w in sorted(cand, key=lambda w: -cand[w]) if w in ways_m]
        if direct:
            n_direct += 1
            way, how = direct[0], 'direct'
            matched = direct
        else:
            way, how = _spatial_match(e, ids, ways_m, tree), 'spatial'
            matched = [way] if way is not None else []
        if way is None:
            rows.append({'edge_id': eid, 'keep': False, 'reason': 'unmatched', 'matched_way': None, 'match': None})
            reasons['unmatched'] += 1
            continue
        reason = None
        for w in matched:
            reason = tag_drop_reason(ways_m[w]['tags']) or ('dual_carriageway' if w in dual else None)
            if reason:
                break
        rows.append({'edge_id': eid, 'keep': reason is None, 'reason': reason or 'in_scope',
                     'matched_way': way, 'match': how})
        reasons[reason or 'in_scope'] += 1
    rate = n_direct / n_elig if n_elig else 0.0
    report = {'eligible_edges': n_elig, 'direct_hits': n_direct, 'direct_rate': rate,
              'reasons': dict(reasons), 'dual_carriageway_ways': len(dual)}
    if n_elig and rate < OSM_DIRECT_MIN:
        raise SystemExit(f'OSM direct match {rate:.3f} < {OSM_DIRECT_MIN}: fix inputs before going on ({report})')
    return rows, report


def _spatial_match(e, ids, ways_m, tree):
    """An OSM way within 5 m of the edge midpoint running within 15 deg (undirected)."""
    mid = e.interpolate(0.5, normalized=True)
    eb = _local_bearing(e, e.length / 2)
    best = None
    for j in tree.query(mid, predicate='dwithin', distance=FALLBACK_DIST_M):
        ln = ways_m[ids[j]]['line']
        if _undirected_diff(eb, _local_bearing(ln, ln.project(mid))) <= FALLBACK_DEG:
            d = ln.distance(mid)
            if best is None or d < best[0]:
                best = (d, ids[j])
    return best[1] if best else None


# =============================================================================================
# Ownership (Houston, plan 2.3 / P0-H item 4; build plan B2)
# =============================================================================================

OWN_MATCH_M, OWN_MATCH_DEG, OWN_MIN_OVERLAP = 15.0, 15.0, 0.5
HOUSTON_LINKS = 'https://geogimsms.houstontx.gov/arcgis/rest/services/DIR/LandbaseandRoads_gx/MapServer/12'


def region_boxes(streets, ids, pad_deg=0.002):
    """One lng/lat envelope per PS region over the given edges (not one outer bbox)."""
    by = defaultdict(list)
    for e in ids:
        by[streets[e]['region_id']].extend(streets[e]['coords'])
    return {r: {'xmin': min(x for x, _ in c) - pad_deg, 'ymin': min(y for _, y in c) - pad_deg,
                'xmax': max(x for x, _ in c) + pad_deg, 'ymax': max(y for _, y in c) + pad_deg}
            for r, c in sorted(by.items(), key=lambda kv: str(kv[0]))}


def match_centerline(e, cands, key='JURISDICTI'):
    """Best jurisdiction for a metric edge (build plan B2). Candidates [(attrs, metric line)];
    the edge is sampled every 5 m, and a sample is hit by a candidate within 15 m whose local
    bearing is within 15 deg (a sample counts only where its perpendicular foot lies inside the
    candidate, so line ends don't overreach). Overlap is the share of samples hit by ANY
    candidate of a jurisdiction: the City's Links are cut per block, so one PS edge usually
    spans several of them, and a single-candidate max would leave long edges unmatched.
    Returns a dict: attrs (of the candidate with most hits in the winning jurisdiction, or
    None), share, best_code / best_share (even below 50%), second_share, and ambiguous (two
    codes each >= 50%).

    Example:

    >>> from shapely.geometry import LineString
    >>> e = LineString([(0, 0), (100, 0)])
    >>> c = [({'J': 'COH'}, LineString([(-5, 3), (60, 3)])), ({'J': 'X'}, LineString([(0, 40), (100, 40)])),
    ...      ({'J': 'COH'}, LineString([(55, 2), (140, 2)]))]
    >>> m = match_centerline(e, c, key='J')
    >>> m['attrs']['J'], m['share'], m['ambiguous']
    ('COH', 1.0, False)
    >>> m = match_centerline(e, c[:1], key='J')     # one block piece alone covers 57%
    >>> m['share'], m['best_code']
    (0.5714, 'COH')
    """
    n = max(2, int(e.length // 5) + 1)
    pts = [e.interpolate(e.length * k / (n - 1)) for k in range(n)]
    by_code = defaultdict(set)
    per_cand = Counter()
    code_of = key if callable(key) else (lambda a: (a.get(key) or '').strip() or 'BLANK')
    for ci, (attrs, ln) in enumerate(cands):
        code = code_of(attrs)
        for k, p in enumerate(pts):
            t = ln.project(p)
            if 0 < t < ln.length and ln.distance(p) <= OWN_MATCH_M and _undirected_diff(
                    _local_bearing(e, e.length * k / (n - 1)), _local_bearing(ln, ln.project(p))) <= OWN_MATCH_DEG:
                by_code[code].add(k)
                per_cand[ci] += 1
    shares = sorted(((round(len(v) / n, 4), c) for c, v in by_code.items()), reverse=True)
    best_share, best_code = shares[0] if shares else (0.0, None)
    second = shares[1][0] if len(shares) > 1 else 0.0
    attrs = None
    if best_share >= OWN_MIN_OVERLAP:
        ci = max((i for i in per_cand if code_of(cands[i][0]) == best_code),
                 key=lambda i: per_cand[i])
        attrs = cands[ci][0]
    return {'attrs': attrs, 'share': best_share if attrs else 0.0, 'best_code': best_code,
            'best_share': best_share, 'second_share': second,
            'ambiguous': bool(attrs and second >= OWN_MIN_OVERLAP),
            'shares': {c: s for s, c in shares}}


OWN_KEEP_CLASSES = ('LOCAL', 'MAJOR')


def ownership_pool(attrs):
    """Disjoint Links pools for the Houston keep rule (B2 round 2, Neon): KEEP = COH and
    ROAD_CLASS LOCAL|MAJOR; COH_EXCLUDED = COH, any other class; OTHER = any other code.

    >>> ownership_pool({'JURISDICTI': 'COH', 'ROAD_CLASS': 'MAJOR'}), ownership_pool({'JURISDICTI': 'COH', 'ROAD_CLASS': 'RAMP'})
    ('KEEP', 'COH_EXCLUDED')
    >>> ownership_pool({'JURISDICTI': 'COH-TxDOT', 'ROAD_CLASS': 'FRONTAGE'}), ownership_pool({'JURISDICTI': None})
    ('OTHER', 'OTHER')
    """
    if (attrs.get('JURISDICTI') or '').strip() != 'COH':
        return 'OTHER'
    return 'KEEP' if (attrs.get('ROAD_CLASS') or '').strip() in OWN_KEEP_CLASSES else 'COH_EXCLUDED'


def pool_verdict(shares):
    """KEEP iff the KEEP pool covers >= 50% of samples and neither excluded pool does.

    >>> pool_verdict({'KEEP': 0.9}), pool_verdict({'KEEP': 0.9, 'COH_EXCLUDED': 0.6}), pool_verdict({'KEEP': 0.3})
    ('KEEP', 'AMBIGUOUS', 'UNMATCHED')
    >>> pool_verdict({'OTHER': 0.8})
    'OTHER'
    """
    hit = sorted(p for p, v in shares.items() if v >= OWN_MIN_OVERLAP)
    if not hit:
        return 'UNMATCHED'
    return hit[0] if len(hit) == 1 else 'AMBIGUOUS'


def cmd_ownership(args):
    """Pull the City centerline Links layer over per-region boxes of the PS frame and match
    each open PS edge to it; writes ownership.csv (edge_id, jurisdiction, share) + manifest.
    Read-only; the rule built on it is decided with Jon (build plan B2)."""
    from shapely.geometry import LineString
    from shapely.strtree import STRtree
    city = args.city
    tf = transformer('EPSG:4326', CITY_CRS[city])
    streets = load_ps_streets(args.streets)
    ids = sorted(e for e, st in streets.items() if st['status'] == 'open')
    lay = ArcGISLayer(args.url, requests_http(), cache_dir=Path(args.work) / 'links_batches')
    check_source_crs(lay.wkid)
    oids = set()
    for r, box in region_boxes(streets, ids).items():
        oids.update(lay.object_ids(geometry=box, in_sr=4326))
    oids = sorted(oids)
    utm = int(CITY_CRS[city].split(':')[1])
    feats = lay.fetch(oids, utm, out_fields='*')
    lines = [(a, ln) for a, g in feats if g is not None for ln in _lines(g)]   # multi-path polylines too
    tree = STRtree([g for _, g in lines])
    rows = []
    for e in ids:
        em = to_metric(LineString(streets[e]['coords']), tf)
        cands = [lines[j] for j in tree.query(em, predicate='dwithin', distance=OWN_MATCH_M)]
        m = match_centerline(em, cands)
        a = m['attrs']
        code = None if a is None else ('AMBIGUOUS' if m['ambiguous'] else (a.get('JURISDICTI') or '').strip() or 'BLANK')
        near = min((ln.distance(em) for _, ln in cands), default=None)
        pm = match_centerline(em, cands, key=ownership_pool)['shares']
        rows.append({'edge_uid': edge_uid(city, e), 'edge_id': e, 'way_type': streets[e]['way_type'],
                     'length_m': round(em.length, 1), 'region_id': streets[e]['region_id'],
                     'jurisdiction': code, 'road_class': None if a is None else a.get('ROAD_CLASS'),
                     'share': m['share'], 'best_code': m['best_code'], 'best_share': m['best_share'],
                     'second_share': m['second_share'], 'pool': pool_verdict(pm),
                     'pool_keep': pm.get('KEEP', 0.0), 'pool_coh_excluded': pm.get('COH_EXCLUDED', 0.0),
                     'pool_other': pm.get('OTHER', 0.0),
                     'nearest_centerline_m': None if near is None else round(near, 1)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'ownership.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tab = Counter((r['jurisdiction'] or 'UNMATCHED', r['way_type']) for r in rows)
    layer_codes = Counter(f"{(a.get('JURISDICTI') or '').strip() or 'BLANK'}|{a.get('ROAD_CLASS')}" for a, _ in feats)
    write_json(out / 'ownership.json', {
        'url': args.url, 'oids': len(oids), 'lines': len(lines),
        'null_geometries': sum(g is None for _, g in feats), 'edges': len(rows),
        'match_rule': {'within_m': OWN_MATCH_M, 'deg': OWN_MATCH_DEG, 'min_share': OWN_MIN_OVERLAP,
                       'overlap': 'union of same-jurisdiction Links per 5 m sample'},
        'by_jurisdiction_way_type': {f'{j}|{w}': n for (j, w), n in sorted(tab.items())},
        'by_pool': dict(Counter(r['pool'] for r in rows)),
        'kept_by_jurisdiction_with_excluded_overlap': sum(1 for r in rows if r['pool'] == 'KEEP'
                                                          and (r['pool_coh_excluded'] or r['pool_other'])),
        'provisional_pending_b2_ratification': True,
        'by_jurisdiction_road_class': dict(Counter(f"{r['jurisdiction'] or 'UNMATCHED'}|{r['road_class']}" for r in rows)),
        'layer_jurisdiction_road_class': dict(sorted(layer_codes.items())),
        'layer_fields': [{'name': f.get('name'), 'type': f.get('type'), 'alias': f.get('alias')}
                         for f in lay.meta.get('fields', [])],
        'layer_coded_domains': lay.coded_domains(),
        'pulls': lay.pulls, 'run': run_manifest(sys.argv)})
    for (j, w), n in sorted(tab.items(), key=lambda kv: -kv[1]):
        print(f'  {j:10s} {w:12s} {n}')


NAME_AUDIT_WORDS = ('frontage', 'feeder', 'freeway', 'ramp', 'service', 'access', 'parkway', 'highway', 'loop')
PRIVATE_KEYS = ('access', 'vehicle', 'motor_vehicle')
PRIVATE_VALUES = ('private', 'no')


def apply_ownership(rows, own, keep_codes, road_classes=None, road_class=None):
    """Add the ownership verdict to in_scope_frame rows (build plan B2). `own` maps edge_id ->
    jurisdiction code ('' or None = unmatched); an edge is kept only if it was in scope AND its
    code is in keep_codes. An in-scope eligible edge missing from `own` refuses (the ownership
    pull must cover the frame). With road_classes, the matched ROAD_CLASS (road_class: edge_id ->
    class) must also be in it (B2 round 2: frontage RAMPs coded COH are dropped). Rows gain
    'ownership' (code, or code|class when the class fails) and 'ownership_keep'.

    >>> rows = [{'edge_id': 1, 'keep': True, 'reason': 'in_scope'},
    ...         {'edge_id': 2, 'keep': True, 'reason': 'in_scope'},
    ...         {'edge_id': 3, 'keep': False, 'reason': 'ineligible'}]
    >>> out = apply_ownership(rows, {1: 'COH', 2: ''}, {'COH'})
    >>> [(r['edge_id'], r['keep'], r['ownership'], r['reason']) for r in out]
    [(1, True, 'COH', 'in_scope'), (2, False, 'UNMATCHED', 'ownership'), (3, False, None, 'ineligible')]
    >>> out = apply_ownership(rows[:1], {1: 'COH'}, {'COH'}, {'LOCAL', 'MAJOR'}, {1: 'RAMP'})
    >>> [(r['keep'], r['ownership'], r['reason']) for r in out]
    [(False, 'COH|RAMP', 'ownership')]
    """
    out = []
    for r in rows:
        r = dict(r)
        if r['reason'] == 'ineligible':
            r['ownership'], r['ownership_keep'] = None, None
        else:
            if r['edge_id'] not in own:
                raise SystemExit(f"edge {r['edge_id']} is eligible but has no ownership row")
            code = own[r['edge_id']] or 'UNMATCHED'
            ok = code in keep_codes
            if ok and road_classes is not None and road_class.get(r['edge_id']) not in road_classes:
                ok, code = False, f"{code}|{road_class.get(r['edge_id'])}"
            r['ownership'], r['ownership_keep'] = code, ok
            if r['keep'] and not r['ownership_keep']:
                r['keep'], r['reason'] = False, 'ownership'
        out.append(r)
    return out


def cmd_frame(args):
    """B1/B2 freeze: eligibility + OSM in-scope filter (+ ownership) over a city's open PS edges.
    Writes frame.csv (edge_uid, edge_id, way_type, length_m, region_id, keep, reason, ownership,
    matched_way, match) and frame.json (counts, rule provenance, Overpass pulls, run manifest).
    frame.csv is what `whole_face.py city-qc --frame` reads."""
    from shapely.geometry import LineString
    city = args.city
    tf = transformer('EPSG:4326', CITY_CRS[city])
    streets = load_ps_streets(args.streets)
    streets = {e: st for e, st in streets.items() if st['status'] == 'open'}
    edges_m = {e: to_metric(LineString(st['coords']), tf) for e, st in streets.items()}
    boxes = region_boxes(streets, sorted(streets))
    bbox = (min(b['xmin'] for b in boxes.values()), min(b['ymin'] for b in boxes.values()),
            max(b['xmax'] for b in boxes.values()), max(b['ymax'] for b in boxes.values()))
    ways, pulls = fetch_osm_ways(bbox, Path(args.work) / 'overpass')
    rows, report = in_scope_frame(streets, edges_m, ways, tf)
    rule = None
    if args.ownership:
        own = {int(r['edge_id']): (r[args.ownership_column] or '').strip()
               for r in csv.DictReader(open_text(args.ownership))}
        keep_codes = set(args.ownership_keep.split(','))
        rcs = set(args.road_classes.split(',')) if args.road_classes else None
        rclass = {int(r['edge_id']): r['road_class'] for r in csv.DictReader(open_text(args.ownership))}
        rows = apply_ownership(rows, own, keep_codes, rcs, rclass)
        rule = {'column': args.ownership_column, 'keep_codes': sorted(keep_codes),
                'road_classes': sorted(rcs) if rcs else None,
                'drop_private': args.drop_private, 'decided_by': args.ownership_decided_by,
                'ownership_csv_sha256': sha256_file(args.ownership)}
    access_log = Counter()
    for r in rows:
        tags = ways.get(r['matched_way'], {}).get('tags', {}) if r['matched_way'] is not None else {}
        vals = {k: tags.get(k) for k in PRIVATE_KEYS if tags.get(k)}
        if r['keep']:
            access_log.update(f'{k}={v}' for k, v in vals.items())
            if tags.get('ownership'):
                access_log[f"ownership={tags['ownership']}"] += 1
        # B2 round 2 (Neon): recorded under the ownership step, Houston only
        if args.drop_private and r['keep'] and any(v in PRIVATE_VALUES for v in vals.values()):
            r['keep'], r['reason'] = False, 'osm_private'
    for r in rows:
        st = streets[r['edge_id']]
        tags = ways.get(r['matched_way'], {}).get('tags', {}) if r['matched_way'] is not None else {}
        r.update({'osm_ref': tags.get('ref'), 'osm_name': tags.get('name'), 'osm_access': tags.get('access')})
        r.update({'edge_uid': edge_uid(city, r['edge_id']), 'way_type': st['way_type'],
                  'length_m': round(edges_m[r['edge_id']].length, 1), 'region_id': st['region_id']})
    assert_unique([r['edge_uid'] for r in rows], 'edge_uid')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ['edge_uid', 'edge_id', 'way_type', 'length_m', 'region_id', 'keep', 'reason', 'ownership',
            'matched_way', 'match', 'osm_ref', 'osm_name', 'osm_access']
    with open(out / 'frame.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    tab = Counter((r['reason'], r.get('ownership') or '-') for r in rows)
    write_json(out / 'frame.json', {
        'city': city, 'open_edges': len(rows), 'kept': sum(r['keep'] for r in rows),
        'kept_km': round(sum(r['length_m'] for r in rows if r['keep']) / 1000, 2),
        'in_scope_report': report, 'ownership_rule': rule, 'osm_access_tags_on_kept_before_drop': dict(access_log),
        'provisional_pending_b2_ratification': bool(args.ownership),
        'by_reason_ownership': {f'{a}|{b}': n for (a, b), n in sorted(tab.items())},
        'kept_by_way_type': dict(Counter(r['way_type'] for r in rows if r['keep'])),
        'kept_with_osm_ref': dict(Counter(f"{r['way_type']}|{r['osm_ref']}" for r in rows if r['keep'] and r['osm_ref'])),
        'kept_name_audit_report_only': [
            {k: r[k] for k in ('edge_id', 'way_type', 'length_m', 'osm_name')} for r in rows
            if r['keep'] and r['osm_name'] and any(w in r['osm_name'].lower() for w in NAME_AUDIT_WORDS)],
        'kept_with_osm_access': dict(Counter(f"{r['way_type']}|{r['osm_access']}" for r in rows
                                             if r['keep'] and r['osm_access'])),
        'frame_csv_sha256': sha256_file(out / 'frame.csv'), 'streets_sha256': sha256_file(args.streets),
        'overpass_pulls': pulls, 'run': run_manifest(sys.argv, frozen=args.frozen)})
    print(f'frame {city}: {len(rows)} open edges, kept {sum(r["keep"] for r in rows)}; '
          f'direct OSM rate {report["direct_rate"]:.3f}')
    for (a, b), n in sorted(tab.items(), key=lambda kv: -kv[1]):
        print(f'  {a:18s} {b:10s} {n}')


# =============================================================================================
# Pulls with manifests: PS streets (any city) and DC Planimetrics (build plan B1 / C1)
# =============================================================================================

PS_SERVERS = {'dc': 'https://sidewalk-dc.cs.washington.edu', 'houston': 'https://sidewalk-houston.cs.washington.edu'}
PS_STREETS_API = '/v3/api/streets?filetype=geojson&utm_source=team'
DC_PLANIMETRICS = 'https://maps2.dcgis.dc.gov/DCGIS/rest/services/DCGIS_DATA/Planimetrics_{year}/MapServer/{layer}'
DC_YEARS = (2019, 2021, 2023)
DC_LAYERS = {'sidewalks': 11, 'roads': 10, 'obstructed': 7}
# layer ids move between services; read from each year's MapServer listing (2026-12-19)
DC_LAYER_IDS = {2010: {'sidewalks': 10, 'roads': 9, 'obstructed': 7},
                2013: {'sidewalks': 9, 'roads': 8, 'obstructed': 7},
                2015: {'sidewalks': 13, 'roads': 9, 'obstructed': 8},
                2017: {'sidewalks': 11, 'roads': 10, 'obstructed': 7}}
for _y in DC_YEARS:
    DC_LAYER_IDS[_y] = dict(DC_LAYERS)


def _years(arg):
    return tuple(int(y) for y in arg.split(',')) if arg else DC_YEARS


def cmd_streets(args):
    """Pull a city's PS /v3/api/streets geojson (every status) with a manifest entry."""
    url = PS_SERVERS[args.city] + PS_STREETS_API
    body = requests_http(timeout=600)('GET', url, {})
    g = json.loads(body)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(body)
    n = len(g['features'])
    write_json(out.with_suffix('.manifest.json'), {'pull': pull_entry(url, {}, body, n),
                                                   'status': dict(Counter(f['properties'].get('status') for f in g['features'])),
                                                   'run': run_manifest(sys.argv)})
    print(f'streets {args.city}: {n} edges -> {out}')


def domain_diff(doms):
    """Coded-domain parity across vintages: {field: {code: {year: name}}} for every code whose
    name differs or that is missing in some year.

    >>> domain_diff({2019: {'F': {'1': 'a'}}, 2023: {'F': {'1': 'a', '2': 'b'}}})
    {'F': {'2': {2019: None, 2023: 'b'}}}
    """
    out = {}
    fields = sorted({f for d in doms.values() for f in d})
    for f in fields:
        codes = sorted({c for d in doms.values() for c in d.get(f, {})})
        for c in codes:
            names = {y: doms[y].get(f, {}).get(c) for y in sorted(doms)}
            if len(set(names.values())) > 1:
                out.setdefault(f, {})[c] = names
    return out


def cmd_planimetrics(args):
    """C1: pull DC Planimetrics Sidewalks (11), Roads (10), Obstructed (7) for 2019/2021/2023,
    whole city, in EPSG:26985, resumable OID batches under --work; record schema parity (coded
    domains per layer across vintages) and FEATURECODE value counts. Geometry stays in the
    batch caches, which the ray-caster reads."""
    http = requests_http()
    rep = {'layers': {}, 'parity': {}}
    years = _years(args.years)
    for name in DC_LAYERS:
        doms, vals = {}, {}
        for y in years:
            lay = ArcGISLayer(DC_PLANIMETRICS.format(year=y, layer=DC_LAYER_IDS[y][name]), http,
                              cache_dir=Path(args.work) / f'{name}_{y}', batch=500)
            check_source_crs(lay.wkid, 'metre')
            if lay.geometry_type != 'esriGeometryPolygon':
                raise SystemExit(f'{lay.url}: expected polygons, got {lay.geometry_type}')
            oids = lay.object_ids()
            fields = [f['name'] for f in lay.meta.get('fields', [])]
            want = [lay.oid_field] + [f for f in ('FEATURECODE', 'CAPTUREACTION', 'DESCRIPTION') if f in fields]
            feats = lay.fetch(oids, 26985, out_fields=','.join(want))
            doms[y] = lay.coded_domains()
            vals[y] = dict(Counter(str(a.get('FEATURECODE')) for a, _ in feats))
            rep['layers'][f'{name}_{y}'] = {'url': lay.url, 'name': lay.meta.get('name'), 'wkid': lay.wkid,
                                            'features': len(feats), 'null_geometry': sum(g is None for _, g in feats),
                                            'fields': fields, 'coded_domains': doms[y], 'featurecode_counts': vals[y],
                                            'pulls': lay.pulls}
            print(f'{name} {y}: {len(feats)} features')
        rep['parity'][name] = {'domain_diff': domain_diff(doms),
                               'codes_seen_not_in_domain': {y: sorted(set(vals[y]) - set(doms[y].get('FEATURECODE', {})))
                                                            for y in years}}
    rep['run'] = run_manifest(sys.argv)
    write_json(Path(args.out) / f"planimetrics{'_' + '_'.join(map(str, years)) if args.years else ''}.json", rep)
    print(json.dumps(rep['parity'], indent=1))


# =============================================================================================
# DC: per-face median rule (C2) and the ray-caster run (C4/C5); geometry from the C1 batch caches
# =============================================================================================

def load_planimetrics(work, layer, year, codes=None):
    """[(FEATURECODE, metric polygon)] from the C1 batch caches of one layer-vintage (EPSG:26985)."""
    out = []
    files = sorted((Path(work) / f'{layer}_{year}').glob('batch_*.json'))
    if not files:
        raise SystemExit(f'no C1 batches for {layer}_{year} under {work}')
    for f in files:
        for ft in json.loads(f.read_bytes()).get('features', []):
            code = ft.get('attributes', {}).get('FEATURECODE')
            code = int(code) if code is not None else None
            if codes is not None and code not in codes:
                continue
            g = esri_to_shapely(ft.get('geometry'), 'esriGeometryPolygon')
            if g is not None and not g.is_empty:
                out.append((code, g))
    return out


class LayerIndex:
    """STRtree over one set of polygons; `local(geom, d)` = the union of those within d of geom, so
    seams between adjacent polygons vanish (plan 2.2 dissolve, done per edge neighbourhood: every ray
    stays within 4 m snap + 42 m of its edge, so a 50 m neighbourhood holds all it can touch)."""

    def __init__(self, polys):
        from shapely.strtree import STRtree
        from shapely.geometry import Point
        self.polys = [q for _, g in polys for q in _polygonal(g)]
        self.tree = STRtree(self.polys) if self.polys else None
        if self.tree is not None:
            self.tree.query(Point(0, 0))     # build now, before any fork, so workers share it copy-on-write

    def local(self, geom, d, dissolve=True):
        """Polygons within d of geom: dissolved (carriageway: seams must vanish) or as a list (the other
        layers, whose ray intervals are merged instead, so one bad polygon can't break a union)."""
        from shapely.errors import GEOSException
        from shapely.ops import unary_union
        if self.tree is None:
            return None
        idx = self.tree.query(geom, predicate='dwithin', distance=d)
        parts = [self.polys[i] for i in idx]
        if not dissolve:
            return parts
        if not parts:
            return None
        try:
            return unary_union(parts)
        except GEOSException:
            return unary_union(parts, grid_size=1e-4)


NEIGHBOURHOOD_M = 50.0


def _polygonal(g):
    """Polygon parts only (make_valid may return a GeometryCollection with lines or points).

    >>> from shapely.geometry import GeometryCollection, LineString, box
    >>> [p.area for p in _polygonal(GeometryCollection([box(0, 0, 1, 1), LineString([(0, 0), (5, 5)])]))]
    [1.0]
    """
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    return [q for part in getattr(g, 'geoms', []) for q in _polygonal(part)]


def cmd_dc_medians(args):
    """C2: per-face median rule. Median polygons (1055/1058/1092) from the UNION of 2019/2021/2023;
    a face with one within 15 m on its side is dropped; a street with both faces dropped leaves the
    frame (frame_c2.csv keep=False, reason median_both) before city-qc. Writes faces_c2.csv + json."""
    from shapely.geometry import LineString
    import gis_face_raycast as rc
    tf = transformer('EPSG:4326', CITY_CRS['dc'])
    streets = load_ps_streets(args.streets)
    rows = list(csv.DictReader(open_text(args.frame)))
    med = LayerIndex([p for y in DC_YEARS for p in load_planimetrics(args.work, 'roads', y, rc.MEDIAN_CODES)])
    faces, out = [], []
    for r in rows:
        r = dict(r)
        if r['keep'] == 'True':
            e = int(r['edge_id'])
            em = to_metric(LineString(streets[e]['coords']), tf)
            loc = med.local(em, 15.0)
            drops = {sd: rc.median_side_drop(em, sd, loc) for sd in ('left', 'right')}
            for sd in ('left', 'right'):
                faces.append({'face_uid': face_uid('dc', e, sd), 'edge_id': e, 'side': sd,
                              'keep': not drops[sd], 'reason': 'median' if drops[sd] else 'in_scope'})
            if all(drops.values()):
                r['keep'], r['reason'] = False, 'median_both'
        out.append(r)
    assert_unique([f['face_uid'] for f in faces], 'face_uid')
    o = Path(args.out)
    o.mkdir(parents=True, exist_ok=True)
    with open(o / 'frame_c2.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with open(o / 'faces_c2.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(faces[0]))
        w.writeheader()
        w.writerows(faces)
    write_json(o / 'c2.json', {'faces': dict(Counter(f['reason'] for f in faces)),
                               'streets': dict(Counter(r['reason'] for r in out)),
                               'frame_c2_sha256': sha256_file(o / 'frame_c2.csv'),
                               'faces_c2_sha256': sha256_file(o / 'faces_c2.csv'),
                               'inputs': {'frame_sha256': sha256_file(args.frame), 'streets_sha256': sha256_file(args.streets)},
                               'run': run_manifest(sys.argv, frozen=args.frozen)})
    print(f"dc-medians: faces {dict(Counter(f['reason'] for f in faces))}; streets {dict(Counter(r['reason'] for r in out))}")


def _raycast_worker(job):
    """One edge, all vintages: returns per-face rows. job = (edge_id, coords, faces_kept, years, variants)."""
    from shapely.geometry import LineString
    import gis_face_raycast as rc
    e, coords, sides, years = job
    em = to_metric(LineString(coords), _RC['tf'])
    rows = []
    per = {}
    for y in years:
        L = {k: _RC['idx'][(k, y)].local(em, NEIGHBOURHOOD_M, dissolve=(k == 'carriageway'))
             for k in ('carriageway', 'sidewalk', 'stairs', 'drive', 'obstructed')}
        variants = rc.SENSITIVITY_VARIANTS if y == 2023 else {'primary': {}}
        for sd in sides:
            r = rc.cast_face(em, sd, L, variants)
            per[(sd, y)] = r
    for sd in sides:
        row = {'face_uid': face_uid('dc', e, sd), 'edge_id': e, 'side': sd, 'length_m': round(em.length, 1)}
        vint = {}
        for y in years:
            r = per[(sd, y)]
            for v, cnt in r['classes'].items():
                bf, ae, cl = rc.face_from_counts(cnt)
                tag = f'{y}' if v == 'primary' else f'{y}_{v}'
                row.update({f'class_{tag}': cl, f'built_frac_{tag}': None if bf is None else round(bf, 4),
                            f'absent_ev_{tag}': None if ae is None else round(ae, 4)})
                if v == 'primary':
                    row.update({f'n_{y}': r['n'], **{f'{k}_{y}': cnt.get(k, 0) for k in ('built', 'absent', 'crossing', 'unobserved')}})
                    vint[y] = (bf, cl)
            for k in ('no_carriageway_within_4m', 'curb_beyond_30m', 'obstructed'):
                row[f'unobs_{k}_{y}'] = r['reasons'].get(k, 0)
            if y == 2023:
                row['far_curb'] = bool(r['far_curb_share'] is not None and r['far_curb_share'] > rc.FAR_CURB_FACE_SHARE)
                row['far_curb_share'] = None if r['far_curb_share'] is None else round(r['far_curb_share'], 3)
        row['changed'] = rc.vintage_changed(vint)
        rows.append(row)
    return rows


_RC = {}


def _raycast_worker_init():
    """Post-fork: each worker opens its own PROJ context (never carried across fork)."""
    _RC['tf'] = transformer('EPSG:4326', CITY_CRS['dc'])


def _raycast_init(work, years):
    import gis_face_raycast as rc
    _RC['idx'] = {}
    _RC['counts'] = {}
    for y in years:
        roads = load_planimetrics(work, 'roads', y)
        walks = load_planimetrics(work, 'sidewalks', y)
        _RC['idx'][('carriageway', y)] = LayerIndex([p for p in roads if p[0] in rc.CARRIAGEWAY_CODES])
        _RC['idx'][('drive', y)] = LayerIndex([p for p in roads if p[0] in rc.DRIVE_CODES])
        _RC['idx'][('sidewalk', y)] = LayerIndex([p for p in walks if p[0] in rc.SIDEWALK_CODES])
        _RC['idx'][('stairs', y)] = LayerIndex([p for p in walks if p[0] in rc.STAIRS_CODES])
        _RC['idx'][('obstructed', y)] = LayerIndex(load_planimetrics(work, 'obstructed', y))
        _RC['counts'][y] = {'roads_by_code': dict(Counter(str(c) for c, _ in roads)),
                            'sidewalks_by_code': dict(Counter(str(c) for c, _ in walks))}
    for (k, y), ix in _RC['idx'].items():
        _RC['counts'].setdefault(y, {})[k] = len(ix.polys)
        # a missing or mis-keyed layer would turn every face absent (sidewalk) or unobserved (carriageway)
        if not ix.polys and k in ('carriageway', 'sidewalk'):
            raise SystemExit(f'empty {k} index for {y}: check C1 caches and the FEATURECODE mapping')


def cmd_raycast(args):
    """C4/C5: ray-cast the kept faces of the chosen split (QC-a first, build plan C5) for every vintage;
    2023 also runs the sensitivity variants. Writes raycast_<split>.csv.gz + json."""
    import multiprocessing as mp
    import gis_face_raycast as rc
    streets = load_ps_streets(args.streets)
    faces = [f for f in csv.DictReader(open_text(args.faces)) if f['keep'] == 'True']
    qc = {int(r['edge_id']): r['qc_split'] for r in csv.DictReader(open_text(args.qc))}
    want = set(args.split.split(','))
    by_edge = defaultdict(list)
    for f in faces:
        e = int(f['edge_id'])
        if qc.get(e) in want:
            by_edge[e].append(f['side'])
    years = _years(args.years)
    jobs = [(e, streets[e]['coords'], sorted(by_edge[e]), years) for e in sorted(by_edge)]
    if args.limit:
        jobs = jobs[:args.limit]
    if not jobs:
        raise SystemExit(f'no kept faces in splits {sorted(want)} (qc_split values: {sorted(set(qc.values()))})')
    print(f'raycast: {len(jobs)} edges, {sum(len(j[2]) for j in jobs)} faces, splits {sorted(want)}', flush=True)
    rows = []
    _raycast_init(args.work, years)   # once in the parent: forked workers share the indexes copy-on-write
    with mp.get_context('fork').Pool(args.workers, initializer=_raycast_worker_init) as pool:
        for k, r in enumerate(pool.imap(_raycast_worker, jobs, chunksize=8)):
            rows.extend(r)
            if (k + 1) % 500 == 0:
                print(f'  {k + 1}/{len(jobs)} edges', flush=True)
    assert_unique([r['face_uid'] for r in rows], 'face_uid')
    o = Path(args.out)
    o.mkdir(parents=True, exist_ok=True)
    tag = args.split.replace(',', '+') + (f"_y{'_'.join(map(str, years))}" if args.years else '')
    path = o / f'raycast_{tag}.csv.gz'
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('face_uid', 'edge_id', 'side', 'length_m'), k))
    with gzip.open(path, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    write_json(o / f'raycast_{tag}.json', {
        'faces': len(rows), 'class_2023': dict(Counter(r['class_2023'] for r in rows)),
        'changed': sum(r['changed'] for r in rows), 'csv_sha256': sha256_file(path),
        'layer_polygon_counts': _RC['counts'], 'far_curb_face_share': rc.FAR_CURB_FACE_SHARE,
        'seam_close_m': rc.SEAM_CLOSE_M,
        'inputs': {'faces_sha256': sha256_file(args.faces), 'qc_sha256': sha256_file(args.qc),
                   'streets_sha256': sha256_file(args.streets)},
        'run': run_manifest(sys.argv, frozen=args.frozen)})
    print(f'raycast written: {path}')


# =============================================================================================
# DC gates on QC-a: G1b (C6) and G2 (C7)
# =============================================================================================

G1B_OSM_AGREE_MIN, G1B_SENS_MAX, G1B_TERCILE_PP = 0.90, 0.10, 0.10
G2_FALSE_PRESENT_MIN, G2_FALSE_ABSENT_MAX, G2_SIDE_MIN = 0.70, 0.15, 0.85
SENS_RUNS = ('w5', 'w12', 'stairs', 'canopy_asym')


def _read_raycast(path):
    rows = list(csv.DictReader(open_text(path)))
    for r in rows:
        r['changed'] = r['changed'] == 'True'
        r['edge_id'] = int(r['edge_id'])
    return {r['face_uid']: r for r in rows}


def sensitivity_shares(faces, runs=SENS_RUNS):
    """Plan 2.1 rule per run and per class: share of primary full_absent / full_present faces
    (unchanged only) whose class differs in the run.

    >>> f = [{'changed': False, 'class_2023': 'full_absent', 'class_2023_w5': 'full_absent'},
    ...      {'changed': False, 'class_2023': 'full_absent', 'class_2023_w5': 'unknown'},
    ...      {'changed': True, 'class_2023': 'full_absent', 'class_2023_w5': 'partial'}]
    >>> sensitivity_shares(f, ('w5',))['w5|full_absent']
    {'n': 2, 'moved': 1, 'share': 0.5, 'pass': False}
    """
    out = {}
    for run in runs:
        for c0 in ('full_absent', 'full_present'):
            base = [f for f in faces if not f['changed'] and f['class_2023'] == c0]
            moved = sum(1 for f in base if f[f'class_2023_{run}'] != c0)
            share = moved / len(base) if base else None
            out[f'{run}|{c0}'] = {'n': len(base), 'moved': moved, 'share': None if share is None else round(share, 4),
                                  'pass': share is not None and share <= G1B_SENS_MAX}
    return out


def cmd_g1b(args):
    """C6: G1b(2) OSM consistency, G1b(3) sensitivity rule, G1b(4) unknown dropout by density tercile,
    on QC-a faces from raycast_qc_a.csv.gz. G1b(1) is selftest. Writes g1b.json."""
    from shapely.geometry import LineString
    import whole_face as wf
    tf = transformer('EPSG:4326', CITY_CRS['dc'])
    rc_rows = _read_raycast(args.raycast)
    qc = {int(r['edge_id']): r for r in csv.DictReader(open_text(args.qc))}
    faces = [f for f in rc_rows.values() if qc[f['edge_id']]['qc_split'] == 'qc_a']
    if len(faces) != len(rc_rows):
        raise SystemExit('g1b reads QC-a only: the raycast file holds other splits')
    streets = load_ps_streets(args.streets)
    edges = sorted({f['edge_id'] for f in faces})
    edges_m = {e: to_metric(LineString(streets[e]['coords']), tf) for e in edges}
    boxes = region_boxes(streets, edges)
    bbox = (min(b['xmin'] for b in boxes.values()), min(b['ymin'] for b in boxes.values()),
            max(b['xmax'] for b in boxes.values()), max(b['ymax'] for b in boxes.values()))
    ways, pulls = fetch_osm_ways(bbox, Path(args.work) / 'overpass')
    sw = [('built', to_metric(LineString(w['coords']), tf)) for w in ways.values()
          if w['tags'].get('highway') == 'footway' and w['tags'].get('footway') == 'sidewalk' and len(w['coords']) >= 2]
    osm = line_faces(edges_m, sw, 'plan', gap_m=GAP_BRIDGE_M)
    # (2) OSM consistency on unchanged faces whose own side has an OSM sidewalk (osm_built_frac > 0)
    pairs = []
    for f in faces:
        o = osm[(f['edge_id'], f['side'])]
        if f['changed'] or o['built_frac'] <= 0:
            continue
        pairs.append((f['class_2023'], layer_class(o['built_frac'], o['side_ambiguous'])))
    known = [(a, b) for a, b in pairs if a != 'unknown' and b != 'unknown']
    agree = sum(a == b for a, b in known)
    osm_full = [a for a, b in known if b == 'full_present']
    side_rows = []
    for e in edges:
        o = {sd: osm[(e, sd)]['built_frac'] for sd in ('left', 'right')}
        fr = {sd: rc_rows.get(face_uid('dc', e, sd)) for sd in ('left', 'right')}
        if min(o.values()) == 0 < max(o.values()) and all(fr.values()) and not any(x['changed'] for x in fr.values()):
            osm_side = max(o, key=o.get)
            rb = {sd: fr[sd]['built_frac_2023'] for sd in fr}
            if all(v not in ('', None) for v in rb.values()):
                side_rows.append(float(rb[osm_side]) > float(rb[('left' if osm_side == 'right' else 'right')]))
    osm_rep = {'faces': len(pairs), 'both_known': len(known), 'agree': agree,
               'class_agreement': round(agree / len(known), 4) if known else None,
               'pass': bool(known) and agree / len(known) >= G1B_OSM_AGREE_MIN,
               'confusion': dict(Counter(f'{a}|osm:{b}' for a, b in pairs)),
               'recall_of_osm_full_present': round(sum(a == 'full_present' for a in osm_full) / len(osm_full), 4) if osm_full else None,
               'side_agreement_one_sided_osm': {'streets': len(side_rows), 'agree': sum(side_rows),
                                                'share': round(sum(side_rows) / len(side_rows), 4) if side_rows else None}}
    # (3) sensitivity rule
    sens = sensitivity_shares(faces)
    # (4) unknown dropout and obstructed share by density tercile
    terc = {f['face_uid']: wf.tercile(float(qc[f['edge_id']]['density'])) for f in faces}
    by_t = {}
    for t in ('low', 'mid', 'high'):
        ft = [f for f in faces if terc[f['face_uid']] == t and not f['changed']]
        n_st = sum(int(f['n_2023']) for f in ft)
        by_t[t] = {'faces': len(ft), 'unknown': sum(f['class_2023'] == 'unknown' for f in ft),
                   'unknown_rate': round(sum(f['class_2023'] == 'unknown' for f in ft) / len(ft), 4) if ft else None,
                   'obstructed_station_share': round(sum(int(f['unobs_obstructed_2023']) for f in ft) / n_st, 4) if n_st else None}
    gap = (by_t['high']['unknown_rate'] or 0) - (by_t['low']['unknown_rate'] or 0)
    obs_by_class = {c: round(sum(int(f['unobs_obstructed_2023']) for f in faces if f['class_2023'] == c) /
                             max(1, sum(int(f['n_2023']) for f in faces if f['class_2023'] == c)), 4)
                    for c in sorted({f['class_2023'] for f in faces})}
    rep = {'qc_a_faces': len(faces), 'changed': sum(f['changed'] for f in faces),
           'class_2023': dict(Counter(f['class_2023'] for f in faces)),
           'g1b2_osm': osm_rep, 'g1b3_sensitivity': sens,
           'g1b3_pass': all(v['pass'] for v in sens.values() if v['n']),
           'g1b4_tercile': by_t, 'g1b4_high_minus_low_pp': round(gap, 4), 'g1b4_pass': gap <= G1B_TERCILE_PP,
           'obstructed_station_share_by_class': obs_by_class,
           'far_curb_faces': sum(f['far_curb'] == 'True' for f in faces),
           'osm_sidewalk_ways': len(sw), 'overpass_pulls': pulls,
           'inputs': {'raycast_sha256': sha256_file(args.raycast), 'qc_sha256': sha256_file(args.qc)},
           'run': run_manifest(sys.argv, frozen=args.frozen)}
    rep['g1b_pass'] = bool(osm_rep['pass'] and rep['g1b3_pass'] and rep['g1b4_pass'])
    write_json(Path(args.out) / 'g1b.json', rep)
    print(f"g1b: OSM agreement {osm_rep['class_agreement']} ({osm_rep['pass']}); sensitivity {rep['g1b3_pass']}; "
          f"tercile gap {gap:.3f} ({rep['g1b4_pass']}) -> G1b {'PASS' if rep['g1b_pass'] else 'FAIL'}")


def face_label_counts(labels):
    """{(edge_id, side): {'ns', 'ns_users', 'obs_sp'}} from C3 rows (not invalidated only).

    >>> rows = [{'street_edge_id': '1', 'ps_side': 'left', 'label_type': 'NoSidewalk', 'user_id': 'a', 'not_invalidated': 't'},
    ...         {'street_edge_id': '1', 'ps_side': 'left', 'label_type': 'NoSidewalk', 'user_id': 'a', 'not_invalidated': 't'},
    ...         {'street_edge_id': '1', 'ps_side': 'left', 'label_type': 'Obstacle', 'user_id': 'b', 'not_invalidated': 'f'}]
    >>> face_label_counts(rows)[(1, 'left')]
    {'ns': 2, 'ns_users': 1, 'obs_sp': 0}
    """
    acc = defaultdict(lambda: {'ns': 0, 'users': set(), 'obs_sp': 0})
    for r in labels:
        if r['not_invalidated'] not in ('t', 'true', 'True'):
            continue
        k = (int(r['street_edge_id']), r['ps_side'])
        if r['label_type'] == 'NoSidewalk':
            acc[k]['ns'] += 1
            acc[k]['users'].add(r['user_id'])
        elif r['label_type'] in ('Obstacle', 'SurfaceProblem'):
            acc[k]['obs_sp'] += 1
    return {k: {'ns': v['ns'], 'ns_users': len(v['users']), 'obs_sp': v['obs_sp']} for k, v in acc.items()}


def g2_metrics(faces, counts):
    """G2 on QC-a faces (changed faces excluded). faces: [{'edge_id', 'side', 'class_2023', 'changed'}].

    >>> f = [{'edge_id': 1, 'side': 'left', 'class_2023': 'full_absent', 'changed': False},
    ...      {'edge_id': 1, 'side': 'right', 'class_2023': 'full_present', 'changed': False},
    ...      {'edge_id': 2, 'side': 'left', 'class_2023': 'full_absent', 'changed': False}]
    >>> c = {(1, 'left'): {'ns': 3, 'ns_users': 2, 'obs_sp': 0}, (2, 'left'): {'ns': 0, 'ns_users': 0, 'obs_sp': 2}}
    >>> m = g2_metrics(f, c)
    >>> m['false_present']['share'], m['false_absent']['share'], m['side_check']['share']
    (1.0, 0.5, 1.0)
    """
    z = {'ns': 0, 'ns_users': 0, 'obs_sp': 0}
    ok = [f for f in faces if not f['changed']]
    cnt = {(f['edge_id'], f['side']): counts.get((f['edge_id'], f['side']), z) for f in ok}
    m2 = [f for f in ok if cnt[(f['edge_id'], f['side'])]['ns'] >= 2]
    fp = sum(f['class_2023'] == 'full_absent' for f in m2)
    m2u = [f for f in ok if cnt[(f['edge_id'], f['side'])]['ns_users'] >= 2]
    absent = [f for f in ok if f['class_2023'] == 'full_absent']
    fa = sum(1 for f in absent if cnt[(f['edge_id'], f['side'])]['obs_sp'] >= 2 and cnt[(f['edge_id'], f['side'])]['ns'] == 0)
    by_edge = defaultdict(dict)
    for f in ok:
        by_edge[f['edge_id']][f['side']] = f
    side = []
    for e, d in by_edge.items():
        if len(d) == 2 and sorted(x['class_2023'] for x in d.values()) == ['full_absent', 'full_present']:
            ns = {sd: cnt[(e, sd)]['ns'] for sd in d}
            if (ns['left'] > 0) != (ns['right'] > 0):
                lab = 'left' if ns['left'] else 'right'
                side.append(d[lab]['class_2023'] == 'full_absent')
    any_ns = sum(1 for f in absent if cnt[(f['edge_id'], f['side'])]['ns'] >= 1)
    r = lambda k, n: round(k / n, 4) if n else None
    return {'false_present': {'m2_faces': len(m2), 'gis_full_absent': fp, 'share': r(fp, len(m2)),
                              'unknown_share': r(sum(f['class_2023'] == 'unknown' for f in m2), len(m2)),
                              'pass': bool(m2) and fp / len(m2) >= G2_FALSE_PRESENT_MIN,
                              'ns_users2_faces': len(m2u), 'ns_users2_share': r(sum(f['class_2023'] == 'full_absent' for f in m2u), len(m2u))},
            'false_absent': {'gis_full_absent': len(absent), 'obs_sp2_no_ns': fa, 'share': r(fa, len(absent)),
                             'pass': bool(absent) and fa / len(absent) <= G2_FALSE_ABSENT_MAX},
            'side_check': {'sd_streets_one_labelled_face': len(side), 'on_absent_face': sum(side), 'share': r(sum(side), len(side)),
                           'pass': bool(side) and sum(side) / len(side) >= G2_SIDE_MIN},
            'reported_P_ns1_given_full_absent': r(any_ns, len(absent))}


def cmd_g2(args):
    """C7: G2 on QC-a from the staged C3 extract. Writes g2.json."""
    rc_rows = _read_raycast(args.raycast)
    qc = {int(r['edge_id']): r['qc_split'] for r in csv.DictReader(open_text(args.qc))}
    faces = [f for f in rc_rows.values() if qc[f['edge_id']] == 'qc_a']
    if len(faces) != len(rc_rows):
        raise SystemExit('g2 reads QC-a only: the raycast file holds other splits')
    labels = list(csv.DictReader(open_text(args.labels)))
    assert_unique([f"dc:{r['label_id']}" for r in labels], 'label_uid')
    m = g2_metrics(faces, face_label_counts(labels))
    m['pass'] = all(m[k]['pass'] for k in ('false_present', 'false_absent', 'side_check'))
    m['inputs'] = {'raycast_sha256': sha256_file(args.raycast), 'labels_sha256': sha256_file(args.labels),
                   'qc_sha256': sha256_file(args.qc)}
    m['run'] = run_manifest(sys.argv, frozen=args.frozen)
    write_json(Path(args.out) / 'g2.json', m)
    print(f"g2: false present {m['false_present']['share']}, false absent {m['false_absent']['share']}, "
          f"side {m['side_check']['share']} -> G2 {'PASS' if m['pass'] else 'FAIL'}")


# =============================================================================================
# P0-H: the Houston pre-flight (plan 2.3 items 1-6; build plan B3, B5)
# =============================================================================================

HOUSTON_SIDEWALKS = 'https://geogimsms.houstontx.gov/arcgis/rest/services/Sidewalks/MapServer'
HOUSTON_LAYERS = {'hpw2022': 0, 'hgac2018': 1}
RECALL_MIN, REGION_MIN_PRESENT = 0.85, 30
CHANGE_MAX_DELTA = 0.15
D1_TRIGGER = 450
SENS_MAX_CHANGE = 0.10


def wilson(k, n, z=1.96):
    """95% Wilson interval for k of n.

    >>> wilson(90, 100)
    (0.8256, 0.9448)
    """
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def layer_class(b, ambiguous=False):
    """Single-layer whole-face class: absent evidence = 1 - built_frac (plan 2.3).

    >>> layer_class(0.95), layer_class(0.0), layer_class(0.5), layer_class(1.0, True)
    ('full_present', 'full_absent', 'partial', 'unknown')
    """
    return face_class({'built_frac': b, 'unimproved_frac': 1 - b, 'side_ambiguous': ambiguous})


def is_changed(b18, b22):
    """Plan 2.3 symmetric change rule: the whole-face class differs between HGAC 2018 and
    HPW 2022, or |delta built_frac| > 0.15, in either direction.

    >>> is_changed(0.95, 0.92), is_changed(0.5, 0.05), is_changed(0.95, 0.0), is_changed(0.3, 0.5)
    (False, True, True, True)
    """
    return layer_class(b18) != layer_class(b22) or abs(b18 - b22) > CHANGE_MAX_DELTA


def region_route(n_hpw_present, n_hgac_present, hgac_given_hpw, hpw_given_hgac):
    """Plan 2.3 item 2 label for one PS region: 'both_pass', 'a_only' or 'fail'.
    (a) = P(HGAC present | HPW present) >= 0.85; (b) = P(HPW present | HGAC present) >= 0.85;
    fewer than 30 present faces in either layer fails. (b) alone is a fail (no route uses it).

    >>> region_route(100, 100, 0.9, 0.9), region_route(100, 100, 0.9, 0.5)
    ('both_pass', 'a_only')
    >>> region_route(100, 100, 0.5, 0.9), region_route(29, 100, 0.99, 0.99)
    ('fail', 'fail')
    """
    if min(n_hpw_present, n_hgac_present) < REGION_MIN_PRESENT:
        return 'fail'
    if hgac_given_hpw >= RECALL_MIN:
        return 'both_pass' if hpw_given_hgac >= RECALL_MIN else 'a_only'
    return 'fail'


def route_classes(f18, f22):
    """Per-route class of one face from its two layer values ({'built_frac', 'side_ambiguous'}).
    Returns {'H-L': .., 'H-L18': .., 'H-T': .., 'H-D22': ..}; 'changed' where the change rule
    drops the face (H-L and H-T only). H-L / H-T: absent evidence = 1 - max(b18, b22). H-D22 is the
    HPW 2022 single-layer class, which H-D uses only on S_D streets (see sd_streets).

    >>> r = route_classes({'built_frac': 0.0, 'side_ambiguous': False}, {'built_frac': 0.02, 'side_ambiguous': False})
    >>> r['H-L'], r['H-L18'], r['H-D22']
    ('full_absent', 'full_absent', 'full_absent')
    >>> route_classes({'built_frac': 0.0, 'side_ambiguous': False}, {'built_frac': 0.95, 'side_ambiguous': False})['H-L']
    'changed'
    """
    amb = f18['side_ambiguous'] or f22['side_ambiguous']
    b18, b22 = f18['built_frac'], f22['built_frac']
    two = 'unknown' if amb else ('changed' if is_changed(b18, b22) else layer_class(max(b18, b22)))
    return {'H-L': two, 'H-T': two, 'H-L18': layer_class(b18, f18['side_ambiguous']),
            'H-D22': layer_class(b22, f22['side_ambiguous'])}


def sd_streets(cls_by_face, edges):
    """Edges whose two faces are one full present and one full absent under a class map
    {(edge, side): class}.

    >>> sd_streets({(1, 'left'): 'full_present', (1, 'right'): 'full_absent',
    ...             (2, 'left'): 'full_present', (2, 'right'): 'partial'}, [1, 2])
    [1]
    """
    return [e for e in edges
            if sorted((cls_by_face[(e, 'left')], cls_by_face[(e, 'right')])) == ['full_absent', 'full_present']]


def _pull_layer_lines(key, boxes, work, utm):
    lay = ArcGISLayer(f'{HOUSTON_SIDEWALKS}/{HOUSTON_LAYERS[key]}', requests_http(),
                      cache_dir=Path(work) / f'{key}_batches')
    check_source_crs(lay.wkid, 'US survey foot')
    oids = set()
    for box in boxes.values():
        oids.update(lay.object_ids(geometry=box, in_sr=4326))
    feats = lay.fetch(sorted(oids), utm, out_fields=lay.oid_field)
    lines = [('built', ln) for _, g in feats if g is not None for ln in _lines(g)]
    meta = {'url': lay.url, 'wkid': lay.wkid, 'max_records': lay.max_records, 'oids': len(oids),
            'lines': len(lines), 'pulls': lay.pulls}
    return lines, meta


def cmd_p0h(args):
    """P0-H items 1, 2, 3, 5, 6 (item 4 = ownership) on the frozen frame, plus the gap-bridging
    sensitivity on QC-a. Pulls HPW 2022 (layer 0) and HGAC 2018 (layer 1) over the frame's
    per-region boxes (B3), resumable. Writes p0h.json and p0h_faces.csv.gz (per face, both layers)."""
    from shapely.geometry import LineString
    import whole_face as wf
    city = 'houston'
    tf = transformer('EPSG:4326', CITY_CRS[city])
    utm = int(CITY_CRS[city].split(':')[1])
    streets = load_ps_streets(args.streets)
    frame = [r for r in csv.DictReader(open_text(args.frame)) if r['keep'] == 'True']
    keep = sorted(int(r['edge_id']) for r in frame)
    qc = {int(r['edge_id']): r for r in csv.DictReader(open_text(args.qc))}
    if set(qc) != set(keep):
        raise SystemExit('qc_holdout.csv does not cover exactly the frozen frame')
    edges_m = {e: to_metric(LineString(streets[e]['coords']), tf) for e in keep}
    region = {e: str(streets[e]['region_id']) for e in keep}
    boxes = region_boxes(streets, keep)
    layers, metas = {}, {}
    for key in HOUSTON_LAYERS:
        layers[key], metas[key] = _pull_layer_lines(key, boxes, args.work, utm)
        print(f'{key}: pulled')
    qca = [e for e in keep if qc[e]['qc_split'] == 'qc_a']
    gaps = {GAP_BRIDGE_M: keep, 0.0: qca, 15.0: qca}
    vals = {(k, g): line_faces({e: edges_m[e] for e in es}, layers[k], 'plan', gap_m=g)
            for k in HOUSTON_LAYERS for g, es in gaps.items()}
    prim = {k: vals[(k, GAP_BRIDGE_M)] for k in HOUSTON_LAYERS}
    faces = [(e, s) for e in keep for s in ('left', 'right')]
    split = {e: qc[e]['qc_split'] for e in keep}

    # item 1: an HPW line on at least one face (plan corridor 20 m)
    def item1(es):
        hit = sum(1 for e in es if max(prim['hpw2022'][(e, s)]['built_frac'] for s in ('left', 'right')) > 0)
        return {'edges': len(es), 'with_hpw_line': hit, 'share': round(hit / len(es), 4) if es else None}
    regions = sorted(set(region.values()))
    item1_out = {'overall': item1(keep), 'by_region': {r: item1([e for e in keep if region[e] == r]) for r in regions}}

    # item 2: two-way face-level conditional recall per region
    pres = {k: {f: layer_class(prim[k][f]['built_frac'], prim[k][f]['side_ambiguous']) == 'full_present'
                for f in faces} for k in HOUSTON_LAYERS}
    item2 = {}
    for r in regions:
        fr = [f for f in faces if region[f[0]] == r]
        n22 = sum(pres['hpw2022'][f] for f in fr)
        n18 = sum(pres['hgac2018'][f] for f in fr)
        both = sum(pres['hpw2022'][f] and pres['hgac2018'][f] for f in fr)
        a = both / n22 if n22 else 0.0
        b = both / n18 if n18 else 0.0
        item2[r] = {'faces': len(fr), 'hpw_present': n22, 'hgac_present': n18, 'both_present': both,
                    'a_P_hgac_given_hpw': round(a, 4), 'b_P_hpw_given_hgac': round(b, 4),
                    'a_wilson95': wilson(both, n22), 'b_wilson95': wilson(both, n18),
                    'route': region_route(n22, n18, a, b)}
    active = {r: {'both_pass': 'H-L', 'a_only': 'H-L18'}.get(item2[r]['route']) for r in regions}
    # non-binding spatial diagnostic (Neon, B2 consensus): item 2 per fixed 1 km UTM cell, never used for routes
    cell = {e: (int(edges_m[e].interpolate(0.5, normalized=True).x // 1000),
                int(edges_m[e].interpolate(0.5, normalized=True).y // 1000)) for e in keep}
    grid = {}
    for c in sorted(set(cell.values())):
        fr = [f for f in faces if cell[f[0]] == c]
        n22 = sum(pres['hpw2022'][f] for f in fr)
        n18 = sum(pres['hgac2018'][f] for f in fr)
        both = sum(pres['hpw2022'][f] and pres['hgac2018'][f] for f in fr)
        line = sum(1 for f in fr if prim['hpw2022'][f]['built_frac'] > 0)
        grid[f'{c[0]}_{c[1]}'] = {'kept_streets': len({f[0] for f in fr}), 'faces': len(fr),
                                  'hpw_line_share': round(line / len(fr), 3), 'hpw_present_share': round(n22 / len(fr), 3),
                                  'hpw_present': n22, 'hgac_present': n18, 'both_present': both,
                                  'a': round(both / n22, 3) if n22 else None, 'b': round(both / n18, 3) if n18 else None,
                                  'low_n': min(n22, n18) < 10}

    # per-face route classes
    rc = {f: route_classes(prim['hgac2018'][f], prim['hpw2022'][f]) for f in faces}
    cls = {route: {f: rc[f][route] for f in faces} for route in ('H-L', 'H-L18', 'H-T', 'H-D22')}
    sd22 = set(sd_streets(cls['H-D22'], keep))
    cls['H-D'] = {f: (cls['H-D22'][f] if f[0] in sd22 else 'not_sd') for f in faces}
    cls['H-L|H-L18'] = {f: (cls[active[region[f[0]]]][f] if active[region[f[0]]] else 'region_fail') for f in faces}

    def tally(route, part):
        c = Counter(cls[route][f] for f in faces if part(f[0]))
        return dict(sorted(c.items()))
    in_qca = lambda e: split[e] == 'qc_a'
    outside = lambda e: split[e] == 'study'
    routes = ('H-L', 'H-L18', 'H-L|H-L18', 'H-T', 'H-D')
    item3 = {'streets_per_split': dict(Counter(split.values())),
             'qc_a': {rt: dict(tally(rt, in_qca), sd_type_faces=2 * len(sd_streets(cls[rt], [e for e in qca])))
                      for rt in routes if rt != 'H-D'}}
    item3['qc_a']['H-D'] = dict(tally('H-D', in_qca), sd_type_faces=2 * len([e for e in qca if e in sd22]))
    cuts = wf.DENSITY_CUTS
    item5 = {'cuts': cuts, 'frame_streets_by_tercile': dict(Counter(
        wf.tercile(float(qc[e]['density']), cuts) for e in keep))}
    item6 = {rt: tally(rt, outside) for rt in routes}
    item6['H-D']['sd_streets_outside_qc'] = len([e for e in keep if outside(e) and e in sd22])

    # gap-bridging sensitivity on QC-a (plan 2.1 rule), per layer and per route
    sens = {}
    for g in (0.0, 15.0):
        alt = {k: vals[(k, g)] for k in HOUSTON_LAYERS}
        fq = [(e, s) for e in qca for s in ('left', 'right')]
        arc = {f: route_classes(alt['hgac2018'][f], alt['hpw2022'][f]) for f in fq}
        for route in ('H-L', 'H-L18', 'H-T', 'H-D22'):
            for c0 in ('full_absent', 'full_present'):
                base = [f for f in fq if rc[f][route] == c0]
                moved = sum(1 for f in base if arc[f][route] != c0)
                share = moved / len(base) if base else None
                sens[f'gap{g:g}|{route}|{c0}'] = {'n': len(base), 'changed': moved,
                                                  'share': None if share is None else round(share, 4),
                                                  'exceeds_10pct': bool(share is not None and share > SENS_MAX_CHANGE)}
    trigger = {rt: {'full_absent_outside_qc': item6[rt].get('full_absent', 0),
                    'meets_450': item6[rt].get('full_absent', 0) >= D1_TRIGGER}
               for rt in ('H-L|H-L18', 'H-T', 'H-D')}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / 'p0h_faces.csv.gz', 'wt', newline='') as fz:
        w = csv.writer(fz)
        w.writerow(['face_uid', 'edge_id', 'side', 'region_id', 'qc_split', 'b_hgac2018', 'b_hpw2022',
                    'amb_hgac2018', 'amb_hpw2022', 'lateral_hpw2022', 'far_curb_hpw2022'] + list(cls))
        for e, s in faces:
            a, b = prim['hgac2018'][(e, s)], prim['hpw2022'][(e, s)]
            w.writerow([face_uid(city, e, s), e, s, region[e], split[e], round(a['built_frac'], 4),
                        round(b['built_frac'], 4), a['side_ambiguous'], b['side_ambiguous'],
                        b['lateral_m'] if b['lateral_m'] is None else round(b['lateral_m'], 2), b['far_curb']]
                       + [cls[rt][(e, s)] for rt in cls])
    write_json(out / 'p0h.json', {
        'city': city, 'frame_streets': len(keep), 'regions': regions, 'region_routes': active,
        'item1_hpw_line_share': item1_out, 'item2_recall': item2, 'item3_qc_sizing': item3,
        'item2_spatial_diagnostic_1km_utm15n': grid,
        'item5_density': item5, 'item6_outside_qc': item6, 'd1_trigger': trigger,
        'gap_sensitivity_qc_a': sens, 'far_curb_faces_hpw2022': sum(prim['hpw2022'][f]['far_curb'] for f in faces),
        'layers': metas, 'inputs': {'streets_sha256': sha256_file(args.streets), 'frame_sha256': sha256_file(args.frame),
                                    'qc_holdout_sha256': sha256_file(args.qc)},
        'faces_csv_sha256': sha256_file(out / 'p0h_faces.csv.gz'),
        'run': run_manifest(sys.argv, frozen=args.frozen)})
    # No counts on the console: P0-H results stay sealed until Jon ratifies B2 (Neon, B2 round 2)
    print(f'p0h written to {out} (sealed: open only after B2 ratification)')


# =============================================================================================
# G1: the line port against SDOT's committed sp_face.csv.gz
# =============================================================================================

def load_sdot_lines(path, tf):
    """SDOT Sidewalks_CDL features -> [(unit_class, metric LineString)], with study.sql's unit
    filter: INSVC, a surface type, not a median/island or transit platform, and a geometry
    that line-merges to one LineString."""
    from shapely.geometry import shape
    from shapely.ops import linemerge
    g = read_json(path)
    out, dropped = [], Counter()
    for ft in g['features']:
        p = ft['properties']
        if p.get('CURRENT_STATUS') != 'INSVC' or not ft.get('geometry') or not p.get('SURFTYPE'):
            dropped['status/geom/surftype'] += 1
            continue
        if p.get('SW_CATEGORY') in ('MEDISLD', 'TRPLATFM'):
            dropped['category'] += 1
            continue
        geom = shape(ft['geometry'])
        if geom.geom_type == 'MultiLineString':
            geom = linemerge(geom)
        if geom.geom_type != 'LineString':
            dropped['not one line'] += 1
            continue
        cls = 'unimproved' if p['SURFTYPE'] == 'UIMPRV' else 'built'
        out.append((cls, to_metric(geom, tf) if tf else geom))
    return out, dict(dropped)


def g1_compare(ours, sp_rows, streets, edges_m):
    """Agreement tables for G1. Gate set: in_scope faces on eligible open edges >= 40 m."""
    res = {}
    for name, sel in (('all', lambda r, st, L: True),
                      # eligibility from the study's own row (all sp_edge rows were open), not today's API
                      ('gate', lambda r, st, L: r['in_scope'] == 't' and r['way_type'] in ELIGIBLE_WAY_TYPES
                       and float(r['len_m']) >= MIN_ELIGIBLE_M)):
        n = agree3 = agree_wf = near = 0
        n_c = near_c = agree_wf_c = 0
        conf = Counter()
        for r in sp_rows:
            eid = int(r['street_edge_id'])
            if eid not in edges_m:
                continue
            st, e = streets[eid], edges_m[eid]
            if not sel(r, st, e.length):
                continue
            o = ours[(eid, r['ps_side'])]
            sb, su = float(r['built_frac']), float(r['unimproved_frac'])
            n += 1
            agree3 += classify_truth3(o['built_frac'], o['unimproved_frac']) == r['truth3']
            a, b = classify_whole_face(sb, su), face_class(o)
            agree_wf += a == b
            conf[(a, b)] += 1
            ok = abs(o['built_frac'] - sb) <= 0.05
            near += ok
            if chord_ratio(e) < CURVED_CHORD_RATIO:
                n_c += 1
                near_c += ok
                agree_wf_c += a == b
        res[name] = {'faces': n, 'truth3_agree': agree3 / n if n else None,
                     'whole_face_agree': agree_wf / n if n else None,
                     'built_frac_within_0.05': near / n if n else None,
                     'curved_faces': n_c,
                     'curved_built_frac_within_0.05': near_c / n_c if n_c else None,
                     'curved_whole_face_agree': agree_wf_c / n_c if n_c else None,
                     'whole_face_confusion': {f'{a}->{b}': v for (a, b), v in sorted(conf.items())}}
    return res


def g1_side_check(ours, sp_rows, edges_m):
    """#5222 sign check on straight edges (chord ratio >= 0.99) where SDOT is one-sided
    (one face built >= 0.9, the other < 0.1): our built side must be SDOT's, 100%."""
    by = defaultdict(dict)
    for r in sp_rows:
        by[int(r['street_edge_id'])][r['ps_side']] = float(r['built_frac'])
    n = bad = 0
    examples = []
    for eid, s in by.items():
        if eid not in edges_m or chord_ratio(edges_m[eid]) < 0.99 or len(s) != 2:
            continue
        for side, other in (('left', 'right'), ('right', 'left')):
            if s[side] >= 0.9 and s[other] < 0.1:
                if ours[(eid, side)].get('side_ambiguous'):
                    continue
                n += 1
                if not (ours[(eid, side)]['built_frac'] > ours[(eid, other)]['built_frac']):
                    bad += 1
                    examples.append(eid)
    return {'one_sided_straight_edges': n, 'sign_mismatches': bad, 'examples': examples[:10]}


def g1_moved_faces(ours, sp_rows, edges_m):
    """Gate faces where a plan-recipe run differs from SDOT's study value: whole-face class
    changed or |d built_frac| > 0.05. Listed for Jon (build plan A5 b)."""
    out = []
    for r in sp_rows:
        eid = int(r['street_edge_id'])
        if (eid not in edges_m or r['in_scope'] != 't' or r['way_type'] not in ELIGIBLE_WAY_TYPES
                or float(r['len_m']) < MIN_ELIGIBLE_M):
            continue
        o = ours[(eid, r['ps_side'])]
        sb, su = float(r['built_frac']), float(r['unimproved_frac'])
        a, b = classify_whole_face(sb, su), face_class(o)
        d = o['built_frac'] - sb
        if a != b or abs(d) > 0.05:
            out.append({'face_uid': face_uid('seattle', eid, r['ps_side']), 'len_m': round(float(r['len_m']), 1),
                        'curved': int(chord_ratio(edges_m[eid]) < CURVED_CHORD_RATIO),
                        'sdot_built_frac': round(sb, 4), 'plan_built_frac': round(o['built_frac'], 4),
                        'delta': round(d, 4), 'sdot_class': a, 'plan_class': b,
                        'lateral_m': None if o['lateral_m'] is None else round(o['lateral_m'], 2)})
    return out


def write_moved(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['face_uid', 'len_m', 'curved', 'sdot_built_frac', 'plan_built_frac', 'delta', 'sdot_class',
              'plan_class', 'lateral_m']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def cmd_g1(args):
    import shapely  # noqa: F401
    from shapely.geometry import LineString
    t0 = time.time()
    tf = transformer('EPSG:4326', CITY_CRS['seattle'])
    streets = load_ps_streets(args.streets)
    sp_rows = list(csv.DictReader(open_text(args.sp_face)))
    sp_sha = sha256_file(args.sp_face)
    if args.expect_sp_sha and not sp_sha.startswith(args.expect_sp_sha):
        raise SystemExit(f'sp_face sha {sp_sha[:12]} != expected {args.expect_sp_sha}')
    from pyproj import Geod
    geod = Geod(ellps='WGS84')
    sp_edges = {int(r['street_edge_id']) for r in sp_rows}
    sp_len = {int(r['street_edge_id']): float(r['len_m']) for r in sp_rows}
    edges_m, edges_d, changed = {}, {}, 0
    for eid in sorted(sp_edges & set(streets)):
        c = streets[eid]['coords']
        # an edge PS has re-cut since the study snapshot is not the edge the SQL measured
        if abs(geod.line_length([x for x, _ in c], [y for _, y in c]) - sp_len[eid]) > args.max_len_drift_m:
            changed += 1
            continue
        e = to_metric(LineString(c), tf)
        if e.length >= SQL_MIN_EDGE_M:
            edges_m[eid], edges_d[eid] = e, LineString(c)
    lines, dropped = load_sdot_lines(args.sdot, tf)
    lines_d, _ = load_sdot_lines(args.sdot, None)

    def to_m(p):
        from shapely.geometry import Point
        return Point(*tf.transform(p.x, p.y))
    print(f'g1: {len(edges_m)} of {len(sp_edges)} study edges compared ({changed} re-cut since the study, '
          f'{len(sp_edges - set(streets))} gone); {len(lines)} SDOT units ({dropped} dropped)', flush=True)
    runs = {}
    for name, recipe, gap in (('a_parity_sql', 'sql', 0.0), ('b_plan_gap0', 'plan', 0.0),
                              ('b_plan_gap8', 'plan', GAP_BRIDGE_M)):
        if args.only and name not in args.only:
            continue
        t1 = time.time()
        ours = (line_faces(edges_m, lines, recipe, gap, edges_d=edges_d, lines_d=lines_d, to_m=to_m)
                if recipe == 'sql' else line_faces(edges_m, lines, recipe, gap))
        runs[name] = {'recipe': recipe, 'gap_m': gap, 'compare': g1_compare(ours, sp_rows, streets, edges_m),
                      'side_check': g1_side_check(ours, sp_rows, edges_m), 'seconds': round(time.time() - t1, 1)}
        if recipe == 'plan':
            runs[name]['far_curb_faces'] = sum(v['far_curb'] for v in ours.values())
            runs[name]['side_ambiguous_faces'] = sum(v['side_ambiguous'] for v in ours.values())
            moved = g1_moved_faces(ours, sp_rows, edges_m)
            runs[name]['moved_faces'] = len(moved)
            write_moved(Path(args.out) / f'g1_{name}_moved_faces.csv', moved)
        gate = runs[name]['compare']['gate']
        print(f'  {name}: gate faces {gate["faces"]}; whole-face agree {gate["whole_face_agree"]:.4f}; '
              f'truth3 {gate["truth3_agree"]:.4f}; |d built| <= 0.05 {gate["built_frac_within_0.05"]:.4f} '
              f'(curved {gate["curved_built_frac_within_0.05"]}); side mismatches '
              f'{runs[name]["side_check"]["sign_mismatches"]}/{runs[name]["side_check"]["one_sided_straight_edges"]}',
              flush=True)
        if args.dump_dir:
            dump = Path(args.dump_dir) / f'g1_{name}_faces.csv.gz'
            dump.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(dump, 'wt', newline='') as f:
                w = csv.writer(f)
                w.writerow(['street_edge_id', 'ps_side', 'built_frac', 'unimproved_frac', 'lateral_m', 'far_curb'])
                for (eid, side), v in sorted(ours.items()):
                    w.writerow([eid, side, f'{v["built_frac"]:.6f}', f'{v["unimproved_frac"]:.6f}',
                                '' if v['lateral_m'] is None else f'{v["lateral_m"]:.2f}', int(v['far_curb'])])
    a = runs.get('a_parity_sql', {}).get('compare', {}).get('gate')
    verdict = None
    if a:
        side = runs['a_parity_sql']['side_check']
        verdict = {
            'whole_face_agree>=0.97': a['whole_face_agree'] >= 0.97,
            'built_frac_within_0.05_on>=0.95': a['built_frac_within_0.05'] >= 0.95,
            'curved_built_frac_within_0.05_on>=0.95': (a['curved_built_frac_within_0.05'] or 0) >= 0.95,
            'side_sign_100pct': side['sign_mismatches'] == 0}
        verdict['PASS'] = all(verdict.values())
    out = {'gate': 'G1', 'runs': runs, 'verdict_parity': verdict,
           'inputs': {'streets': {'path': str(args.streets), 'sha256': sha256_file(args.streets)},
                      'sdot': {'path': str(args.sdot), 'sha256': sha256_file(args.sdot)},
                      'sp_face': {'path': str(args.sp_face), 'sha256': sp_sha}},
           'coverage': {'study_edges': len(sp_edges), 'edges_compared': len(edges_m),
                        'edges_recut_since_study': changed, 'edges_gone': len(sp_edges - set(streets)),
                        'max_len_drift_m': args.max_len_drift_m},
           'run': run_manifest(sys.argv, frozen=args.frozen), 'seconds': round(time.time() - t0, 1)}
    write_json(Path(args.out) / 'g1.json', out)
    print(f'g1: verdict {verdict}; wrote {Path(args.out) / "g1.json"}')


# =============================================================================================
# selftest: offline synthetic checks (doctests + mocked services + scenes)
# =============================================================================================

def _mock_arcgis(n_features, max_rec=3, drop_oid=None, wrong_count=False):
    """A fake ArcGIS layer server for selftest."""
    feats = {i: {'attributes': {'OBJECTID': i, 'CODE': 1480},
                 'geometry': {'paths': [[(i, 0), (i, 10)]]}} for i in range(1, n_features + 1)}
    meta = {'maxRecordCount': max_rec, 'geometryType': 'esriGeometryPolyline',
            'extent': {'spatialReference': {'wkid': 102285, 'latestWkid': 26985}},
            'fields': [{'name': 'OBJECTID', 'type': 'esriFieldTypeOID'},
                       {'name': 'CODE', 'type': 'esriFieldTypeInteger',
                        'domain': {'type': 'codedValue', 'codedValues': [{'code': 1480, 'name': 'Sidewalk'}]}}]}

    def http(method, url, params):
        if not url.endswith('/query'):
            return json.dumps(meta).encode()
        if params.get('returnCountOnly'):
            return json.dumps({'count': n_features + (1 if wrong_count else 0)}).encode()
        if params.get('returnIdsOnly'):
            return json.dumps({'objectIds': list(feats)}).encode()
        ids = [int(x) for x in params['objectIds'].split(',')]
        return json.dumps({'spatialReference': {'wkid': int(params['outSR'])},
                           'features': [feats[i] for i in ids if i != drop_oid]}).encode()
    return http


def _selftest_scenes():
    """Synthetic end-to-end checks that doctests can't express compactly."""
    from shapely.geometry import LineString
    fails = []

    def check(name, cond):
        if not cond:
            fails.append(name)

    # ArcGIS: paging, OID-count mismatch, truncation, CRS refusal, coded domains
    layer = ArcGISLayer('https://x/MapServer/11', _mock_arcgis(7))
    check('arcgis coded domains', layer.coded_domains() == {'CODE': {'1480': 'Sidewalk'}})
    check('arcgis batches', len(layer.fetch(layer.object_ids(), 26985)) == 7 and len(layer.pulls) == 3)
    try:
        ArcGISLayer('https://x/0', _mock_arcgis(5, wrong_count=True)).object_ids()
        fails.append('arcgis count mismatch not caught')
    except RuntimeError:
        pass
    try:
        lay = ArcGISLayer('https://x/0', _mock_arcgis(5, drop_oid=4))
        lay.fetch(lay.object_ids(), 26985)
        fails.append('arcgis truncation not caught')
    except RuntimeError:
        pass
    try:
        lay = ArcGISLayer('https://x/0', _mock_arcgis(5))
        lay.fetch(lay.object_ids(), 3857)
        fails.append('arcgis 3857 not refused')
    except ValueError:
        pass
    try:
        lay = ArcGISLayer('https://x/0', _mock_arcgis(5))
        lay.object_ids(geometry={'xmin': 0}, in_sr=None)
        fails.append('arcgis spatial filter without inSR accepted')
    except ValueError:
        pass

    # Overpass: remark refused then retried; schedule; hard failure
    calls, slept = [], []

    def post(q):
        calls.append(q)
        if len(calls) == 1:
            return 200, json.dumps({'elements': [], 'remark': 'runtime error: timeout'}).encode()
        if len(calls) == 2:
            return 429, b'rate limited'
        return 200, json.dumps({'elements': [{'type': 'way', 'id': 1}], 'osm3s': {'timestamp_osm_base': 'T'}}).encode()
    payload, _ = overpass_post('q', post=post, sleep=slept.append)
    check('overpass retry', len(calls) == 3 and slept == [30.0, 60.0] and payload['elements'])
    try:
        overpass_post('q', post=lambda q: (400, b'bad query'), sleep=lambda s: None)
        fails.append('overpass 400 not raised')
    except RuntimeError:
        pass

    # CRS: an EPSG:2278 (US ft) control point lands in metres in UTM 15N
    tf = transformer('EPSG:2278', 'EPSG:32615')
    x0, y0 = tf.transform(3100000.0, 13800000.0)
    x1, y1 = tf.transform(3100000.0 + 3280.8333, 13800000.0)    # +3280.83 US ft ~ 1000 m
    check('2278 US-ft -> metres', abs(math.dist((x0, y0), (x1, y1)) - 1000.0) < 1.0)
    tf2 = transformer('EPSG:4326', 'EPSG:32615')
    x, _ = tf2.transform(-95.4, 29.77)
    check('always_xy lng/lat', 200000 < x < 300000)

    # line recipe
    e = LineString([(0, 0), (100, 0)])
    f = line_faces({1: e}, [('built', LineString([(0, 6), (40, 6)])), ('built', LineString([(46, 6), (100, 6)])),
                            ('built', LineString([(0, -6), (30, -6)]))], 'plan', 0.0)
    check('plan left gap', abs(f[(1, 'left')]['built_frac'] - 0.925) < 1e-6)
    f8 = line_faces({1: e}, [('built', LineString([(0, 6), (40, 6)])), ('built', LineString([(46, 6), (100, 6)]))],
                    'plan', 8.0)
    check('plan 8 m bridge', abs(f8[(1, 'left')]['built_frac'] - 1.0) < 1e-6)
    f15 = line_faces({1: e}, [('built', LineString([(0, 6), (35, 6)])), ('built', LineString([(47, 6), (100, 6)]))],
                     'plan', 15.0)
    check('plan 15 m bridge', abs(f15[(1, 'left')]['built_frac'] - 1.0) < 1e-6)
    ov = line_faces({1: e}, [('built', LineString([(0, 6), (100, 6)])), ('built', LineString([(0, 7), (100, 7)]))],
                    'plan', 0.0)
    check('overlapping lines capped at 1', ov[(1, 'left')]['built_frac'] <= 1.0 + 1e-9)
    curved = LineString([(0, 0), (50, 0), (85, 35), (85, 100)])
    fc = line_faces({1: curved}, [('built', LineString([(0, 6), (47, 6), (79, 38), (79, 100)]))], 'plan', 0.0)
    check('curved edge side', fc[(1, 'left')]['built_frac'] > 0.9 and fc[(1, 'right')]['built_frac'] == 0)
    far = line_faces({1: e}, [('built', LineString([(0, 15), (100, 15)]))], 'plan', 0.0)
    check('far_curb flag', far[(1, 'left')]['far_curb'] and not f[(1, 'left')]['far_curb'])
    amb = line_faces({1: e}, [('built', LineString([(0, 1.5), (100, 1.5)]))], 'plan', 0.0)
    check('side-ambiguous flag', amb[(1, 'left')]['side_ambiguous'] and amb[(1, 'right')]['side_ambiguous']
          and face_class(amb[(1, 'left')]) == 'unknown' and not f[(1, 'left')]['side_ambiguous'])
    sq = line_faces({1: e}, [('built', LineString([(0, 6), (100, 6)])), ('unimproved', LineString([(0, -6), (100, -6)]))],
                    'sql', 0.0)
    check('sql parity scene', sq[(1, 'left')]['built_frac'] == 1.0 and sq[(1, 'right')]['unimproved_frac'] == 1.0)
    try:
        line_faces({1: e}, [], 'sql', 8.0)
        fails.append('sql recipe accepted a gap')
    except ValueError:
        pass

    # in-scope: bridge, tunnel, roundabout, dual carriageway (oneway=-1, cross type), end-to-end, fallback
    from pyproj import Transformer
    tfm = Transformer.from_crs('EPSG:4326', 'EPSG:26985', always_xy=True)
    inv = Transformer.from_crs('EPSG:26985', 'EPSG:4326', always_xy=True)
    X0, Y0 = tfm.transform(-77.0, 38.9)

    def ll(pts):
        return [inv.transform(X0 + x, Y0 + y) for x, y in pts]
    ways = {
        10: {'tags': {'highway': 'residential'}, 'coords': ll([(0, 0), (200, 0)])},
        11: {'tags': {'highway': 'residential', 'bridge': 'yes'}, 'coords': ll([(0, 300), (200, 300)])},
        12: {'tags': {'highway': 'residential', 'bridge': 'no'}, 'coords': ll([(0, 600), (200, 600)])},
        13: {'tags': {'highway': 'primary', 'name': 'Ave', 'oneway': 'yes'}, 'coords': ll([(0, 900), (300, 900)])},
        14: {'tags': {'highway': 'secondary', 'name': 'Ave', 'oneway': '-1'}, 'coords': ll([(0, 925), (300, 925)])},
        15: {'tags': {'highway': 'residential', 'name': 'St', 'oneway': 'yes'}, 'coords': ll([(0, 1200), (200, 1200)])},
        16: {'tags': {'highway': 'residential', 'name': 'St', 'oneway': 'yes'}, 'coords': ll([(200, 1210), (400, 1210)])},
        17: {'tags': {'highway': 'residential', 'junction': 'roundabout'}, 'coords': ll([(0, 1500), (60, 1500)])},
        18: {'tags': {'highway': 'residential'}, 'coords': ll([(0, 1800), (200, 1800)])},
    }
    streets = {
        1: {'status': 'open', 'way_type': 'residential', 'osm_way_id': 10, 'osm_ways': []},
        2: {'status': 'open', 'way_type': 'residential', 'osm_way_id': 11, 'osm_ways': []},
        3: {'status': 'open', 'way_type': 'residential', 'osm_way_id': 12, 'osm_ways': []},
        4: {'status': 'open', 'way_type': 'primary', 'osm_way_id': 13, 'osm_ways': []},
        5: {'status': 'open', 'way_type': 'residential', 'osm_way_id': 15, 'osm_ways': []},
        6: {'status': 'open', 'way_type': 'residential', 'osm_way_id': 17, 'osm_ways': []},
        7: {'status': 'open', 'way_type': 'residential', 'osm_way_id': 999, 'osm_ways': []},   # spatial fallback
        8: {'status': 'open', 'way_type': 'service', 'osm_way_id': 10, 'osm_ways': []},
    }
    geoms = {1: [(0, 0), (200, 0)], 2: [(0, 300), (200, 300)], 3: [(0, 600), (200, 600)],
             4: [(0, 900), (300, 900)], 5: [(0, 1200), (200, 1200)], 6: [(0, 1500), (60, 1500)],
             7: [(0, 1802), (200, 1802)], 8: [(0, 0), (200, 0)]}
    edges_m = {k: LineString([(X0 + x, Y0 + y) for x, y in v]) for k, v in geoms.items()}
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            in_scope_frame(streets, edges_m, ways, tfm)
            fails.append('direct-match floor not enforced')
        except SystemExit:
            pass
    globals()['OSM_DIRECT_MIN'], saved = 0.0, OSM_DIRECT_MIN
    try:
        rows, rep = in_scope_frame(streets, edges_m, ways, tfm)
    finally:
        globals()['OSM_DIRECT_MIN'] = saved
    got = {r['edge_id']: r['reason'] for r in rows}
    want = {1: 'in_scope', 2: 'bridge', 3: 'in_scope', 4: 'dual_carriageway', 5: 'in_scope',
            6: 'roundabout', 7: 'in_scope', 8: 'ineligible'}
    check(f'in-scope reasons {got}', got == want)
    check('spatial fallback used', next(r for r in rows if r['edge_id'] == 7)['match'] == 'spatial')

    # ids
    try:
        assert_unique([face_uid('dc', 1, 'left'), face_uid('dc', 1, 'left')], 'faces')
        fails.append('duplicate face_uid accepted')
    except AssertionError:
        pass
    check('per-city ids differ', face_uid('dc', 1, 'left') != face_uid('houston', 1, 'left'))
    return fails


def cmd_selftest(args):
    res = doctest.testmod(sys.modules[__name__], optionflags=doctest.ELLIPSIS)
    fails = _selftest_scenes()
    import gis_face_raycast as rc
    res_rc = doctest.testmod(rc, optionflags=doctest.ELLIPSIS)
    fails += rc.selftest_scenes()
    if res_rc.failed:
        fails.append(f'gis_face_raycast doctests {res_rc.failed} failed')
    try:
        import whole_face
        res2 = doctest.testmod(whole_face, optionflags=doctest.ELLIPSIS)
        fails += whole_face.city_qc_selftest()
    except (ImportError, AttributeError) as e:
        res2 = None
        fails.append(f'whole_face city-qc not importable: {e}')
    print(f'selftest: gis_face_truth doctests {res.attempted - res.failed}/{res.attempted}; '
          + (f'whole_face doctests {res2.attempted - res2.failed}/{res2.attempted}; ' if res2 else '')
          + f'scenes {"OK" if not fails else "FAILED: " + "; ".join(fails)}')
    if res.failed or (res2 and res2.failed) or fails:
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('g1', help='line port vs SDOT sp_face.csv.gz (Seattle)')
    s.add_argument('--streets', required=True)
    s.add_argument('--sdot', required=True)
    s.add_argument('--sp-face', required=True)
    s.add_argument('--expect-sp-sha', default='3768d98a')
    s.add_argument('--out', default=str(OUT_DIR / 'g1'))
    s.add_argument('--dump-dir', help='write per-face outputs here (large; keep out of git)')
    s.add_argument('--only', nargs='*', help='run only these runs')
    s.add_argument('--frozen', action='store_true', help='refuse a dirty tree (gate-of-record run)')
    s.add_argument('--max-len-drift-m', type=float, default=0.05,
                   help='skip edges whose geodesic length moved more than this since the study (re-cut)')
    s.set_defaults(fn=cmd_g1)
    s = sub.add_parser('ownership', help='match open PS edges to the City centerline jurisdiction (Houston B2)')
    s.add_argument('--city', default='houston')
    s.add_argument('--streets', required=True)
    s.add_argument('--url', default=HOUSTON_LINKS)
    s.add_argument('--work', required=True, help='batch cache dir (resumable)')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_ownership)
    s = sub.add_parser('frame', help='freeze the filtered frame: eligible + in-scope (+ ownership) (B1/B2)')
    s.add_argument('--city', required=True, choices=sorted(CITY_CRS))
    s.add_argument('--streets', required=True)
    s.add_argument('--work', required=True, help='Overpass tile cache dir (resumable)')
    s.add_argument('--out', required=True)
    s.add_argument('--ownership', help='ownership.csv from the ownership subcommand')
    s.add_argument('--ownership-keep', default='COH', help='comma list of jurisdiction codes to keep')
    s.add_argument('--ownership-decided-by', default='', help='provenance of the keep rule (recorded)')
    s.add_argument('--ownership-column', default='jurisdiction', choices=('jurisdiction', 'pool'),
                   help="ownership.csv column the keep codes apply to ('pool': KEEP / COH_EXCLUDED / OTHER)")
    s.add_argument('--road-classes', help='comma list of matched ROAD_CLASS values to keep (e.g. LOCAL,MAJOR)')
    s.add_argument('--drop-private', action='store_true', help='drop edges whose matched OSM way is access=private|no')
    s.add_argument('--frozen', action='store_true', help='refuse a dirty tree (gate-of-record run)')
    s.set_defaults(fn=cmd_frame)
    s = sub.add_parser('streets', help='pull a city PS /v3/api/streets geojson with a manifest')
    s.add_argument('--city', required=True, choices=sorted(PS_SERVERS))
    s.add_argument('--out', required=True, help='output .geojson path')
    s.set_defaults(fn=cmd_streets)
    s = sub.add_parser('planimetrics', help='DC C1: pull the 9 Planimetrics layer-vintages + schema parity')
    s.add_argument('--work', required=True, help='batch cache dir (resumable)')
    s.add_argument('--out', required=True)
    s.add_argument('--years', help='comma list (default 2019,2021,2023)')
    s.set_defaults(fn=cmd_planimetrics)
    s = sub.add_parser('dc-medians', help='DC C2: per-face median rule; streets with no face left leave the frame')
    s.add_argument('--streets', required=True)
    s.add_argument('--frame', required=True)
    s.add_argument('--work', required=True, help='C1 planimetrics batch dir')
    s.add_argument('--out', required=True)
    s.add_argument('--frozen', action='store_true')
    s.set_defaults(fn=cmd_dc_medians)
    s = sub.add_parser('raycast', help='DC C4/C5: ray-cast kept faces of a QC split for all vintages')
    s.add_argument('--streets', required=True)
    s.add_argument('--faces', required=True, help='faces_c2.csv')
    s.add_argument('--qc', required=True, help='qc_holdout.csv')
    s.add_argument('--split', default='qc_a', help='comma list of qc_split values (qc_a first; study later)')
    s.add_argument('--work', required=True, help='C1 planimetrics batch dir')
    s.add_argument('--out', required=True)
    s.add_argument('--workers', type=int, default=4)
    s.add_argument('--limit', type=int, default=0, help='first N edges only (smoke test)')
    s.add_argument('--years', help='vintages to cast, comma list (default 2019,2021,2023); 2023 must be included')
    s.add_argument('--frozen', action='store_true')
    s.set_defaults(fn=cmd_raycast)
    s = sub.add_parser('g1b', help='DC C6: G1b(2-4) on QC-a')
    s.add_argument('--streets', required=True)
    s.add_argument('--raycast', required=True, help='raycast_qc_a.csv.gz')
    s.add_argument('--qc', required=True)
    s.add_argument('--work', required=True, help='dir with the Overpass cache (dc/raw)')
    s.add_argument('--out', required=True)
    s.add_argument('--frozen', action='store_true')
    s.set_defaults(fn=cmd_g1b)
    s = sub.add_parser('g2', help='DC C7: G2 on QC-a from the C3 label extract')
    s.add_argument('--raycast', required=True)
    s.add_argument('--qc', required=True)
    s.add_argument('--labels', required=True, help='dc_labels_c3.csv.gz')
    s.add_argument('--out', required=True)
    s.add_argument('--frozen', action='store_true')
    s.set_defaults(fn=cmd_g2)
    s = sub.add_parser('p0h', help='Houston P0-H items 1-6 + gap sensitivity on the frozen frame (B3/B5)')
    s.add_argument('--streets', required=True)
    s.add_argument('--frame', required=True, help='frame.csv from the frame subcommand')
    s.add_argument('--qc', required=True, help='qc_holdout.csv from whole_face.py city-qc')
    s.add_argument('--work', required=True, help='layer batch cache dir (resumable)')
    s.add_argument('--out', required=True)
    s.add_argument('--frozen', action='store_true', help='refuse a dirty tree (gate-of-record run)')
    s.set_defaults(fn=cmd_p0h)
    s = sub.add_parser('selftest', help='offline synthetic checks')
    s.set_defaults(fn=cmd_selftest)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    main()
