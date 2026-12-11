"""NoSidewalk Phase 0 census (issue #220, items 1 and 2): how much NoSidewalk truth Project
Sidewalk holds per city, and how dense and how right OpenStreetMap's sidewalk tags are.

A STUDY, not production: nothing here is wired into main.py or send_to_ps.py. Results are
written up in docs/nosidewalk-phase0/census.md.

Data sources, public HTTPS only (no database, no lab host):

* Project Sidewalk's public v3 API on every public city server listed by
  ``/v3/api/cities``: ``overallStats`` (km audited, label and validation totals),
  ``rawLabels?labelType=NoSidewalk`` (every NoSidewalk label with tags, validation and
  user), ``sidewalkPresence`` (PS's own per-side verdict: present / absent / unknown) and,
  for the OSM cities only, ``streets`` (geometry plus each edge's OSM way and direction).
* Overpass (overpass-api.de), one bbox query per OSM city: tags of every ``highway`` way,
  and the geometry of every ``highway=footway`` / ``footway=sidewalk`` way.
* Seattle only: SDOT's sidewalk inventory as joined to PS faces by the #5222 study
  (``sp_face.csv.gz`` from the Planning repo, ``reference/sidewalk-presence-sdot-study``).
* Laurens only: #209's expert face truth, ``docs/data/nosidewalk_laurens/faces.csv``, DEV
  split rows only (the test split is never read into any table).

Every HTTP response is cached gzipped under ``docs/nosidewalk-phase0/census_cache/`` and is
never fetched again, so ``report`` (and a re-run of ``labels`` / ``osm``) is reproducible from
the cache alone. A ``label_id`` or ``street_edge_id`` is per city, never global: every key
here is ``<city_id>:<id>``.

Usage::

    python scripts/nosidewalk_census.py labels            # fetch + per-city label census
    python scripts/nosidewalk_census.py osm --cities seattle-wa,laurens-ia,rio-linda-ca,...
    python scripts/nosidewalk_census.py osm --sp-face <path to sp_face.csv.gz>   # Seattle SDOT
    python scripts/nosidewalk_census.py report            # tables -> census_tables.md

Dependencies: stdlib + numpy; ``requests`` if installed (urllib otherwise).
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import requests
except ImportError:  # urllib fallback, see http_get
    requests = None

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / 'docs' / 'nosidewalk-phase0'
CACHE = OUT_DIR / 'census_cache'
CITIES_URL = 'https://sidewalk-sea.cs.washington.edu/v3/api/cities'
USER_AGENT = 'sidewalk-auto-labeler-census/1.0 (+https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220)'
PS_PAUSE_S = 1.5          # pause between Project Sidewalk requests (sequential, one at a time)
OVERPASS_URL = 'https://overpass-api.de/api/interpreter'
OVERPASS_BACKOFF_S = 30   # first back-off on overload; doubles each time (policy floor)
OVERPASS_TRIES = 6

# The two expert auditors of #209 (Laurens); "expert" below means a label by one of them.
EXPERT_USER_IDS = {'549187e0-82c9-4014-a48d-31f18083d575',   # jonfroehlich
                   '18b26a38-24ab-402d-a64e-158fc0bb8a8a'}   # mikey

PARALLEL_RADIUS_M = 20.0      # a sidewalk way this close to the centreline, on the face's side
PARALLEL_MAX_ANGLE_DEG = 30.0  # ... and within this angle of the street's tangent
PARALLEL_MIN_OFFSET_M = 2.0   # ... and at least this far off the centreline
PARALLEL_SAMPLE_STEP_M = 10.0  # sample spacing along the street (ends trimmed by half a step)
PARALLEL_MIN_HIT_FRAC = 0.5   # a face "has a parallel sidewalk" when >= this share of samples hit

SIDES = ('left', 'right')


# --- HTTP with a write-once cache -----------------------------------------------------------------

def _cache_paths(key):
    p = CACHE / key
    return p.with_name(p.name + '.gz'), p.with_name(p.name + '.meta.json')


def http_get(url, key, params=None, pause=PS_PAUSE_S, timeout=600):
    """GET `url` once and cache the body gzipped at CACHE/<key>.gz with a .meta.json beside it.

    A cached key is returned without touching the network. 2xx and 4xx answers are cached
    (a 404 means "this server has no such endpoint" and must not be re-asked); 5xx and
    network errors are not cached and raise. Returns (status, body_bytes)."""
    body_p, meta_p = _cache_paths(key)
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        return meta['status'], (gzip.decompress(body_p.read_bytes()) if body_p.exists() else b'')
    params = dict(params or {})
    if '/v3/api/' in url:
        params['utm_source'] = 'team'
    time.sleep(pause)
    if requests is not None:
        r = requests.get(url, params=params, headers={'User-Agent': USER_AGENT}, timeout=timeout)
        status, body, final = r.status_code, r.content, r.url
    else:
        import urllib.error
        import urllib.parse
        import urllib.request
        full = url + ('?' + urllib.parse.urlencode(params) if params else '')
        req = urllib.request.Request(full, headers={'User-Agent': USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status, body, final = r.status, r.read(), r.geturl()
        except urllib.error.HTTPError as e:
            status, body, final = e.code, e.read(), full
    if status >= 500:
        raise RuntimeError(f'{final}: HTTP {status}')
    body_p.parent.mkdir(parents=True, exist_ok=True)
    body_p.write_bytes(gzip.compress(body))
    meta_p.write_text(json.dumps({'url': final, 'status': status, 'bytes': len(body),
                                  'sha256': hashlib.sha256(body).hexdigest(),
                                  'fetched_at': datetime.now(timezone.utc).isoformat()}, indent=1))
    print(f'  fetched {key}: HTTP {status}, {len(body):,} bytes', flush=True)
    return status, body


def overpass_get(query, key):
    """One Overpass query, cached only when the 200 body is valid (has `elements`, no `remark`).

    429/502/504, "at capacity" and "too busy" answers are overload: back off exponentially from
    OVERPASS_BACKOFF_S on the same server (no mirror hopping). Anything else invalid stops."""
    body_p, meta_p = _cache_paths(key)
    if meta_p.exists():
        return json.loads(gzip.decompress(body_p.read_bytes()))
    wait = OVERPASS_BACKOFF_S
    for attempt in range(1, OVERPASS_TRIES + 1):
        r = requests.post(OVERPASS_URL, data={'data': query},
                          headers={'User-Agent': USER_AGENT}, timeout=900)
        text = r.text
        d = None
        if r.status_code == 200:
            try:
                d = json.loads(text)
            except ValueError:
                d = None
        # The "at capacity" marker is read only on a body that is not JSON: a valid answer can
        # carry the word in its data (e.g. an OSM `capacity=*` tag), which once read as overload.
        overload = r.status_code in (429, 502, 503, 504) or (
            d is None and ('capacity' in text or 'too busy' in text))
        if r.status_code == 200 and not overload:
            if d is not None and 'elements' in d and 'remark' not in d:
                body_p.parent.mkdir(parents=True, exist_ok=True)
                body_p.write_bytes(gzip.compress(r.content))
                meta_p.write_text(json.dumps({'url': OVERPASS_URL, 'status': 200, 'query': query,
                                              'bytes': len(r.content), 'elements': len(d['elements']),
                                              'osm_base': d.get('osm3s', {}).get('timestamp_osm_base'),
                                              'fetched_at': datetime.now(timezone.utc).isoformat()},
                                             indent=1))
                print(f'  overpass {key}: {len(d["elements"]):,} elements', flush=True)
                return d
            raise RuntimeError(f'overpass {key}: 200 without valid elements, or with a remark: '
                               f'{(d or {}).get("remark", text[:300])}')
        if not overload:
            raise RuntimeError(f'overpass {key}: HTTP {r.status_code}: {text[:300]}')
        print(f'  overpass {key}: overload (HTTP {r.status_code}), attempt {attempt}; '
              f'waiting {wait}s', flush=True)
        time.sleep(wait)
        wait = min(wait * 2, 900)   # exponential from 30 s, capped at 15 min
    raise RuntimeError(f'overpass {key}: still overloaded after {OVERPASS_TRIES} tries')


# --- small helpers --------------------------------------------------------------------------------

def read_csv_bytes(body):
    return list(csv.DictReader(io.StringIO(body.decode('utf-8-sig'))))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def load_cities():
    """Public city servers from /v3/api/cities (cached)."""
    status, body = http_get(CITIES_URL, 'cities.json', pause=0)
    cities = json.loads(body)['cities']
    return [c for c in cities if c.get('visibility') == 'public']


def parse_tags(s):
    """rawLabels CSV `tags` cell -> list of tag strings."""
    s = (s or '').strip()
    if not s or s in ('[]', '{}'):
        return []
    if s.startswith('['):
        try:
            return [str(t) for t in json.loads(s)]
        except ValueError:
            s = s.strip('[]')
    if s.startswith('{') and s.endswith('}'):
        s = s[1:-1]
    return [t.strip().strip('"') for t in s.split(',') if t.strip()]


# --- labels: the per-city census ------------------------------------------------------------------

def city_census(city):
    """Fetch (or read cached) overallStats, NoSidewalk rawLabels and sidewalkPresence for one
    city; return (summary row, tag Counter)."""
    cid, base = city['city_id'], city['url'].rstrip('/')
    row = {'city_id': cid, 'city': city['city_name_formatted'], 'country': city['country_id']}
    st, body = http_get(f'{base}/v3/api/overallStats', f'ps/{cid}/overallStats.json')
    if st == 200:
        o = json.loads(body)
        row['km_explorable'] = o.get('km_explorable')
        row['km_audited'] = o.get('km_explored_no_overlap')
        if o.get('km_explorable'):
            row['audited_km_share'] = round(o['km_explored_no_overlap'] / o['km_explorable'], 3)
        row['labels_all'] = (o.get('labels') or {}).get('count')
        row['ns_overall_stats'] = ((o.get('labels') or {}).get('NoSidewalk') or {}).get('count')
    st, body = http_get(f'{base}/v3/api/rawLabels', f'ps/{cid}/rawLabels_NoSidewalk.csv',
                        params={'labelType': 'NoSidewalk', 'filetype': 'csv'})
    tags = Counter()
    row['raw_status'] = st
    if st == 200:
        labs = read_csv_bytes(body)
        row['ns_labels'] = len(labs)
        row['ns_human'] = sum(1 for r in labs if r.get('label_source', 'human') != 'ai')
        row['ns_ai'] = sum(1 for r in labs if r.get('label_source') == 'ai')
        row['ns_validated_correct'] = sum(1 for r in labs if str(r.get('correct')).lower() == 'true')
        row['ns_validated_incorrect'] = sum(1 for r in labs if str(r.get('correct')).lower() == 'false')
        row['ns_with_any_vote'] = sum(1 for r in labs if int(r.get('agree_count') or 0)
                                      + int(r.get('disagree_count') or 0)
                                      + int(r.get('unsure_count') or 0) > 0)
        row['ns_expert'] = sum(1 for r in labs if r.get('user_id') in EXPERT_USER_IDS)
        row['ns_high_quality_user'] = sum(1 for r in labs
                                          if str(r.get('high_quality_user')).lower() == 'true')
        row['ns_users'] = len({r.get('user_id') for r in labs})
        row['ns_sided'] = sum(1 for r in labs if r.get('street_side') in SIDES)
        row['ns_tagged'] = 0
        for r in labs:
            t = parse_tags(r.get('tags'))
            row['ns_tagged'] += bool(t)
            tags.update(t)
        keys = {f'{cid}:{r["label_id"]}' for r in labs}
        assert len(keys) == len(labs), f'{cid}: duplicate label_id in rawLabels'
    st, body = http_get(f'{base}/v3/api/sidewalkPresence', f'ps/{cid}/sidewalkPresence.csv',
                        params={'filetype': 'csv'})
    row['presence_status'] = st
    if st == 200:
        sides = read_csv_bytes(body)
        open_sides = [s for s in sides if s.get('status') == 'open']
        edges = {s['street_edge_id'] for s in open_sides}
        aud = {s['street_edge_id'] for s in open_sides if int(s.get('audit_count') or 0) > 0}
        row['streets_open'] = len(edges)
        row['streets_audited'] = len(aud)
        row['audited_street_share'] = round(len(aud) / len(edges), 3) if edges else None
        pres = Counter(s['presence'] for s in open_sides)
        row['sides_present'] = pres.get('present', 0)
        row['sides_absent'] = pres.get('absent', 0)
        row['sides_absent_validated'] = sum(1 for s in open_sides if s['presence'] == 'absent'
                                            and int(s.get('validated_no_sidewalk_count') or 0) > 0)
        row['sides_absent_2plus'] = sum(1 for s in open_sides if s['presence'] == 'absent'
                                        and int(s.get('no_sidewalk_label_count') or 0) >= 2)
        decided = row['sides_present'] + row['sides_absent']
        row['absent_share_of_audited_sides'] = round(row['sides_absent'] / decided, 3) if decided else None
    return row, tags


def cmd_labels(args):
    """Per-city NoSidewalk census -> census_labels.csv and census_tags.csv."""
    cities = load_cities()
    if args.cities:
        want = set(args.cities.split(','))
        cities = [c for c in cities if c['city_id'] in want]
    rows, tag_rows, all_tags = [], [], Counter()
    for c in cities:
        print(c['city_id'], flush=True)
        try:
            row, tags = city_census(c)
        except Exception as e:  # one dead server must not stop the census; it is recorded
            print(f'  ERROR {c["city_id"]}: {e}', flush=True)
            row, tags = {'city_id': c['city_id'], 'city': c['city_name_formatted'],
                         'country': c['country_id'], 'error': str(e)[:200]}, Counter()
        rows.append(row)
        all_tags.update(tags)
        for t, n in tags.most_common():
            tag_rows.append({'city_id': c['city_id'], 'tag': t, 'count': n})
    fields = ['city_id', 'city', 'country', 'ns_labels', 'ns_validated_correct',
              'ns_validated_incorrect', 'ns_with_any_vote', 'ns_expert', 'ns_high_quality_user',
              'ns_human', 'ns_ai', 'ns_users', 'ns_sided', 'ns_tagged', 'ns_overall_stats',
              'labels_all', 'km_explorable', 'km_audited', 'audited_km_share', 'streets_open',
              'streets_audited', 'audited_street_share', 'sides_present', 'sides_absent',
              'sides_absent_validated', 'sides_absent_2plus', 'absent_share_of_audited_sides',
              'raw_status', 'presence_status', 'error']
    rows.sort(key=lambda r: -(r.get('ns_labels') or 0))
    write_csv(OUT_DIR / 'census_labels.csv', rows, fields)
    write_csv(OUT_DIR / 'census_tags.csv', tag_rows, ['city_id', 'tag', 'count'])
    print(f'labels: {len(rows)} cities -> {OUT_DIR / "census_labels.csv"}; '
          f'top tags {all_tags.most_common(8)}')


# --- osm: sidewalk-tag coverage and agreement -----------------------------------------------------

class LocalFrame:
    """Equirectangular metres around a reference point; fine at city scale."""

    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        self.kx = 111320.0 * math.cos(math.radians(lat0))
        self.ky = 110540.0

    def xy(self, coords):
        a = np.asarray(coords, dtype=float)
        return np.column_stack(((a[:, 0] - self.lon0) * self.kx, (a[:, 1] - self.lat0) * self.ky))


def osm_side_value(tags, osm_side):
    """OSM's call for one side ('left'/'right' of the way's drawn direction).

    Returns 'present', 'absent', 'separate', 'yes_unsided' or None (no sidewalk tag). A sided
    key (sidewalk:left / :right) beats sidewalk:both, which beats sidewalk=*. #201's
    osm_side_value folds 'separate' and 'yes' into 'present'; they are kept apart here so the
    value mix can be read, and folded only for agreement."""
    v = tags.get(f'sidewalk:{osm_side}') or tags.get('sidewalk:both')
    if v:
        return {'yes': 'present', 'no': 'absent', 'separate': 'separate'}.get(v)
    s = tags.get('sidewalk')
    if s is None:
        return None
    if s in ('no', 'none'):
        return 'absent'
    if s == 'both':
        return 'present'
    if s == 'separate':
        return 'separate'
    if s == 'yes':
        return 'yes_unsided'
    if s in ('left', 'right'):
        return 'present' if s == osm_side else 'absent'
    return None


class SegmentIndex:
    """Grid index over line segments (local metres) for the parallel-sidewalk test."""

    def __init__(self, segs, cell=25.0):
        self.a, self.b, self.cell = segs[:, 0:2], segs[:, 2:4], cell
        self.grid = defaultdict(list)
        for i, (ax, ay, bx, by) in enumerate(segs):
            for gx in range(int(math.floor(min(ax, bx) / cell)), int(math.floor(max(ax, bx) / cell)) + 1):
                for gy in range(int(math.floor(min(ay, by) / cell)), int(math.floor(max(ay, by) / cell)) + 1):
                    self.grid[(gx, gy)].append(i)

    def near(self, p, r):
        c = self.cell
        ids = set()
        for gx in range(int(math.floor((p[0] - r) / c)), int(math.floor((p[0] + r) / c)) + 1):
            for gy in range(int(math.floor((p[1] - r) / c)), int(math.floor((p[1] + r) / c)) + 1):
                ids.update(self.grid.get((gx, gy), ()))
        return np.fromiter(ids, dtype=int, count=len(ids))


def parallel_hits(line_xy, index):
    """For one street centreline (local metres), the share of sample points with a parallel
    sidewalk segment on its left and on its right: (left_frac, right_frac, n_samples)."""
    seg = np.diff(line_xy, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    keep = seglen > 1e-6
    if not keep.any():
        return None, None, 0
    seg, seglen, starts = seg[keep], seglen[keep], line_xy[:-1][keep]
    cum = np.concatenate(([0.0], np.cumsum(seglen)))
    total = cum[-1]
    step = PARALLEL_SAMPLE_STEP_M
    ds = np.arange(step / 2, total, step) if total > step else np.array([total / 2])
    hits = {'left': 0, 'right': 0}
    cos_max = math.cos(math.radians(PARALLEL_MAX_ANGLE_DEG))
    for d in ds:
        k = min(np.searchsorted(cum, d, side='right') - 1, len(seg) - 1)
        t = seg[k] / seglen[k]
        p = starts[k] + t * (d - cum[k])
        ids = index.near(p, PARALLEL_RADIUS_M)
        if not len(ids):
            continue
        a, b = index.a[ids], index.b[ids]
        ab = b - a
        L2 = (ab ** 2).sum(1)
        u = np.clip(((p - a) * ab).sum(1) / np.where(L2 > 0, L2, 1), 0, 1)
        q = a + ab * u[:, None]
        dist = np.hypot(*(q - p).T)
        cosang = np.abs((ab * t).sum(1)) / np.sqrt(np.where(L2 > 0, L2, 1))
        lat = (q - p) @ np.array([-t[1], t[0]])        # + = left of travel direction
        ok = (dist <= PARALLEL_RADIUS_M) & (cosang >= cos_max) & (np.abs(lat) >= PARALLEL_MIN_OFFSET_M)
        hits['left'] += bool((ok & (lat > 0)).any())
        hits['right'] += bool((ok & (lat < 0)).any())
    n = len(ds)
    return hits['left'] / n, hits['right'] / n, n


def overpass_query(bbox):
    """One query per city. The declared budget scales with the bbox, because Overpass admits a
    query by its declared timeout and maxsize: a small town asking for 1 GB waits for a slot."""
    s, w, n, e = bbox
    b = f'{s:.6f},{w:.6f},{n:.6f},{e:.6f}'
    area_deg2 = (n - s) * (e - w)
    timeout, maxsize = (120, 128 << 20) if area_deg2 < 0.01 else (600, 1 << 30)
    return (f'[out:json][timeout:{timeout}][maxsize:{maxsize}];\n'
            f'way["highway"]({b});\nout tags;\n'
            f'(way["highway"="footway"]({b});way["footway"="sidewalk"]({b}););\nout geom;\n')


def city_faces(city, sp_face=None, laurens_dev=None):
    """Per-face table for one OSM city: OSM tag call, parallel footways, PS verdict and (where
    given) SDOT / Laurens-dev truth."""
    cid, base = city['city_id'], city['url'].rstrip('/')
    st, body = http_get(f'{base}/v3/api/streets', f'ps/{cid}/streets.geojson',
                        params={'filetype': 'geojson'})
    assert st == 200, f'{cid}: streets HTTP {st}'
    feats = json.loads(body)['features']
    st, body = http_get(f'{base}/v3/api/sidewalkPresence', f'ps/{cid}/sidewalkPresence.csv',
                        params={'filetype': 'csv'})
    presence = {}
    if st == 200:
        for s in read_csv_bytes(body):
            presence[(int(s['street_edge_id']), s['street_side'])] = s
    feats = [f for f in feats if f['properties'].get('status') == 'open'
             and f['geometry'] and f['geometry']['type'] == 'LineString']
    allc = np.array([c for f in feats for c in f['geometry']['coordinates']])
    pad = 0.0005
    bbox = (allc[:, 1].min() - pad, allc[:, 0].min() - pad, allc[:, 1].max() + pad, allc[:, 0].max() + pad)
    osm = overpass_get(overpass_query(bbox), f'osm/{cid}.json')
    tags, footways, sidewalk_ways = {}, [], []
    for el in osm['elements']:
        if el.get('type') != 'way':
            continue
        t = el.get('tags', {})
        tags.setdefault(el['id'], t)
        if 'geometry' in el and t.get('footway') != 'crossing':
            g = [(p['lon'], p['lat']) for p in el['geometry']]
            footways.append(g)
            if t.get('footway') == 'sidewalk':
                sidewalk_ways.append(g)
    frame = LocalFrame(float(np.median(allc[:, 1])), float(np.median(allc[:, 0])))

    def seg_array(ways):
        out = []
        for g in ways:
            xy = frame.xy(g)
            if len(xy) > 1:
                out.append(np.hstack((xy[:-1], xy[1:])))
        return np.vstack(out) if out else np.zeros((0, 4))

    idx_sw = SegmentIndex(seg_array(sidewalk_ways)) if sidewalk_ways else None
    idx_fw = SegmentIndex(seg_array(footways)) if footways else None
    rows = []
    for f in feats:
        p = f['properties']
        eid, wid = int(p['street_edge_id']), p.get('osm_way_id')
        same = next((w.get('same_direction', True) for w in p.get('osm_ways') or []
                     if w.get('osm_way_id') == wid), True)
        t = tags.get(int(wid), {}) if wid else {}
        xy = frame.xy(f['geometry']['coordinates'])
        sw = parallel_hits(xy, idx_sw) if idx_sw else (0.0, 0.0, 0)
        fw = parallel_hits(xy, idx_fw) if idx_fw else (0.0, 0.0, 0)
        length = float(np.hypot(*np.diff(xy, axis=0).T).sum())
        for side in SIDES:
            osm_side = side if same else ('right' if side == 'left' else 'left')
            r = {'face_uid': f'{cid}:{eid}:{side}', 'city_id': cid, 'street_edge_id': eid,
                 'street_side': side, 'way_type': p.get('way_type'), 'len_m': round(length, 1),
                 'osm_way_id': wid, 'osm_way_found': bool(t), 'same_direction': same,
                 'osm_any_sidewalk_tag': any(k == 'sidewalk' or k.startswith('sidewalk:')
                                             for k in t),
                 'osm_tag_call': osm_side_value(t, osm_side),
                 'osm_raw': json.dumps({k: v for k, v in t.items()
                                        if k == 'sidewalk' or k.startswith('sidewalk:')},
                                       sort_keys=True),
                 'parallel_sidewalk_frac': round((sw[0] if side == 'left' else sw[1]) or 0, 3),
                 'parallel_footway_frac': round((fw[0] if side == 'left' else fw[1]) or 0, 3)}
            ps = presence.get((eid, side))
            r['ps_presence'] = ps['presence'] if ps else None
            r['ps_presence_basis'] = ps['presence_basis'] if ps else None
            if sp_face is not None:
                sd = sp_face.get((eid, side))
                r['sdot_truth2'] = (sd['truth2'] or None) if sd else None
                r['sp_m1'] = sd['m1'] if sd else None
            if laurens_dev is not None:
                r['laurens_dev_truth'] = laurens_dev.get((eid, side))
            r['osm_call'] = osm_combined_call(r)
            # "implied" reading: nothing mapped on this side = absent. Only sound where the
            # local mappers map sidewalks completely; reported beside the explicit call.
            r['osm_implied'] = r['osm_call'] or 'absent'
            rows.append(r)
    meta = {'bbox_s_w_n_e': bbox, 'osm_ways_with_tags': len(tags), 'footway_ways': len(footways),
            'footway_sidewalk_ways': len(sidewalk_ways),
            'osm_base': osm.get('osm3s', {}).get('timestamp_osm_base')}
    return rows, meta


def osm_combined_call(r):
    """Fold the tag call and the parallel footway=sidewalk test into present / absent / None."""
    t = r['osm_tag_call']
    if t in ('present', 'separate', 'yes_unsided'):
        return 'present'
    if t == 'absent':
        return 'absent'
    if r['parallel_sidewalk_frac'] >= PARALLEL_MIN_HIT_FRAC:
        return 'present'
    return None


def agreement(rows, truth_key, truth_absent, truth_present, call_key='osm_call'):
    """2x2 OSM call vs a truth, on faces where both exist; plus coverage of the truth faces."""
    tr = [r for r in rows if r.get(truth_key) in (truth_absent, truth_present)]
    both = [r for r in tr if r.get(call_key) in ('absent', 'present')]
    c = Counter((r[truth_key] == truth_absent, r[call_key] == 'absent') for r in both)
    tp, fn, fp, tn = c[(True, True)], c[(True, False)], c[(False, True)], c[(False, False)]
    n = tp + fn + fp + tn
    n_abs = sum(r[truth_key] == truth_absent for r in tr)
    out = {'truth_faces': len(tr), 'truth_absent': n_abs,
           'faces_with_osm_call': n, 'osm_call_coverage': round(n / len(tr), 3) if tr else None,
           'tp_absent': tp, 'fn': fn, 'fp': fp, 'tn': tn,
           # the share of ALL truth-absent faces that OSM calls absent (uncalled faces count as misses)
           'absent_found_of_all_truth_absent': round(tp / n_abs, 3) if n_abs else None}
    if n:
        po = (tp + tn) / n
        pe = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / n ** 2
        out.update({'accuracy': round(po, 3),
                    'kappa': round((po - pe) / (1 - pe), 3) if pe < 1 else None,
                    'precision_absent': round(tp / (tp + fp), 3) if tp + fp else None,
                    'recall_absent': round(tp / (tp + fn), 3) if tp + fn else None,
                    'precision_present': round(tn / (tn + fn), 3) if tn + fn else None})
    return out


def coverage(rows):
    """Tag coverage over one city's open PS faces (and streets)."""
    n = len(rows)
    streets = {r['street_edge_id']: r for r in rows}
    calls = Counter(r['osm_tag_call'] or 'no_tag' for r in rows)
    out = {'streets': len(streets), 'faces': n,
           'street_way_found_share': round(sum(r['osm_way_found'] for r in streets.values()) / len(streets), 3),
           'street_any_sidewalk_tag_share': round(sum(r['osm_any_sidewalk_tag'] for r in streets.values()) / len(streets), 3),
           'face_tag_call_share': round(sum(r['osm_tag_call'] is not None for r in rows) / n, 3),
           'face_parallel_sidewalk_share': round(sum(r['parallel_sidewalk_frac'] >= PARALLEL_MIN_HIT_FRAC for r in rows) / n, 3),
           'face_parallel_any_footway_share': round(sum(r['parallel_footway_frac'] >= PARALLEL_MIN_HIT_FRAC for r in rows) / n, 3),
           'face_combined_call_share': round(sum(r['osm_call'] is not None for r in rows) / n, 3)}
    for k in ('present', 'absent', 'separate', 'yes_unsided', 'no_tag'):
        out[f'face_tag_{k}'] = calls.get(k, 0)
    return out


def load_sp_face(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return {(int(r['street_edge_id']), r['ps_side']): r for r in csv.DictReader(f)}


def load_laurens_dev():
    """#209 face truth for DEV-split faces only (test rows are dropped on read)."""
    out = {}
    with open(REPO / 'docs' / 'data' / 'nosidewalk_laurens' / 'faces.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['split'] == 'dev' and r['truth'] in ('absent', 'present'):
                out[(int(r['street_edge_id']), r['street_side'])] = r['truth']
    return out


def cmd_osm(args):
    global OVERPASS_URL, OVERPASS_TRIES
    OVERPASS_URL, OVERPASS_TRIES = args.overpass_url, args.overpass_tries
    cities = {c['city_id']: c for c in load_cities()}
    sp_face = load_sp_face(args.sp_face) if args.sp_face else None
    cov_rows, agr_rows, metas, mix = [], [], {}, []
    for cid in args.cities.split(','):
        print(cid, flush=True)
        try:
            rows, meta = city_faces(cities[cid],
                                    sp_face=sp_face if cid == 'seattle-wa' else None,
                                    laurens_dev=load_laurens_dev() if cid == 'laurens-ia' else None)
        except RuntimeError as e:  # e.g. Overpass still overloaded: record it, keep the others
            print(f'  SKIPPED {cid}: {e}', flush=True)
            cov_rows.append({'city_id': cid, 'error': str(e)[:200]})
            continue
        metas[cid] = meta
        with gzip.open(CACHE / f'faces_{cid}.csv.gz', 'wt', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        cov = {'city_id': cid, **coverage(rows), 'osm_base': meta['osm_base']}
        cov_rows.append(cov)
        streets = {r['street_edge_id']: r for r in rows}
        for raw, n in Counter(r['osm_raw'] for r in streets.values()).most_common(12):
            mix.append({'city_id': cid, 'sidewalk_tags': raw, 'streets': n})
        # PS verdict vs OSM (Rio Linda: held-out blind audit, not scored; Laurens: dev only)
        if cid == 'laurens-ia':
            truths = [('#209 expert faces, dev split', 'laurens_dev_truth', 'absent', 'present')]
        elif cid != 'rio-linda-ca':
            truths = [('PS sidewalkPresence', 'ps_presence', 'absent', 'present')]
        else:
            truths = []
        if cid == 'seattle-wa' and sp_face is not None:
            truths.append(('SDOT (#5222 truth2)', 'sdot_truth2', 'none', 'present'))
        for name, key, a_val, p_val in truths:
            for call, how in (('osm_call', 'explicit'), ('osm_implied', 'implied')):
                agr_rows.append({'city_id': cid, 'truth': name, 'osm_reading': how,
                                 **agreement(rows, key, a_val, p_val, call)})
        if cid == 'seattle-wa' and sp_face is not None:
            sub = [r for r in rows if r.get('sdot_truth2') in ('none', 'present')]
            agr_rows.append({'city_id': cid, 'truth': 'SDOT (#5222 truth2)', 'osm_reading': 'tag only',
                             **agreement([{**r, 'tag_fold': fold(r['osm_tag_call'])} for r in sub],
                                         'sdot_truth2', 'none', 'present', 'tag_fold')})
            sub = [{**r, 'm1_call': 'absent' if r['sp_m1'] == 'none' else 'present'}
                   for r in sub if r.get('sp_m1')]
            agr_rows.append({'city_id': cid, 'truth': 'SDOT (#5222 truth2)',
                             'osm_reading': 'reference: PS m1 instead of OSM',
                             **agreement(sub, 'sdot_truth2', 'none', 'present', 'm1_call')})
        print(json.dumps(cov), flush=True)
    write_csv(OUT_DIR / 'census_osm_coverage.csv', cov_rows,
              list(dict.fromkeys(k for r in cov_rows for k in r)))
    write_csv(OUT_DIR / 'census_osm_agreement.csv', agr_rows,
              ['city_id', 'truth', 'osm_reading'] + [k for k in agr_rows[0]
                                                     if k not in ('city_id', 'truth', 'osm_reading')])
    write_csv(OUT_DIR / 'census_osm_tag_mix.csv', mix)
    (OUT_DIR / 'census_osm_meta.json').write_text(json.dumps(metas, indent=1))
    by_way = by_waytype([c for c in args.cities.split(',') if (CACHE / f'faces_{c}.csv.gz').exists()])
    write_csv(OUT_DIR / 'census_osm_by_waytype.csv', by_way)


def fold(tag_call):
    if tag_call in ('present', 'separate', 'yes_unsided'):
        return 'present'
    return tag_call


def by_waytype(cids):
    """Tag-call share per city and way type (from the cached face tables)."""
    out = []
    for cid in cids:
        with gzip.open(CACHE / f'faces_{cid}.csv.gz', 'rt', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        g = defaultdict(list)
        for r in rows:
            g[r['way_type']].append(r)
        for wt, rs in sorted(g.items(), key=lambda kv: -len(kv[1])):
            out.append({'city_id': cid, 'way_type': wt, 'faces': len(rs),
                        'tag_call_share': round(sum(bool(r['osm_tag_call']) for r in rs) / len(rs), 3),
                        'combined_call_share': round(sum(bool(r['osm_call']) for r in rs) / len(rs), 3),
                        'tag_absent_share': round(sum(r['osm_tag_call'] == 'absent' for r in rs) / len(rs), 3)})
    return out


# --- report ---------------------------------------------------------------------------------------

def md_table(rows, cols, heads=None):
    heads = heads or cols
    lines = ['| ' + ' | '.join(heads) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, '')
            if isinstance(v, float) or (isinstance(v, str) and v.replace('.', '', 1).isdigit() and '.' in v):
                v = f'{float(v):.3f}'
            elif isinstance(v, str) and v.isdigit():
                v = f'{int(v):,}'
            elif isinstance(v, int):
                v = f'{v:,}'
            cells.append(str(v if v not in (None, '') else '–'))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def cmd_report(args):
    """Rebuild every table from the cache-derived CSVs into census_tables.md."""
    def rd(name):
        p = OUT_DIR / name
        return list(csv.DictReader(open(p, encoding='utf-8'))) if p.exists() else []
    labels = rd('census_labels.csv')
    tags = rd('census_tags.csv')
    parts = ['## Per-city NoSidewalk census (public API)\n',
             md_table([r for r in labels if r.get('ns_labels')],
                      ['city_id', 'ns_labels', 'ns_validated_correct', 'ns_validated_incorrect',
                       'ns_expert', 'ns_high_quality_user', 'ns_ai', 'ns_users',
                       'sides_absent', 'sides_absent_validated', 'sides_absent_2plus',
                       'absent_share_of_audited_sides', 'streets_open', 'audited_street_share',
                       'audited_km_share'])]
    tot = Counter()
    for t in tags:
        tot[t['tag']] += int(t['count'])
    parts += ['\n## Tag frequencies, all cities\n',
              md_table([{'tag': k, 'count': v} for k, v in tot.most_common(20)], ['tag', 'count'])]
    # per-city share of NoSidewalk labels carrying each main tag (cities with >= 1,000 labels)
    main = [k for k, _ in tot.most_common(5)]
    by_city = defaultdict(dict)
    for t in tags:
        by_city[t['city_id']][t['tag']] = int(t['count'])
    piv = []
    for r in labels:
        n = int(r.get('ns_labels') or 0)
        if n >= 1000:
            row = {'city_id': r['city_id'], 'ns_labels': n,
                   'tagged': round(int(r['ns_tagged']) / n, 3)}
            row.update({k: round(by_city[r['city_id']].get(k, 0) / n, 3) for k in main})
            piv.append(row)
    write_csv(OUT_DIR / 'census_tag_shares.csv', piv)
    parts += ['\n## Tag shares per city (share of NoSidewalk labels; cities with >= 1,000)\n',
              md_table(piv, ['city_id', 'ns_labels', 'tagged'] + main)]
    for name, title in (('census_osm_coverage.csv', 'OSM coverage'),
                        ('census_osm_by_waytype.csv', 'OSM coverage by way type'),
                        ('census_osm_tag_mix.csv', 'OSM sidewalk tag mix (streets)'),
                        ('census_osm_agreement.csv', 'OSM agreement')):
        rows = rd(name)
        if rows:
            parts += [f'\n## {title}\n', md_table(rows, list(rows[0].keys()))]
    (OUT_DIR / 'census_tables.md').write_text('\n'.join(parts) + '\n', encoding='utf-8')
    print(f'report -> {OUT_DIR / "census_tables.md"}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('labels', help='per-city NoSidewalk census from the public API')
    a.add_argument('--cities', help='comma list of city_ids (default: every public city)')
    a.set_defaults(func=cmd_labels)
    a = sub.add_parser('osm', help='OSM sidewalk-tag coverage and agreement')
    a.add_argument('--cities', required=True, help='comma list of city_ids')
    a.add_argument('--sp-face', help='#5222 sp_face.csv.gz (Seattle SDOT truth)')
    a.add_argument('--overpass-url', default=OVERPASS_URL,
                   help='Overpass interpreter (a mirror only after the main one stayed overloaded)')
    a.add_argument('--overpass-tries', type=int, default=OVERPASS_TRIES)
    a.set_defaults(func=cmd_osm)
    a = sub.add_parser('report', help='markdown tables from the CSVs')
    a.set_defaults(func=cmd_report)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
