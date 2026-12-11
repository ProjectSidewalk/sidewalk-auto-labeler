"""Layer 2 pilot for issue #220: is a sidewalk *expected* on a street? (Laurens, IA; dev streets only)

A STUDY, not production. The write-up, the rule as written before scoring, and the results are in
docs/nosidewalk-phase0/expectation-pilot.md; small outputs go to docs/nosidewalk-phase0/expectation/.

Two expectation scores per Project Sidewalk street:

- P (policy): a transparent rule from OSM attributes (highway class, maxspeed, lanes, foot, sidewalk tags,
  building density within 100 m, distance to schools / shops / destinations, built-up area). It follows the
  FHWA sidewalk-provision table. P is fixed in the doc's "Rule as written first" section.
- L (learned): a small L2 logistic regression on the same features, predicting "the audited street carries an
  expert NoSidewalk label", with leave-one-street-out predictions.

Hard rule: the #209 test split is held out for a pre-registered test. Everything that touches truth or arm scores
uses dev-split study streets and non-study streets only. `load_labels` drops labels on test-split streets as it
reads them, and `load_dev_faces` drops test rows before any other column is read.

Subcommands:

    # ONE Overpass query (bbox of the Laurens streets + ~1.5 km); cached, never re-queried if the cache exists
    python scripts/nosidewalk_expectation.py fetch-osm
    # per-street OSM features for all 164 streets (geometry + OSM only: no truth)
    python scripts/nosidewalk_expectation.py features
    # P, L, outcomes, AUCs with street-bootstrap CIs, confusion, examples (dev + non-study only)
    python scripts/nosidewalk_expectation.py score

Stdlib + numpy + scipy (optimiser) + shapely/pyproj (geometry); requests for the one query.
"""
import argparse
import csv
import gzip
import io
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LAURENS = REPO_ROOT / 'docs' / 'data' / 'nosidewalk_laurens'
SNAP = LAURENS / 'snapshot_2026-12-09'
OUT = REPO_ROOT / 'docs' / 'nosidewalk-phase0' / 'expectation'
OSM_CACHE = OUT / 'overpass_laurens.json.gz'
RIG_CHECK = REPO_ROOT / 'docs' / 'nosidewalk-phase0' / 'rig_check' / 'rig_check_views.csv'

CITY = 'laurens'
SERVER = 'https://sidewalk-laurens.cs.washington.edu'
EXPERTS = {'549187e0-82c9-4014-a48d-31f18083d575': 'jon',
           '18b26a38-24ab-402d-a64e-158fc0bb8a8a': 'mikey'}
CUTOFF = '2026-12-09T04:20:00Z'
SEATTLE_TAU = 0.030465444287729196   # #201 tau_dev, frozen in #209 (applied to both sources)
SEED = 20261211
N_BOOT = 2000

OVERPASS_URL = 'https://overpass-api.de/api/interpreter'
USER_AGENT = 'sidewalk-auto-labeler-expectation-pilot/1.0'
BBOX_PAD_DEG = (0.0135, 0.0184)      # ~1.5 km in lat, lon at 42.8 N

# --- the rule's constants (docs "Rule as written first"; do not tune) -----------------------
ARTERIAL = {'primary', 'secondary', 'tertiary', 'primary_link', 'secondary_link', 'tertiary_link'}
ZERO_HIGHWAY = {'motorway', 'motorway_link', 'trunk', 'trunk_link'}
SCHOOL = {'school', 'kindergarten', 'college'}
DEST_AMENITY = {'place_of_worship', 'library', 'post_office', 'townhall', 'community_centre', 'restaurant',
                'cafe', 'fast_food', 'bar', 'pub', 'bank', 'pharmacy', 'clinic', 'doctors', 'dentist',
                'hospital', 'social_facility', 'fuel', 'marketplace', 'theatre', 'cinema', 'fire_station',
                'police'}
DEST_LEISURE = {'park', 'playground', 'sports_centre', 'swimming_pool'}
BUILT_LANDUSE = {'residential', 'commercial', 'retail', 'industrial', 'institutional', 'education'}
BLDG_BUFFER_M = 100.0
DEST_NEAR_M = 100.0
SCHOOL_NEAR_M = 400.0
DIST_CAP_M = 3000.0
NOT_EXPECTED_BELOW = 0.5
L2_PENALTY = 1.0
SQM_PER_ACRE = 4046.8564224


# --- io -------------------------------------------------------------------------------------

def read_csv(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + '\n', encoding='utf-8')


def street_link(edge):
    """Project Sidewalk link that opens the street in the audit view."""
    return f'{SERVER}/explore?streetEdgeId={edge}'


def uid(edge):
    return f'{CITY}:{edge}'


# --- the held-out split -----------------------------------------------------------------------

def split_by_street():
    """{edge: 'dev'|'test'} for the 110 study streets. Reads only the split column of faces.csv."""
    out = {}
    for r in read_csv(LAURENS / 'faces.csv'):
        if r['split']:
            out[int(r['street_edge_id'])] = r['split']
    return out


def load_dev_faces(path):
    """Rows of a per-face CSV (faces.csv, face_scores.csv) for DEV streets only.

    Test rows are discarded on read, before any other column is looked at."""
    return [r for r in read_csv(path) if r.get('split') == 'dev']


def load_labels(test_edges):
    """NoSidewalk labels at the cutoff from the snapshot's rawLabels CSV, minus every label on a test street.

    Returns dicts with `label_uid` = laurens:<label_id> (label ids are per city), edge, side, user class."""
    out = []
    for r in read_csv(SNAP / 'raw_labels.csv.gz'):
        edge = int(r['street_edge_id']) if r['street_edge_id'] else None
        if edge in test_edges:
            continue
        if r['label_type'] != 'NoSidewalk' or r['time_created'] > CUTOFF.replace('Z', ''):
            # time_created is ISO with Z; every row is before the cutoff (label_counts.json), checked again here
            if r['label_type'] == 'NoSidewalk':
                raise SystemExit(f"label {uid(r['label_id'])} after the cutoff")
            continue
        out.append({'label_uid': uid(r['label_id']), 'edge': edge,
                    'side': (r['street_side'] or '').strip() or None,
                    'expert': r['user_id'] in EXPERTS,
                    'tags': json.loads(r['tags'] or '[]')})
    uids = [x['label_uid'] for x in out]
    assert len(uids) == len(set(uids)), 'duplicate laurens label uid'
    return out


# --- OSM ------------------------------------------------------------------------------------

def streets_geojson():
    return json.loads((SNAP / 'streets.geojson').read_text(encoding='utf-8'))['features']


def laurens_bbox():
    xs, ys = [], []
    for f in streets_geojson():
        for x, y in f['geometry']['coordinates']:
            xs.append(x)
            ys.append(y)
    dlat, dlon = BBOX_PAD_DEG
    return (round(min(ys) - dlat, 5), round(min(xs) - dlon, 5), round(max(ys) + dlat, 5), round(max(xs) + dlon, 5))


def overpass_query(bbox):
    """The one query, as sent. NB: `out tags geom` drops relation members, so multipolygon relations
    (city limits, landuse relations) arrive with bounds only (amendment A1 in the doc)."""
    b = ','.join(str(v) for v in bbox)
    return f"""[out:json][timeout:180];
(
  way["highway"]({b});
  way["landuse"]({b});
  relation["landuse"]({b});
  relation["boundary"="administrative"]["admin_level"="8"]({b});
)->.geomset;
.geomset out tags geom;
(
  way["building"]({b});
  relation["building"]({b});
  nwr["amenity"]({b});
  nwr["shop"]({b});
  nwr["leisure"]({b});
)->.ptset;
.ptset out tags center;
"""


def overpass_ok(body):
    """A 200 body counts only if it is JSON with `elements` and no `remark`."""
    try:
        data = json.loads(body)
    except ValueError:
        return None
    if not isinstance(data, dict) or 'elements' not in data or data.get('remark'):
        return None
    return data


def cmd_fetch_osm(args):
    """Make exactly one Overpass request (retrying only on overload) and cache a valid answer."""
    import requests
    if OSM_CACHE.exists() and not args.force:
        print(f'cache exists, not querying: {OSM_CACHE}')
        return
    bbox = laurens_bbox()
    q = overpass_query(bbox)
    wait = 30.0
    for attempt in range(1, args.max_attempts + 1):
        t0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        try:
            r = requests.post(OVERPASS_URL, data={'data': q}, timeout=240,
                              headers={'User-Agent': USER_AGENT})
            status, body = r.status_code, r.text
        except requests.RequestException as e:
            status, body = None, str(e)
        overload = status in (429, 502, 503, 504) or 'at capacity' in body.lower() or 'too busy' in body.lower()
        data = overpass_ok(body) if status == 200 else None
        print(f'attempt {attempt} at {t0}: HTTP {status}, {len(body)} bytes, valid={data is not None}')
        if data is not None:
            data['_query'] = {'url': OVERPASS_URL, 'bbox': bbox, 'query': q, 'fetched_utc': t0,
                              'user_agent': USER_AGENT}
            raw = json.dumps(data, sort_keys=True).encode('utf-8')
            OUT.mkdir(parents=True, exist_ok=True)
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode='wb', mtime=0) as g:
                g.write(raw)
            OSM_CACHE.write_bytes(buf.getvalue())
            print(f'cached {len(data["elements"])} elements -> {OSM_CACHE}')
            return
        if not overload and status == 200:
            raise SystemExit(f'200 without usable elements (remark or bad JSON); not cached:\n{body[:500]}')
        if not overload:
            raise SystemExit(f'non-overload failure, not retrying: HTTP {status}\n{body[:500]}')
        print(f'overload; backing off {wait:.0f} s')
        time.sleep(wait)
        wait *= 2
    raise SystemExit('gave up after overload retries')


def load_osm():
    data = json.loads(gzip.decompress(OSM_CACHE.read_bytes()).decode('utf-8'))
    return data


# --- geometry -------------------------------------------------------------------------------

def local_projector(lat0, lon0):
    """lon/lat -> local metres (equirectangular about the town; error << 1 m over a few km)."""
    kx = 111320.0 * math.cos(math.radians(lat0))
    ky = 110574.0

    def f(lon, lat):
        return ((lon - lon0) * kx, (lat - lat0) * ky)
    return f


def parse_mph(v):
    if not v:
        return None
    s = str(v).strip().lower()
    try:
        if 'mph' in s:
            return float(s.replace('mph', '').strip())
        return float(s) / 1.609344          # OSM default unit is km/h
    except ValueError:
        return None


def parse_lanes(v):
    try:
        return float(str(v).split(';')[0])
    except (TypeError, ValueError):
        return None


def sidewalk_tag(tags):
    """Collapse the sidewalk tags into one string (e.g. 'both', 'no', 'separate', 'left:separate')."""
    vals = []
    for k in ('sidewalk', 'sidewalk:both', 'sidewalk:left', 'sidewalk:right'):
        if k in tags:
            vals.append(f'{k.split(":")[-1] if ":" in k else ""}{":" if ":" in k else ""}{tags[k]}')
    return ';'.join(vals)


def cmd_features(args):
    """Per-street features for every Laurens street (geometry and OSM only: no truth is read)."""
    from shapely.geometry import LineString, Point, Polygon, MultiPolygon
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    osm = load_osm()
    feats = streets_geojson()
    lat0 = np.mean([c[1] for f in feats for c in f['geometry']['coordinates']])
    lon0 = np.mean([c[0] for f in feats for c in f['geometry']['coordinates']])
    proj = local_projector(lat0, lon0)

    def line_of(coords):
        return LineString([proj(x, y) for x, y in coords])

    ways = {}
    landuse_polys, city_polys = [], []
    buildings, schools, shops, dests = [], [], [], []
    for el in osm['elements']:
        tags = el.get('tags', {})
        if 'geometry' in el and el['type'] == 'way':
            if 'highway' in tags:
                ways[el['id']] = tags
            if tags.get('landuse') in BUILT_LANDUSE and len(el['geometry']) >= 4:
                landuse_polys.append(Polygon([proj(g['lon'], g['lat']) for g in el['geometry']]))
        elif el['type'] == 'relation' and tags.get('boundary') == 'administrative' and 'members' not in el:
            # Amendment A1: the cached query used `out tags geom`, which drops relation members, so the
            # city-limits polygon is not in the cache; only its bounds are. One query only, so the bounds box
            # stands in for the city limits.
            b = el.get('bounds')
            if b:
                x0, y0 = proj(b['minlon'], b['minlat'])
                x1, y1 = proj(b['maxlon'], b['maxlat'])
                city_polys.append((tags.get('name', ''), Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])))
        elif el['type'] == 'relation' and 'members' in el:
            rings = [m for m in el['members'] if m.get('type') == 'way' and m.get('role') == 'outer'
                     and m.get('geometry')]
            polys = _rings_to_polys([[proj(g['lon'], g['lat']) for g in m['geometry']] for m in rings])
            if tags.get('boundary') == 'administrative':
                city_polys.append((tags.get('name', ''), polys))
            elif tags.get('landuse') in BUILT_LANDUSE:
                landuse_polys.append(polys)
        if 'center' in el or (el['type'] == 'node' and 'lat' in el):
            c = el.get('center') or {'lat': el['lat'], 'lon': el['lon']}
            p = Point(proj(c['lon'], c['lat']))
            if 'building' in tags:
                buildings.append(p)
            if tags.get('amenity') in SCHOOL:
                schools.append(p)
            if 'shop' in tags:
                shops.append(p)
            if tags.get('amenity') in DEST_AMENITY or tags.get('leisure') in DEST_LEISURE:
                dests.append(p)
    landuse = unary_union([p.buffer(0) for p in landuse_polys]) if landuse_polys else None
    city = [p for n, p in city_polys if n.lower() == 'laurens']
    city_poly = unary_union(city) if city else None
    btree = STRtree(buildings)

    def nearest(points, geom):
        if not points:
            return DIST_CAP_M
        return min(DIST_CAP_M, min(geom.distance(p) for p in points))

    rows = []
    for f in feats:
        pr = f['properties']
        edge = int(pr['street_edge_id'])
        line = line_of(f['geometry']['coordinates'])
        # the OSM way covering most of the street
        ows = sorted(pr.get('osm_ways') or [{'osm_way_id': pr['osm_way_id'], 'street_from_frac': 0,
                                               'street_to_frac': 1}],
                     key=lambda w: -((w.get('street_to_frac') or 0) - (w.get('street_from_frac') or 0)))
        wid = ows[0]['osm_way_id']
        tags = ways.get(wid, {})
        buf = line.buffer(BLDG_BUFFER_M)
        n_bldg = sum(1 for i in btree.query(buf) if buf.contains(buildings[i]))
        acres = buf.area / SQM_PER_ACRE
        mid = line.interpolate(0.5, normalized=True)
        in_landuse = bool(landuse is not None and landuse.contains(mid))
        in_city = bool(city_poly.contains(mid)) if city_poly is not None else None
        bpa = n_bldg / acres
        built_up = (in_city if in_city is not None else True) and (in_landuse or bpa >= 1.0)
        mph = parse_mph(tags.get('maxspeed')) or parse_mph(pr.get('max_speed'))
        rows.append({
            'street_uid': uid(edge), 'street_edge_id': edge, 'osm_way_id': wid, 'osm_found': bool(tags),
            'ps_way_type': pr['way_type'], 'highway': tags.get('highway', pr['way_type']),
            'name': tags.get('name', ''), 'len_m': round(line.length, 1),
            'maxspeed_mph': '' if mph is None else round(mph, 1),
            'lanes': tags.get('lanes', ''), 'foot': tags.get('foot', ''), 'sidewalk_tags': sidewalk_tag(tags),
            'n_bldg_100m': n_bldg, 'bldg_per_acre': round(bpa, 3),
            'd_school_m': round(nearest(schools, line), 1), 'd_shop_m': round(nearest(shops, line), 1),
            'd_amenity_m': round(nearest(dests, line), 1),
            'in_landuse': in_landuse, 'in_city_limits': '' if in_city is None else in_city,
            'built_up': built_up, 'link': street_link(edge)})
    rows.sort(key=lambda r: r['street_edge_id'])
    rows = [dict(r, **policy_score(r)) for r in rows]
    rows = [dict(r, **policy_score_alt(r)) for r in rows]
    write_csv(OUT / 'street_features.csv', rows, list(rows[0].keys()))
    summ = {'n_streets': len(rows), 'osm_found': sum(r['osm_found'] for r in rows),
            'city_limits_relation': bool(city), 'n_buildings': len(buildings), 'n_schools': len(schools),
            'n_shops': len(shops), 'n_destinations': len(dests), 'n_landuse_polys': len(landuse_polys),
            'highway': dict(Counter(r['highway'] for r in rows)),
            'sidewalk_tags': dict(Counter(r['sidewalk_tags'] for r in rows)),
            'maxspeed': dict(Counter(str(r['maxspeed_mph']) for r in rows)),
            'lanes': dict(Counter(r['lanes'] for r in rows)), 'foot': dict(Counter(r['foot'] for r in rows)),
            'built_up': dict(Counter(str(r['built_up']) for r in rows)),
            'P_not_expected_all_streets': sum(r['P_call'] == 'not_expected' for r in rows),
            'osm_elements': len(osm['elements']), 'osm_fetched_utc': osm['_query']['fetched_utc']}
    write_json(OUT / 'features_summary.json', summ)
    print(json.dumps(summ, indent=1))


def _rings_to_polys(rings):
    """Join outer-ring way pieces into polygons (endpoints matched exactly)."""
    from shapely.geometry import Polygon
    from shapely.ops import linemerge, unary_union
    from shapely.geometry import LineString
    merged = linemerge([LineString(r) for r in rings if len(r) >= 2])
    parts = getattr(merged, 'geoms', [merged])
    polys = [Polygon(p.coords) for p in parts if p.is_ring]
    return unary_union(polys) if polys else Polygon()


# --- P: the rule as written first -----------------------------------------------------------

def _truthy(v):
    return str(v).strip().lower() in ('true', '1', 'yes')


def policy_score(r):
    """The P rule, exactly as in the doc's "Rule as written first" section. Returns P and its call."""
    hw = r['highway']
    built = _truthy(r['built_up'])
    sw = r['sidewalk_tags']
    mph = float(r['maxspeed_mph']) if r['maxspeed_mph'] not in ('', None) else None
    lanes = parse_lanes(r['lanes'])
    reason = []
    if hw in ZERO_HIGHWAY or r['foot'] == 'no' or 'separate' in sw:
        return {'P': 0.0, 'P_call': 'not_expected', 'P_reason': 'zero:limited-access/foot=no/separate'}
    bpa = float(r['bldg_per_acre'])
    if hw in ARTERIAL:
        p = 1.0 if built else 0.3
        reason.append(f'arterial {"built-up" if built else "rural"}')
    else:
        p = 1.0 if bpa >= 4 else 0.67 if bpa >= 1 else 0.33 if bpa > 0 else 0.1
        reason.append(f'local {bpa:.2f} bldg/acre')
    if float(r['d_shop_m']) <= DEST_NEAR_M or float(r['d_amenity_m']) <= DEST_NEAR_M:
        if p < 0.85:
            reason.append('raised: destination <= 100 m')
        p = max(p, 0.85)
    if float(r['d_school_m']) <= SCHOOL_NEAR_M:
        if p < 0.85:
            reason.append('raised: school <= 400 m')
        p = max(p, 0.85)
    if lanes is not None and lanes >= 4 and built:
        p = 1.0
        reason.append('4+ lanes built-up')
    if mph is not None and mph >= 45 and not built:
        p = min(p, 0.3)
        reason.append('lowered: >=45 mph rural')
    return {'P': round(p, 3), 'P_call': 'not_expected' if p < NOT_EXPECTED_BELOW else 'expected',
            'P_reason': '; '.join(reason)}


def policy_score_alt(r):
    """Amendment A2 (post hoc, after seeing that OSM maps 45 buildings and no residential landuse in Laurens):
    the same rule with the density term replaced by the FHWA middle row. Inside the city limits a local street
    gets 0.67 and an arterial is built-up (1.0). Everything else as in `policy_score`. Exploratory only."""
    r2 = dict(r, built_up=_truthy(r['in_city_limits']) if r['in_city_limits'] != '' else True,
              bldg_per_acre=max(float(r['bldg_per_acre']), 1.0))
    out = policy_score(r2)
    return {'P_alt': out['P'], 'P_alt_call': out['P_call']}


# --- L: logistic regression -----------------------------------------------------------------

L_FEATURES = ('is_arterial', 'log_bpa', 'log_d_school', 'log_d_shop', 'log_d_amenity', 'built_up',
              'fast45', 'lanes3', 'foot_no', 'any_sidewalk_tag')


def design_row(r):
    lanes = parse_lanes(r['lanes'])
    mph = float(r['maxspeed_mph']) if r['maxspeed_mph'] not in ('', None) else None
    return [float(r['highway'] in ARTERIAL), math.log1p(float(r['bldg_per_acre'])),
            math.log(max(float(r['d_school_m']), 1.0)), math.log(max(float(r['d_shop_m']), 1.0)),
            math.log(max(float(r['d_amenity_m']), 1.0)), float(_truthy(r['built_up'])),
            float(mph is not None and mph >= 45), float(lanes is not None and lanes >= 3),
            float(r['foot'] == 'no'), float(bool(r['sidewalk_tags']))]


def fit_logistic(X, y, penalty=L2_PENALTY):
    """L2-penalised logistic regression on standardised X (intercept unpenalised). Returns predict(X)."""
    from scipy.optimize import minimize
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])

    def nll(w):
        z = Z @ w
        ll = np.sum(y * z - np.logaddexp(0, z))
        return -ll + 0.5 * penalty * np.sum(w[1:] ** 2)

    def grad(w):
        p = 1 / (1 + np.exp(-(Z @ w)))
        g = -(Z.T @ (y - p))
        g[1:] += penalty * w[1:]
        return g
    w = minimize(nll, np.zeros(Z.shape[1]), jac=grad, method='L-BFGS-B').x

    def predict(Xn):
        Zn = np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd])
        return 1 / (1 + np.exp(-(Zn @ w)))
    predict.coef = dict(zip(('intercept',) + L_FEATURES, [round(float(v), 4) for v in w]))
    return predict


def loo_predictions(X, y):
    out = np.zeros(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool)
        m[i] = False
        out[i] = fit_logistic(X[m], y[m])(X[i:i + 1])[0]
    return out


# --- metrics --------------------------------------------------------------------------------

def auc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def street_bootstrap(units, fn, n_boot=N_BOOT, seed=SEED):
    """Central 95% CI of fn(resampled units). `units` is a list of per-street row lists."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(units), len(units))
        v = fn([row for i in idx for row in units[i]])
        if v is not None:
            vals.append(v)
    if len(vals) < n_boot * 0.5:
        return None
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def auc_with_ci(rows, score_key, label_key):
    """AUC of `score_key` for label 1 vs 0, with a street-cluster bootstrap CI (rows carry street_edge_id)."""
    def fn(rs):
        return auc([r[score_key] for r in rs if r[label_key] == 1], [r[score_key] for r in rs if r[label_key] == 0])
    by = defaultdict(list)
    for r in rows:
        by[r['street_edge_id']].append(r)
    pt = fn(rows)
    return {'auc': None if pt is None else round(pt, 3), 'ci95': street_bootstrap(list(by.values()), fn),
            'n_pos': sum(r[label_key] == 1 for r in rows), 'n_neg': sum(r[label_key] == 0 for r in rows),
            'n_streets': len(by)}


# --- score ----------------------------------------------------------------------------------

def cmd_score(args):  # noqa: C901  (one linear report)
    split = split_by_street()
    test_edges = {e for e, s in split.items() if s == 'test'}
    dev_edges = {e for e, s in split.items() if s == 'dev'}
    feats = {int(r['street_edge_id']): r for r in read_csv(OUT / 'street_features.csv')}
    status = {int(r['street_edge_id']): r for r in read_csv(LAURENS / 'streets_status.csv')}
    labels = load_labels(test_edges)
    assert not any(l['edge'] in test_edges for l in labels)

    # tasks: which non-study streets have a completed audit (any user) by the cutoff
    completed = set()
    for t in read_csv(SNAP / 'audit_tasks.csv'):
        e = int(t['street_edge_id'])
        if e in test_edges:
            continue
        if t['completed'] in ('t', 'true', 'True') and t['task_end'] and \
                t['task_end'].replace(' ', 'T')[:19] <= CUTOFF[:19]:
            completed.add(e)

    lab_by = defaultdict(lambda: {'expert': 0, 'crowd': 0, 'expert_sideless': 0, 'no_sidewalks_tag': 0})
    for l in labels:
        if l['edge'] is None:
            continue
        d = lab_by[l['edge']]
        d['expert' if l['expert'] else 'crowd'] += 1
        if l['expert'] and l['side'] is None:
            d['expert_sideless'] += 1
        if 'street has no sidewalks' in l['tags']:
            d['no_sidewalks_tag'] += 1

    # ---- street table: every non-test street, with P and its labelling --------------------
    streets = []
    for e, fr in sorted(feats.items()):
        if e in test_edges:
            continue
        st = status[e]
        grp = 'dev' if e in dev_edges else 'non_study'
        lb = lab_by[e]
        streets.append({**{k: fr[k] for k in ('street_uid', 'street_edge_id', 'highway', 'name', 'len_m',
                                              'maxspeed_mph', 'lanes', 'foot', 'sidewalk_tags', 'bldg_per_acre',
                                              'd_school_m', 'd_shop_m', 'd_amenity_m', 'built_up', 'P', 'P_call',
                                              'P_reason', 'link')},
                        'street_edge_id': e, 'P': float(fr['P']), 'P_alt': float(fr['P_alt']), 'group': grp,
                        'audit_status': st['audit_status'], 'eligible': st['eligible'],
                        'audit_completed_any': e in completed or grp == 'dev',
                        'n_expert_ns': lb['expert'], 'n_crowd_ns': lb['crowd'],
                        'n_expert_ns_sideless': lb['expert_sideless'], 'n_tag_no_sidewalks': lb['no_sidewalks_tag'],
                        'expert_labelled': int(lb['expert'] > 0), 'any_labelled': int(lb['expert'] + lb['crowd'] > 0)})
    # cross-check the label counts against #209's streets_status (non-test streets only)
    for s in streets:
        assert s['n_expert_ns'] == int(status[s['street_edge_id']]['n_expert_ns']), s['street_uid']

    # ---- L: training population and leave-one-street-out ---------------------------------
    train = [s for s in streets if s['audit_completed_any']]
    X = np.array([design_row(feats[s['street_edge_id']]) for s in train])
    y = np.array([s['expert_labelled'] for s in train], float)
    oof = loo_predictions(X, y)
    for s, p in zip(train, oof):
        s['L'] = round(float(p), 4)
    full = fit_logistic(X, y)
    # L for streets outside training (descriptive only): the full fit
    for s in streets:
        if 'L' not in s:
            s['L'] = round(float(full(np.array([design_row(feats[s['street_edge_id']])]))[0]), 4)
            s['L_in_sample'] = 'not_in_training'
        else:
            s['L_in_sample'] = 'loo'
    # dev-only L (sensitivity: the non-study negatives are mostly streets experts never audited)
    dev_train = [s for s in train if s['group'] == 'dev']
    Xd = np.array([design_row(feats[s['street_edge_id']]) for s in dev_train])
    yd = np.array([s['expert_labelled'] for s in dev_train], float)
    for s, p in zip(dev_train, loo_predictions(Xd, yd)):
        s['L_dev_only'] = round(float(p), 4)

    res = {'cutoff': CUTOFF, 'seed': SEED, 'n_boot': N_BOOT, 'seattle_tau': SEATTLE_TAU,
           'L_coef_full_fit': full.coef, 'L_penalty': L2_PENALTY,
           'populations': {'train_streets': len(train), 'train_dev': len(dev_train),
                           'train_non_study': len(train) - len(dev_train),
                           'train_labelled': int(y.sum())}}

    # ---- Q2: does P / L explain whether an audited street carries an expert NS label? ------
    q2 = {}
    for name, pop in (('train_all', train), ('dev_only', dev_train),
                      ('non_study_completed', [s for s in train if s['group'] == 'non_study'])):
        q2[name] = {k: auc_with_ci(pop, k, 'expert_labelled') for k in ('P', 'P_alt', 'L')}
    q2['dev_only']['L_dev_only'] = auc_with_ci(dev_train, 'L_dev_only', 'expert_labelled')
    q2['non_study_completed']['P_any_user'] = auc_with_ci(
        [s for s in train if s['group'] == 'non_study'], 'P', 'any_labelled')
    res['q2_street_labelled'] = q2

    # confusion of P call against expert labelling (training streets)
    conf = Counter((s['P_call'], 'labelled' if s['expert_labelled'] else 'unlabelled') for s in train)
    res['confusion_P_vs_expert_label_train'] = {f'{a}|{b}': n for (a, b), n in sorted(conf.items())}
    conf_dev = Counter((s['P_call'], 'labelled' if s['expert_labelled'] else 'unlabelled') for s in dev_train)
    res['confusion_P_vs_expert_label_dev'] = {f'{a}|{b}': n for (a, b), n in sorted(conf_dev.items())}

    # ---- all non-study streets: where experts did and did not label ----------------------
    ns = [s for s in streets if s['group'] == 'non_study']
    res['non_study_descriptive'] = {
        'n_streets': len(ns),
        'by_audit_status': {a: {'n': sum(s['audit_status'] == a for s in ns),
                                'expert_labelled': sum(s['audit_status'] == a and s['expert_labelled'] for s in ns),
                                'any_labelled': sum(s['audit_status'] == a and s['any_labelled'] for s in ns),
                                'P_not_expected': sum(s['audit_status'] == a and s['P_call'] == 'not_expected'
                                                      for s in ns)}
                            for a in sorted({s['audit_status'] for s in ns})},
        'by_P_call': {c: {'n': sum(s['P_call'] == c for s in ns),
                          'expert_labelled': sum(s['P_call'] == c and s['expert_labelled'] for s in ns),
                          'any_labelled': sum(s['P_call'] == c and s['any_labelled'] for s in ns)}
                      for c in ('expert', 'not_expected', 'expected') if c != 'expert'},
        'by_highway': {h: {'n': sum(s['highway'] == h for s in ns),
                           'expert_labelled': sum(s['highway'] == h and s['expert_labelled'] for s in ns),
                           'any_labelled': sum(s['highway'] == h and s['any_labelled'] for s in ns)}
                       for h in sorted({s['highway'] for s in ns})},
        'expert_ns_labels': sum(s['n_expert_ns'] for s in ns), 'crowd_ns_labels': sum(s['n_crowd_ns'] for s in ns)}

    # ---- Q1: group a (labelled absent sides) vs group b (arm says absent, no label), DEV only --
    sc = {r['face_uid']: r for r in load_dev_faces(LAURENS / 'face_scores.csv')}
    faces = load_dev_faces(LAURENS / 'faces.csv')
    assert all(int(r['street_edge_id']) in dev_edges for r in faces)
    by_street = {s['street_edge_id']: s for s in streets}
    face_rows = []
    for r in faces:
        e = int(r['street_edge_id'])
        s = sc.get(r['face_uid'], {})

        def fv(k):
            v = s.get(k, '')
            return float(v) if v not in ('', None) else None
        mly, gsv = fv('score_mly'), fv('score_gsv')
        face_rows.append({'face_uid': r['face_uid'], 'street_edge_id': e, 'truth': r['truth'], 'tier': r['tier'],
                          'way_type': r['way_type'], 'score_mly': mly, 'score_gsv': gsv,
                          'P': by_street[e]['P'], 'P_call': by_street[e]['P_call'], 'P_alt': by_street[e]['P_alt'],
                          'L': by_street[e]['L'],
                          'L_dev_only': by_street[e].get('L_dev_only'),
                          'link': street_link(e)})
    q1 = {}
    rule_defs = {
        'mly': lambda f: f['score_mly'] is not None and f['score_mly'] <= SEATTLE_TAU,
        'gsv': lambda f: f['score_gsv'] is not None and f['score_gsv'] <= SEATTLE_TAU,
        'either': lambda f: any(v is not None and v <= SEATTLE_TAU for v in (f['score_mly'], f['score_gsv'])),
    }
    for name, low in rule_defs.items():
        a = [f for f in face_rows if f['truth'] == 'absent']
        b = [f for f in face_rows if f['truth'] in ('present', 'unknown') and low(f)]
        rows = [dict(f, grp=1) for f in a] + [dict(f, grp=0) for f in b]
        q1[name] = {'n_a': len(a), 'n_b': len(b), 'b_faces': [f['face_uid'] for f in b],
                    'b_low_expectation_P': sum(f['P_call'] == 'not_expected' for f in b),
                    'a_low_expectation_P': sum(f['P_call'] == 'not_expected' for f in a),
                    'P_auc_a_vs_b': auc_with_ci(rows, 'P', 'grp') if b else None,
                    'L_auc_a_vs_b': auc_with_ci(rows, 'L', 'grp') if b else None,
                    'P_alt_auc_a_vs_b': auc_with_ci(rows, 'P_alt', 'grp') if b else None}
    # also: arm-absent faces split by labelled / not, at the dev-refit taus frozen in #209 (sensitivity)
    taus = json.loads((LAURENS / 'metrics.json').read_text(encoding='utf-8'))['frozen_taus']
    res['frozen_taus_209'] = taus
    for src in ('mly', 'gsv'):
        t = float(taus[f'refit_{src}'])   # dev-refit taus from #209 (fit on dev streets only)
        b = [f for f in face_rows if f['truth'] in ('present', 'unknown') and f[f'score_{src}'] is not None
             and f[f'score_{src}'] <= t]
        q1[f'{src}@refit_tau'] = {'tau': t, 'n_b': len(b), 'b_faces': [f['face_uid'] for f in b],
                                  'b_low_expectation_P': sum(f['P_call'] == 'not_expected' for f in b)}
    res['q1_group_a_vs_b_dev'] = q1
    res['dev_faces'] = dict(Counter(f['truth'] for f in face_rows))
    res['dev_absent_faces_by_P_call'] = dict(Counter(f['P_call'] for f in face_rows if f['truth'] == 'absent'))
    res['dev_present_faces_by_P_call'] = dict(Counter(f['P_call'] for f in face_rows if f['truth'] == 'present'))
    res['dev_face_auc_absent_vs_present'] = {
        k: auc_with_ci([dict(f, y=int(f['truth'] == 'absent')) for f in face_rows
                        if f['truth'] in ('absent', 'present')], k, 'y') for k in ('P', 'P_alt', 'L')}

    # ---- the coordinator's candidates: dev streets with both faces present but low views ------
    cand = {}
    if RIG_CHECK.exists():
        views = read_csv(RIG_CHECK)
        vb = defaultdict(lambda: [0, 0])
        for v in views:
            vb[v['face_uid']][0] += 1
            vb[v['face_uid']][1] += v['low'] == 'True'
        for e in (18, 30, 82):
            s = by_street[e]
            cand[uid(e)] = {k: s[k] for k in ('highway', 'name', 'len_m', 'bldg_per_acre', 'd_school_m',
                                               'd_shop_m', 'd_amenity_m', 'built_up', 'P', 'P_call',
                                               'P_reason', 'P_alt', 'L', 'link')}
            cand[uid(e)]['faces'] = {f['face_uid']: {'truth': f['truth'], 'score_mly': f['score_mly'],
                                                     'score_gsv': f['score_gsv'],
                                                     'low_views_of_views': vb[f['face_uid']]}
                                     for f in face_rows if f['street_edge_id'] == e}
    res['rig_check_candidates'] = cand

    # ---- examples ---------------------------------------------------------------------------
    keep = ('street_uid', 'group', 'audit_status', 'highway', 'name', 'bldg_per_acre', 'd_school_m', 'd_shop_m',
            'P', 'P_reason', 'L', 'n_expert_ns', 'n_crowd_ns', 'link')
    res['examples_P_not_expected_but_expert_labelled'] = [
        {k: s[k] for k in keep} for s in streets if s['P_call'] == 'not_expected' and s['expert_labelled']]
    res['examples_P_expected_but_unlabelled_completed'] = [
        {k: s[k] for k in keep} for s in train if s['P_call'] == 'expected' and not s['expert_labelled']]

    fields = ['street_uid', 'street_edge_id', 'group', 'audit_status', 'eligible', 'audit_completed_any',
              'highway', 'name', 'len_m', 'maxspeed_mph', 'lanes', 'foot', 'sidewalk_tags', 'bldg_per_acre',
              'd_school_m', 'd_shop_m', 'd_amenity_m', 'built_up', 'P', 'P_call', 'P_reason', 'P_alt', 'L', 'L_in_sample',
              'L_dev_only', 'n_expert_ns', 'n_expert_ns_sideless', 'n_crowd_ns', 'n_tag_no_sidewalks',
              'expert_labelled', 'any_labelled', 'link']
    write_csv(OUT / 'streets_dev_and_nonstudy.csv', streets, fields)
    write_csv(OUT / 'dev_faces.csv', face_rows, list(face_rows[0].keys()))
    write_json(OUT / 'results.json', res)
    print(json.dumps({k: res[k] for k in ('populations', 'q2_street_labelled', 'confusion_P_vs_expert_label_train',
                                          'confusion_P_vs_expert_label_dev', 'q1_group_a_vs_b_dev',
                                          'dev_absent_faces_by_P_call', 'dev_present_faces_by_P_call',
                                          'dev_face_auc_absent_vs_present', 'rig_check_candidates',
                                          'non_study_descriptive', 'L_coef_full_fit')}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('fetch-osm', help='the single Overpass query (cached)')
    s.add_argument('--force', action='store_true', help='query even if the cache exists (do not, normally)')
    s.add_argument('--max-attempts', type=int, default=5)
    sub.add_parser('features', help='per-street OSM features + P for all streets (no truth)')
    sub.add_parser('score', help='P, L, AUCs, confusion, examples on dev + non-study streets')
    args = ap.parse_args(argv)
    {'fetch-osm': cmd_fetch_osm, 'features': cmd_features, 'score': cmd_score}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
