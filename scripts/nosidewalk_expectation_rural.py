"""Layer 2 on rural and arterial networks (issue #220, Phase 0 follow-up 2): the FHWA expectation rule
against Project Sidewalk NoSidewalk labels in Knox County, OH and Mendota, IL. Dev streets only.

A STUDY, not production. The rule was registered before any data below was fetched; it is in
docs/nosidewalk-phase0/expectation-rural.md ("Rule as written first"), and this file implements it.
Small outputs go to docs/nosidewalk-phase0/expectation_rural/.

Data (public HTTPS only; no database, no lab host, no paid API):

* Project Sidewalk v3 API: ``streets`` (geometry + main OSM way), ``sidewalkPresence`` and
  ``rawLabels?labelType=NoSidewalk``; cached with the census's write-once cache
  (``docs/nosidewalk-phase0/census_cache/``, git-ignored).
* Overpass, one query per city: highway way tags, commercial/industrial landuse and city/village
  boundaries with geometry, schools. Cached in the same place; only a valid 200 is cached.
* Microsoft Global ML Building Footprints (CDLA-Permissive 2.0), the level-9 quadkey tiles covering
  each city. Each tile is downloaded into its own directory under ``--ms-dir`` and parsed as data.

Rio Linda (#202) is held out: the script refuses its city id.

Usage::

    python scripts/nosidewalk_expectation_rural.py fetch --ms-dir <dir>     # PS, Overpass, footprints
    python scripts/nosidewalk_expectation_rural.py split                    # dev/test by OSM way, no labels
    python scripts/nosidewalk_expectation_rural.py features --ms-dir <dir>  # P per street, no labels
    python scripts/nosidewalk_expectation_rural.py score                    # dev only

Dependencies: numpy, pandas, shapely, requests (a separate analysis venv; not requirements.txt).
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nosidewalk_census as census  # noqa: E402  (write-once HTTP cache, Overpass policy, expert ids)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'docs' / 'nosidewalk-phase0' / 'expectation_rural'
CITIES = {'knox-oh': 'https://sidewalk-knox.cs.washington.edu',
          'mendota-il': 'https://sidewalk-mendota.cs.washington.edu'}
HELD_OUT = {'rio-linda-ca'}
SPLIT_SALT = '220-expectation-rural'
SEED = 20261212
N_BOOT = 2000
MS_LINKS = 'https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv'
MS_ZOOM = 9

# --- the rule's constants (doc "Rule as written first"; do not tune) --------------------------
ARTERIAL = {'trunk', 'trunk_link', 'primary', 'primary_link', 'secondary', 'secondary_link',
            'tertiary', 'tertiary_link'}
MAJOR_RURAL = {'trunk', 'trunk_link', 'primary', 'primary_link'}
MOTORWAY = {'motorway', 'motorway_link'}
BLDG_MIN_M2 = 40.0
BUFFER_M = 100.0
SCHOOL_M = 400.0
SQM_PER_ACRE = 4046.8564224
NOT_EXPECTED = {'excluded', 'shoulder'}


def check_city(cid):
    if cid in HELD_OUT:
        raise SystemExit(f'{cid} is held out (#202); its labels are never read')
    if cid not in CITIES:
        raise SystemExit(f'unknown city {cid}')


def ps_get(cid, endpoint, params, ext):
    check_city(cid)
    st, body = census.http_get(f'{CITIES[cid]}/v3/api/{endpoint}', f'ps/{cid}/{endpoint}.{ext}',
                               params=params)
    if st != 200:
        raise RuntimeError(f'{cid} {endpoint}: HTTP {st}')
    return body


def streets(cid):
    feats = json.loads(ps_get(cid, 'streets', {'filetype': 'geojson'}, 'geojson'))['features']
    return [f for f in feats if f['properties'].get('status') == 'open' and f['geometry']
            and f['geometry']['type'] == 'LineString']


def presence(cid):
    return census.read_csv_bytes(ps_get(cid, 'sidewalkPresence', {'filetype': 'csv'}, 'csv'))


def bbox_of(feats, pad=0.01):
    a = np.array([c for f in feats for c in f['geometry']['coordinates']])
    return (round(a[:, 1].min() - pad, 5), round(a[:, 0].min() - pad, 5),
            round(a[:, 1].max() + pad, 5), round(a[:, 0].max() + pad, 5))


def overpass_query(bbox):
    b = ','.join(str(v) for v in bbox)
    return (f'[out:json][timeout:600][maxsize:536870912];\n'
            f'way["highway"]({b});\nout tags;\n'
            f'(way["landuse"~"^(commercial|retail|industrial)$"]({b});'
            f'relation["landuse"~"^(commercial|retail|industrial)$"]({b}););\nout geom;\n'
            f'relation["boundary"="administrative"]["admin_level"="8"]({b});\nout geom;\n'
            f'nwr["amenity"~"^(school|kindergarten)$"]({b});\nout tags center;\n')


# --- Microsoft footprints ---------------------------------------------------------------------

def quadkey(lat, lon, z=MS_ZOOM):
    s = math.sin(math.radians(lat))
    x = int((lon + 180) / 360 * (1 << z))
    y = int((0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * (1 << z))
    qk = ''
    for i in range(z, 0, -1):
        d = 0
        m = 1 << (i - 1)
        if x & m:
            d += 1
        if y & m:
            d += 2
        qk += str(d)
    return qk, x, y


def tile_quadkeys(bbox):
    s, w, n, e = bbox
    _, x0, y1 = quadkey(s, w)
    _, x1, y0 = quadkey(n, e)
    out = set()
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            qk = ''
            for i in range(MS_ZOOM, 0, -1):
                m = 1 << (i - 1)
                qk += str((1 if x & m else 0) + (2 if y & m else 0))
            out.add(qk)
    return sorted(out)


def fetch_ms(bbox, ms_dir):
    import requests
    ms_dir = Path(ms_dir)
    links_dir = ms_dir / 'links'
    links_dir.mkdir(parents=True, exist_ok=True)
    lp = links_dir / 'dataset-links.csv'
    if not lp.exists():
        r = requests.get(MS_LINKS, headers={'User-Agent': census.USER_AGENT}, timeout=300)
        r.raise_for_status()
        lp.write_bytes(r.content)
    want = set(tile_quadkeys(bbox))
    rows = [r for r in csv.DictReader(open(lp, encoding='utf-8'))
            if r['Location'] == 'UnitedStates' and r['QuadKey'] in want]
    got = []
    for r in rows:
        d = ms_dir / f'qk_{r["QuadKey"]}'
        d.mkdir(exist_ok=True)
        p = d / 'tile.csv.gz'
        if not p.exists():
            print(f'  footprints {r["QuadKey"]} ({r["Size"]})', flush=True)
            resp = requests.get(r['Url'], headers={'User-Agent': census.USER_AGENT}, timeout=900)
            resp.raise_for_status()
            p.write_bytes(resp.content)
            (d / 'meta.json').write_text(json.dumps({'url': r['Url'], 'size': r['Size'],
                                                     'upload_date': r['UploadDate'],
                                                     'sha256': hashlib.sha256(resp.content).hexdigest()},
                                                    indent=1))
        got.append(r['QuadKey'])
    return want, got


def load_ms_centroids(bbox, ms_dir, proj):
    """Centroids (local metres) of footprints >= BLDG_MIN_M2 inside bbox, from the cached tiles."""
    from shapely.geometry import shape
    s, w, n, e = bbox
    pts, n_all, n_small = [], 0, 0
    for qk in tile_quadkeys(bbox):
        p = Path(ms_dir) / f'qk_{qk}' / 'tile.csv.gz'
        if not p.exists():
            continue
        with gzip.open(p, 'rt', encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                g = json.loads(line)
                g = g.get('geometry', g)
                if g.get('type') != 'Polygon':
                    continue
                ring = g['coordinates'][0]
                lon = sum(c[0] for c in ring) / len(ring)
                lat = sum(c[1] for c in ring) / len(ring)
                if not (s <= lat <= n and w <= lon <= e):
                    continue
                n_all += 1
                xy = np.array([proj(c[0], c[1]) for c in ring])
                area = 0.5 * abs(np.dot(xy[:-1, 0], xy[1:, 1]) - np.dot(xy[1:, 0], xy[:-1, 1]))
                if area < BLDG_MIN_M2:
                    n_small += 1
                    continue
                pts.append(xy[:-1].mean(axis=0))
    return np.array(pts), n_all, n_small


# --- commands ---------------------------------------------------------------------------------

def cmd_fetch(args):
    for cid in args.cities.split(','):
        check_city(cid)
        print(cid, flush=True)
        feats = streets(cid)
        presence(cid)
        ps_get(cid, 'rawLabels', {'labelType': 'NoSidewalk', 'filetype': 'csv'}, 'csv')
        bbox = bbox_of(feats)
        census.overpass_get(overpass_query(bbox), f'osm_rural/{cid}.json')
        want, got = fetch_ms(bbox, Path(args.ms_dir) / cid)
        print(f'  {len(feats)} open streets; bbox {bbox}; footprint tiles {len(got)} of {len(want)}')


def split_rows(cid):
    """Dev/test by main OSM way. Reads streets and presence only, never a label."""
    check_city(cid)
    edges = {}
    for s in presence(cid):
        if s['status'] == 'open':
            edges[int(s['street_edge_id'])] = s['osm_way_id']
    rows = []
    for e, w in sorted(edges.items()):
        g = f'{cid}:{w}'
        h = int(hashlib.sha256(f'{g}:{SPLIT_SALT}'.encode()).hexdigest(), 16)
        rows.append({'street_uid': f'{cid}:{e}', 'city': cid, 'street_edge_id': e, 'group': g,
                     'split': 'dev' if h % 2 == 0 else 'test'})
    return rows


def cmd_split(args):
    rows = [r for cid in CITIES for r in split_rows(cid)]
    df = pd.DataFrame(rows)
    assert df['street_uid'].is_unique
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'split.csv', index=False)
    print(df.groupby(['city', 'split']).size())


def local_projector(lat0, lon0):
    kx = 111320.0 * math.cos(math.radians(lat0))
    ky = 110574.0

    def f(lon, lat):
        return ((lon - lon0) * kx, (lat - lat0) * ky)
    return f


def _rings(members, proj):
    from shapely.geometry import LineString, Polygon
    from shapely.ops import linemerge, unary_union
    lines = [LineString([proj(g['lon'], g['lat']) for g in m['geometry']]) for m in members
             if m.get('type') == 'way' and m.get('role') in ('outer', '') and len(m.get('geometry') or []) >= 2]
    if not lines:
        return None
    merged = linemerge(lines)
    parts = getattr(merged, 'geoms', [merged])
    polys = [Polygon(p.coords) for p in parts if p.is_ring and len(p.coords) >= 4]
    return unary_union([p.buffer(0) for p in polys]) if polys else None


def tier(r):
    """The P rule, exactly as registered. Returns (tier, reason)."""
    hw, D = r['highway'], r['D']
    if (hw in MOTORWAY or r['foot'] == 'no'
            or (hw in ('trunk', 'trunk_link') and (r['motorroad'] == 'yes' or r['access'] == 'no'))):
        return 'excluded', 'limited access / foot=no'
    if r['sidewalk'] == 'separate' or r['sidewalk_both'] == 'separate':
        return 'excluded', 'sidewalk=separate'
    if hw in ARTERIAL:
        if r['in_place'] or D > 4:
            return 'required', 'urban arterial/collector'
        if D >= 1:
            return 'required', 'suburban highway 1-4 du/acre'
        if hw in MAJOR_RURAL:
            return 'preferred', 'rural trunk/primary (ADT > 2,000 proxy)'
        return 'shoulder', 'rural secondary/tertiary (ADT <= 2,000 proxy)'
    if r['landuse'] == 'commercial':
        return 'required', 'commercial'
    if r['landuse'] == 'industrial':
        return 'preferred', 'industrial'
    if D > 4:
        return 'required', 'local > 4 du/acre'
    if D >= 1:
        return ('required', 'local 1-4 du/acre + school') if r['school_400'] else ('preferred', 'local 1-4 du/acre')
    if r['in_place']:
        return 'preferred', 'urban local < 1 du/acre'
    return 'shoulder', 'rural local < 1 du/acre'


def cmd_features(args):
    from shapely.geometry import LineString, Point
    from shapely.strtree import STRtree
    out_rows, summ = [], {}
    for cid in CITIES:
        feats = streets(cid)
        bbox = bbox_of(feats)
        osm = census.overpass_get(overpass_query(bbox), f'osm_rural/{cid}.json')
        a = np.array([c for f in feats for c in f['geometry']['coordinates']])
        proj = local_projector(float(np.median(a[:, 1])), float(np.median(a[:, 0])))
        ways, lu_com, lu_ind, places, schools = {}, [], [], [], []
        for el in osm['elements']:
            t = el.get('tags', {})
            if el['type'] == 'way' and 'highway' in t and 'geometry' not in el:
                ways[el['id']] = t
            elif t.get('landuse') in ('commercial', 'retail', 'industrial'):
                if el['type'] == 'way' and len(el.get('geometry') or []) >= 4:
                    from shapely.geometry import Polygon
                    poly = Polygon([proj(g['lon'], g['lat']) for g in el['geometry']]).buffer(0)
                elif el['type'] == 'relation':
                    poly = _rings(el.get('members', []), proj)
                else:
                    poly = None
                if poly is not None and not poly.is_empty:
                    (lu_ind if t['landuse'] == 'industrial' else lu_com).append(poly)
            elif el['type'] == 'relation' and t.get('boundary') == 'administrative':
                poly = _rings(el.get('members', []), proj)
                if poly is not None and not poly.is_empty:
                    places.append((t.get('name', ''), poly))
            if t.get('amenity') in ('school', 'kindergarten'):
                c = el.get('center') or ({'lat': el['lat'], 'lon': el['lon']} if 'lat' in el else None)
                if c:
                    schools.append(Point(proj(c['lon'], c['lat'])))
        source = 'microsoft'
        pts, n_all, n_small = load_ms_centroids(bbox, Path(args.ms_dir) / cid, proj)
        if len(pts) == 0:
            raise SystemExit(f'{cid}: no Microsoft footprints loaded; the OSM fallback is not implemented')
        btree = STRtree([Point(p) for p in pts])
        bpts = [Point(p) for p in pts]
        com_tree = STRtree(lu_com) if lu_com else None
        ind_tree = STRtree(lu_ind) if lu_ind else None
        pl_tree = STRtree([p for _, p in places]) if places else None
        sch_tree = STRtree(schools) if schools else None
        for f in feats:
            pr = f['properties']
            eid = int(pr['street_edge_id'])
            ows = sorted(pr.get('osm_ways') or [{'osm_way_id': pr['osm_way_id'], 'street_from_frac': 0,
                                                   'street_to_frac': 1}],
                         key=lambda w: -((w.get('street_to_frac') or 0) - (w.get('street_from_frac') or 0)))
            wid = ows[0]['osm_way_id']
            t = ways.get(int(wid), {}) if wid else {}
            line = LineString([proj(x, y) for x, y in f['geometry']['coordinates']])
            buf = line.buffer(BUFFER_M)
            nb = sum(1 for i in btree.query(buf) if buf.contains(bpts[i]))
            D = nb / (buf.area / SQM_PER_ACRE)
            mid = line.interpolate(0.5, normalized=True)

            def inside(tree, geoms):
                return bool(tree is not None and any(geoms[i].contains(mid) for i in tree.query(mid)))
            in_place = inside(pl_tree, [p for _, p in places])
            landuse = ('commercial' if inside(com_tree, lu_com) else
                       'industrial' if inside(ind_tree, lu_ind) else '')
            school = bool(sch_tree is not None and len(sch_tree.query(line.buffer(SCHOOL_M), predicate='intersects')))
            r = {'street_uid': f'{cid}:{eid}', 'city': cid, 'street_edge_id': eid, 'osm_way_id': wid,
                 'osm_found': bool(t), 'ps_way_type': pr.get('way_type'),
                 'highway': t.get('highway', pr.get('way_type')), 'name': t.get('name', ''),
                 'len_m': round(line.length, 1), 'foot': t.get('foot', ''), 'access': t.get('access', ''),
                 'motorroad': t.get('motorroad', ''), 'sidewalk': t.get('sidewalk', ''),
                 'sidewalk_both': t.get('sidewalk:both', ''), 'n_bldg_100m': nb, 'D': round(D, 3),
                 'in_place': in_place, 'landuse': landuse, 'school_400': school}
            r['tier'], r['tier_reason'] = tier(r)
            r['P_call'] = 'not_expected' if r['tier'] in NOT_EXPECTED else 'expected'
            r['P_strict_call'] = 'expected' if r['tier'] == 'required' else 'not_expected'
            out_rows.append(r)
        cr = [r for r in out_rows if r['city'] == cid]
        summ[cid] = {'n_streets': len(cr), 'bbox': bbox, 'osm_base': osm.get('osm3s', {}).get('timestamp_osm_base'),
                     'osm_found': sum(r['osm_found'] for r in cr), 'places': sorted(n for n, _ in places),
                     'n_landuse_commercial': len(lu_com), 'n_landuse_industrial': len(lu_ind),
                     'n_schools': len(schools), 'building_source': source, 'footprints_in_bbox': n_all,
                     'footprints_below_40m2': n_small, 'footprints_used': int(len(pts)),
                     'tier': dict(Counter(r['tier'] for r in cr)),
                     'highway': dict(Counter(r['highway'] for r in cr)),
                     'tier_by_reason': dict(Counter(r['tier_reason'] for r in cr))}
    df = pd.DataFrame(out_rows)
    assert df['street_uid'].is_unique
    df.to_csv(OUT / 'street_features.csv', index=False)
    (OUT / 'features_summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


# --- scoring (dev only) -----------------------------------------------------------------------

def load_dev_labels(cid, dev_edges):
    """NoSidewalk labels on dev streets; test-street labels are dropped as rows are read."""
    check_city(cid)
    body = ps_get(cid, 'rawLabels', {'labelType': 'NoSidewalk', 'filetype': 'csv'}, 'csv')
    rows, n_all = [], 0
    for r in csv.DictReader(io.StringIO(body.decode('utf-8-sig'))):
        n_all += 1
        e = int(r['street_edge_id']) if r.get('street_edge_id') else None
        if e not in dev_edges:
            continue
        rows.append({'label_uid': f'{cid}:{r["label_id"]}', 'city': cid, 'street_uid': f'{cid}:{e}',
                     'street_side': r.get('street_side') or '',
                     'expert': r.get('user_id') in census.EXPERT_USER_IDS,
                     'validated': str(r.get('correct')).lower() == 'true'})
    return rows, n_all


def boot_ci(units, stat, rng):
    vals = []
    n = len(units)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        v = stat(units[idx])
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return [None, None]
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def share_with_ci(df, num_col, den_col, rng, unit='street_uid'):
    """Ratio sum(num)/sum(den) over per-street rows, street-bootstrap CI."""
    g = df.groupby(unit)[[num_col, den_col]].sum()
    arr = g.to_numpy(dtype=float)
    den = arr[:, 1].sum()
    est = arr[:, 0].sum() / den if den else None

    def stat(a):
        d = a[:, 1].sum()
        return a[:, 0].sum() / d if d else np.nan
    return {'num': int(arr[:, 0].sum()), 'den': int(den),
            'share': None if est is None else round(float(est), 3), 'ci95': boot_ci(arr, stat, rng)}


def cmd_score(args):  # noqa: C901  (one linear report)
    feats = pd.read_csv(OUT / 'street_features.csv')
    split = pd.read_csv(OUT / 'split.csv')
    df = feats.merge(split[['street_uid', 'split']], on='street_uid', how='left', validate='one_to_one')
    assert df['split'].notna().all()
    dev = df[df['split'] == 'dev'].copy()
    results = {'n_streets': {}, 'labels_read': {}}
    side_rows, lab_all = [], []
    for cid in CITIES:
        dcity = dev[dev['city'] == cid]
        dev_edges = set(dcity['street_edge_id'].astype(int))
        labs, n_all = load_dev_labels(cid, dev_edges)
        results['labels_read'][cid] = {'rawLabels_rows_total': n_all, 'kept_on_dev_streets': len(labs)}
        lab_all += labs
        for s in presence(cid):
            e = int(s['street_edge_id'])
            if s['status'] != 'open' or e not in dev_edges:
                continue
            side_rows.append({'street_uid': f'{cid}:{e}', 'side': s['street_side'],
                              'audited': int(s['audit_count'] or 0) > 0, 'absent': s['presence'] == 'absent',
                              'present': s['presence'] == 'present'})
    labs = pd.DataFrame(lab_all)
    assert labs['label_uid'].is_unique, 'label_uid not unique'
    sides = pd.DataFrame(side_rows)
    per_st = sides.groupby('street_uid').agg(audited=('audited', 'any'), n_absent=('absent', 'sum'),
                                             n_present=('present', 'sum'),
                                             n_audited_sides=('audited', 'sum')).reset_index()
    lc = labs.groupby('street_uid').agg(n_lab=('label_uid', 'size'), n_exp=('expert', 'sum'),
                                        n_val=('validated', 'sum')).reset_index()
    st = dev.merge(per_st, on='street_uid', how='left', validate='one_to_one')
    st = st.merge(lc, on='street_uid', how='left', validate='one_to_one')
    for c in ('n_lab', 'n_exp', 'n_val', 'n_absent', 'n_present', 'n_audited_sides'):
        st[c] = st[c].fillna(0).astype(int)
    st['audited'] = st['audited'].fillna(False).astype(bool)
    # Amendment A1 (post hoc, descriptive): which streets an expert audited, from the streets API's user_ids.
    exp_aud = {f'{cid}:{int(f["properties"]["street_edge_id"])}':
               bool(set(f['properties'].get('user_ids') or []) & census.EXPERT_USER_IDS)
               for cid in CITIES for f in streets(cid)}
    st['expert_audited'] = st['street_uid'].map(exp_aud).fillna(False).astype(bool)
    st['not_exp'] = (st['P_call'] == 'not_expected').astype(int)
    st['not_exp_strict'] = (st['P_strict_call'] == 'not_expected').astype(int)
    st['any_lab'] = (st['n_lab'] > 0).astype(int)
    st['no_lab'] = 1 - st['any_lab']
    st['one'] = 1
    for col in ('n_lab', 'n_exp', 'n_val', 'n_absent'):
        st[col + '_ne'] = st[col] * st['not_exp']
        st[col + '_ne_strict'] = st[col] * st['not_exp_strict']
    rng = np.random.default_rng(SEED)
    for cid in CITIES:
        c = st[st['city'] == cid]
        ca = c[c['audited']]
        R = {'dev_streets': len(c), 'dev_audited_streets': int(len(ca)),
             'tier_dev': c['tier'].value_counts().to_dict(),
             'tier_dev_audited': ca['tier'].value_counts().to_dict()}
        # Q1: share of labels / absent sides on not-expected streets
        R['q1'] = {}
        for name, col in (('all_labels', 'n_lab'), ('expert_labels', 'n_exp'), ('validated_labels', 'n_val'),
                          ('absent_sides', 'n_absent')):
            R['q1'][name] = share_with_ci(c, col + '_ne', col, rng)
            R['q1'][name + '_strict'] = share_with_ci(c, col + '_ne_strict', col, rng)
        # Q2: audited expected streets with no label; and the same for not-expected streets
        R['q2'] = {}
        for call, flag in (('expected', 0), ('not_expected', 1)):
            sub = ca[ca['not_exp'] == flag]
            R['q2'][f'{call}_streets_no_label'] = share_with_ci(sub, 'no_lab', 'one', rng) if len(sub) else None
            R['q2'][f'{call}_streets_any_absent_side'] = (
                share_with_ci(sub.assign(abs1=(sub['n_absent'] > 0).astype(int)), 'abs1', 'one', rng)
                if len(sub) else None)
            sub2 = ca[ca['not_exp_strict'] == flag]
            R['q2'][f'{call}_strict_streets_no_label'] = (share_with_ci(sub2, 'no_lab', 'one', rng)
                                                         if len(sub2) else None)
        # Q3 / breakdowns
        def table(key):
            out = []
            for k, g in ca.groupby(key):
                out.append({key: k, 'audited_streets': int(len(g)), 'any_label_share': round(g['any_lab'].mean(), 3),
                            'any_absent_side_share': round((g['n_absent'] > 0).mean(), 3),
                            'labels': int(g['n_lab'].sum()), 'expert_labels': int(g['n_exp'].sum()),
                            'validated_labels': int(g['n_val'].sum()),
                            'km': round(g['len_m'].sum() / 1000, 1)})
            return sorted(out, key=lambda r: -r['audited_streets'])
        R['by_tier'] = table('tier')
        R['expert_audited_by_tier'] = [
            {'tier': k, 'expert_audited_streets': int(g['expert_audited'].sum()),
             'with_expert_label': int((g['expert_audited'] & (g['n_exp'] > 0)).sum()),
             'expert_label_share_of_expert_audited': (round(float((g['n_exp'] > 0)[g['expert_audited']].mean()), 3)
                                                     if g['expert_audited'].any() else None),
             'any_absent_share_of_expert_audited': (round(float((g['n_absent'] > 0)[g['expert_audited']].mean()), 3)
                                                   if g['expert_audited'].any() else None)}
            for k, g in ca.groupby('tier')]
        R['by_highway'] = table('highway')
        R['by_reason'] = table('tier_reason')
        R['by_highway_x_call'] = [dict(r, highway=k[0], P_call=k[1]) for k, g in ca.groupby(['highway', 'P_call'])
                                  for r in [{'audited_streets': int(len(g)),
                                             'any_label_share': round(g['any_lab'].mean(), 3),
                                             'labels': int(g['n_lab'].sum()),
                                             'expert_labels': int(g['n_exp'].sum())}]]
        # examples: not-expected streets with the most expert labels, expected streets with no label
        ne = ca[ca['not_exp'] == 1].sort_values(['n_exp', 'n_lab'], ascending=False).head(8)
        R['examples_not_expected_labelled'] = ne[['street_uid', 'name', 'highway', 'tier_reason', 'D', 'in_place',
                                                  'n_lab', 'n_exp', 'n_val']].to_dict('records')
        ex = ca[(ca['not_exp'] == 0) & (ca['any_lab'] == 0)].sort_values('len_m', ascending=False).head(8)
        R['examples_expected_unlabelled'] = ex[['street_uid', 'name', 'highway', 'tier_reason', 'D', 'in_place',
                                                'n_present']].to_dict('records')
        results[cid] = R
    st.drop(columns=[c for c in st.columns if c.endswith('_ne') or c.endswith('_ne_strict')] + ['one']).to_csv(
        OUT / 'dev_streets.csv', index=False)
    (OUT / 'results.json').write_text(json.dumps(results, indent=1, default=lambda o: o.item()
                                                 if hasattr(o, 'item') else str(o)))
    print(json.dumps({k: results[k] for k in CITIES}, indent=1, default=str)[:6000])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('fetch')
    p.add_argument('--ms-dir', required=True)
    p.add_argument('--cities', default=','.join(CITIES))
    sub.add_parser('split')
    p = sub.add_parser('features')
    p.add_argument('--ms-dir', required=True)
    sub.add_parser('score')
    a = ap.parse_args(argv)
    {'fetch': cmd_fetch, 'split': cmd_split, 'features': cmd_features, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
