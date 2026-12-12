"""Massachusetts pilot (#220): build a town's GSV pano LIST from public sources. No imagery.

Inputs, all public and fetched without a key:

1. streetscape-tracker's published GSV snapshot for the town (one Street View metadata
   answer per 20 m grid point; columns in streetscape-tracker docs/architecture.md).
2. MassDOT Road Inventory sidewalk events (Roads/Sidewalks MapServer layer 4): Lt_Sidewlk and
   Rt_Sidewlk are widths in feet, 0 = none. Current rows have To_Date null.
3. MassDOT Road Inventory (Roads/RoadInventory MapServer layer 0) for the same routes: City,
   federal functional class, facility type, access control, jurisdiction. Joined to the
   sidewalk events by route_id and measure overlap.

Steps: keep official Google panos (copyright exactly "© Google", the tracker's own rule);
keep panos within --max-dist-m (25 m) of a current sidewalk segment whose route lies in the
town; thin to at most one pano per --thin-m (12 m) along each segment, newest capture first;
write DownloadRunner's `-c` CSV, a richer sidecar, per-segment attributes, counts, and a
stratified calibration sample of side views.

Usage (analysis deps are deliberately not in requirements.txt; use a scratch venv with
geopandas, pandas, requests):

    python scripts/ma_pilot_panolist.py --town cambridge --city-code 49 \\
        --snapshot-city-id cambridge--massachusetts--united-states --run-date 2026-10-15

Network: every request sends a real User-Agent; ArcGIS pages are 1,000 rows with a pause
between pages. Responses are cached under docs/data/ma_pilot/<town>/cache/ (gitignored), so
a re-run makes no requests unless --refresh is given.
"""
import argparse
import datetime as dt
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import LineString, MultiLineString, mapping, shape

USER_AGENT = 'sidewalk-auto-labeler/ma-pilot (+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)'
TRACKER_DATA = 'https://makeabilitylab.cs.washington.edu/public/streetscape-tracker/data/'
SIDEWALK_LAYER = 'https://gis.massdot.state.ma.us/arcgis/rest/services/Roads/Sidewalks/MapServer/4'
ROADINV_LAYER = 'https://gis.massdot.state.ma.us/arcgis/rest/services/Roads/RoadInventory/MapServer/0'
GOOGLE_COPYRIGHT = '© Google'      # streetscape-tracker analysis.GOOGLE_COPYRIGHT: exact match, never substring
PAGE = 1000
PAUSE_S = 1.5
CRS_M = 'EPSG:26986'               # NAD83 / Massachusetts Mainland, metres

ROADINV_FIELDS = ['route_id', 'from_measure', 'to_measure', 'Route_System', 'Facility', 'F_F_Class',
                  'Jurisdictn', 'Control', 'Curb', 'Lt_Sidewlk', 'Rt_Sidewlk', 'City', 'St_Name',
                  'Num_Lanes', 'Operation', 'Urban_Type']
FFC = {1: 'Interstate', 2: 'Freeway/Expressway', 3: 'Principal Arterial', 4: 'Minor Arterial',
       5: 'Major Collector', 6: 'Minor Collector', 7: 'Local'}
RAMP_FACILITY = {7, 8, 9, 10, 11}  # simple ramp/turn lane, ramps NB/EB and SB/WB, C-D road, tunnel ramp
PRIVATE_JURIS = {'0', 'H'}         # unaccepted by the city, private


# ---------------------------------------------------------------- fetching

def http_get(session, url, params=None):
    """GET with a timeout and a status check; returns the Response."""
    r = session.get(url, params=params, timeout=(30, 300))
    r.raise_for_status()
    return r


def esri_paths_to_geom(geom):
    """Esri JSON polyline (with M) -> (shapely 2-D geometry, m_increasing or None).

    m_increasing says whether M rises along the vertex order of the whole feature, i.e. whether
    the drawn direction is the route's measure direction, which the Lt/Rt sides refer to.
    """
    paths = (geom or {}).get('paths') or []
    lines, firsts, lasts = [], [], []
    for p in paths:
        if len(p) < 2:
            continue
        lines.append(LineString([(v[0], v[1]) for v in p]))
        ms = [v[2] for v in p if len(v) > 2 and v[2] is not None]
        if len(ms) >= 2:
            firsts.append(ms[0])
            lasts.append(ms[-1])
    if not lines:
        return None, None
    g = lines[0] if len(lines) == 1 else MultiLineString(lines)
    m_inc = None
    if firsts:
        m_inc = bool(sum(lasts) - sum(firsts) > 0) if sum(lasts) != sum(firsts) else None
    return g, m_inc


def fetch_arcgis(session, layer_url, where, extra, cache_path, refresh):
    """Page through a MapServer layer query (f=json, returnM, outSR=4326) and cache as GeoJSON.

    Returns (features as GeoJSON dicts, provenance dict). Pages of PAGE rows ordered by OBJECTID,
    PAUSE_S apart.
    """
    if cache_path.exists() and not refresh:
        data = json.loads(cache_path.read_text(encoding='utf-8'))
        return data['features'], data['provenance']
    feats, offset, pages = [], 0, 0
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    while True:
        params = {'where': where, 'outFields': '*', 'returnGeometry': 'true', 'returnM': 'true',
                  'outSR': 4326, 'orderByFields': 'OBJECTID', 'resultOffset': offset,
                  'resultRecordCount': PAGE, 'f': 'json', **extra}
        js = http_get(session, layer_url + '/query', params).json()
        if 'error' in js:
            raise RuntimeError(f'{layer_url}: {js["error"]}')
        batch = js.get('features', [])
        for f in batch:
            g, m_inc = esri_paths_to_geom(f.get('geometry'))
            props = dict(f['attributes'])
            props['_m_increasing'] = m_inc
            feats.append({'type': 'Feature', 'properties': props,
                          'geometry': None if g is None else mapping(g)})
        pages += 1
        offset += len(batch)
        if not batch or not js.get('exceededTransferLimit'):
            break
        time.sleep(PAUSE_S)
    prov = {'url': layer_url + '/query', 'where': where, 'extra': extra, 'pages': pages,
            'features': len(feats), 'queried_at_utc': started}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({'type': 'FeatureCollection', 'features': feats, 'provenance': prov}),
                          encoding='utf-8')
    return feats, prov


def fetch_snapshot(session, city_id, run_date, cache_dir, refresh):
    """Download the tracker index and the named gsv run's csv.gz. Returns (DataFrame, provenance)."""
    idx_path = cache_dir / 'cities.json.gz'
    if refresh or not idx_path.exists():
        idx_path.write_bytes(http_get(session, TRACKER_DATA + 'cities.json.gz').content)
    index = json.loads(gzip.decompress(idx_path.read_bytes()))
    city = next(c for c in index['cities'] if c['city_id'] == city_id)
    gsv = city['providers']['gsv']
    run = gsv['latest'] if gsv['latest']['run_date'] == run_date else \
        next(r for r in gsv['runs'] if r['run_date'] == run_date)
    fname = run['data_file']['filename'] if isinstance(run['data_file'], dict) else run['data_file']
    path = cache_dir / fname
    if refresh or not path.exists():
        path.write_bytes(http_get(session, TRACKER_DATA + fname).content)
    df = pd.read_csv(path, dtype={'pano_id': str, 'capture_date': str, 'copyright_info': str, 'status': str})
    prov = {'index_url': TRACKER_DATA + 'cities.json.gz', 'index_generated_at': index.get('generated_at'),
            'index_sha256': hashlib.sha256(idx_path.read_bytes()).hexdigest(),
            'data_url': TRACKER_DATA + fname, 'data_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'run_date': run_date, 'grid_step_m': gsv['latest']['grid']['step_length_meters'],
            'bounds': city['city']['bounds'], 'rows': int(len(df))}
    return df, prov


# ---------------------------------------------------------------- joining

def join_layer4(ri, sw):
    """The unit is one Road Inventory row of the town (the inventory is cut at town lines and at
    every attribute change). Attach the current layer-4 sidewalk event on the same route with the
    largest measure overlap: its widths, ids and pedestrian fields. Returns a DataFrame with
    ri_* columns for Road Inventory attributes and the layer-4 fields under their own names.

    Joining the other way (each layer-4 event to its best town row) is wrong: a long layer-4
    event that only touches the town would carry its whole geometry into it.
    """
    by_route = {k: g for k, g in sw.groupby('Route_ID')}
    rows = []
    for _, r in ri.iterrows():
        g = by_route.get(r['route_id'])
        best, frac = None, 0.0
        lo, hi = r['from_measure'], r['to_measure']
        if g is not None:
            ov = (np.minimum(hi, g['To_Measure']) - np.maximum(lo, g['From_Measure'])).clip(lower=0)
            if len(ov) and ov.max() > 0:
                best, frac = g.loc[ov.idxmax()], float(ov.max()) / max(hi - lo, 1e-9)
        rec = {'ri_' + f: r[f] for f in ROADINV_FIELDS[3:]}
        rec.update({'Route_ID': r['route_id'], 'From_Measure': lo, 'To_Measure': hi,
                    '_m_increasing': r['_m_increasing'], 'l4_overlap_frac': round(min(frac, 1.0), 3)})
        for f in ('OBJECTID', 'Event_ID', 'Lt_Sidewlk', 'Rt_Sidewlk', 'Pd_Fc_Type', 'PedestrianFac', 'From_Date'):
            rec[f] = None if best is None else best[f]
        rows.append(rec)
    return pd.DataFrame(rows)


def road_class(r):
    """Coarse road class used for strata. Limited access and ramps first, then FFC groups."""
    ffc, fac, ctl = r['ri_F_F_Class'], r['ri_Facility'], r['ri_Control']
    if r['ri_Route_System'] == 'B' or fac == 12:
        return 'ped_bike_path'
    if pd.isna(ffc):
        return 'unknown'
    if ffc in (1, 2) or ctl == 1 or fac in RAMP_FACILITY or r['ri_Route_System'] == 'R':
        return 'limited_or_ramp'
    if ffc in (3, 4):
        return 'arterial'
    if ffc in (5, 6):
        return 'collector'
    if r['ri_Jurisdictn'] in PRIVATE_JURIS or fac == 14:
        return 'local_private'
    return 'local_public'


def coding(lt, rt):
    """Segment sidewalk coding from the two widths."""
    if pd.isna(lt) or pd.isna(rt):
        return 'not_coded'      # no width on file (no layer-4 event, or a null width)
    if lt == 0 and rt == 0:
        return 'both_0'
    if lt == 0 or rt == 0:
        return 'one_0'
    return 'both_present'


def bearing_at(line, pt):
    """Compass bearing (deg, 0 = north) of `line` (projected metres, x east, y north) at the
    point nearest `pt`, in the line's vertex order."""
    if isinstance(line, MultiLineString):
        line = min(line.geoms, key=lambda g: g.distance(pt))
    d = line.project(pt)
    a = line.interpolate(max(d - 3, 0))
    b = line.interpolate(min(d + 3, line.length))
    if a.equals(b):
        return None
    return (math.degrees(math.atan2(b.x - a.x, b.y - a.y)) + 360) % 360


# ---------------------------------------------------------------- calibration sample

def side_views(sel):
    """One row per (pano, side) with that side's width and its stratum labels."""
    out = []
    for _, r in sel.iterrows():
        for side, w, other in (('L', r['lt_sidewlk'], r['rt_sidewlk']), ('R', r['rt_sidewlk'], r['lt_sidewlk'])):
            if r['coding'] == 'both_0':
                sc = 'zero_on_both_0'
            elif r['coding'] == 'one_0':
                sc = 'zero_on_one_0' if w == 0 else 'present_on_one_0'
            elif r['coding'] == 'both_present':
                sc = 'present_on_both'
            else:
                continue
            hd = None
            if r['seg_bearing_deg'] == r['seg_bearing_deg'] and r['seg_bearing_deg'] is not None:
                b = r['seg_bearing_deg'] if r['m_increasing'] is not False else (r['seg_bearing_deg'] + 180) % 360
                hd = round((b + (-90 if side == 'L' else 90)) % 360, 1)
            out.append({**r.to_dict(), 'side': side, 'side_width_ft': w, 'side_coding': sc,
                        'side_heading_deg': hd})
    return pd.DataFrame(out)


CLASSES = ['arterial', 'collector', 'local_public', 'local_private', 'limited_or_ramp']   # sampled strata
CODINGS = ['zero_on_both_0', 'zero_on_one_0', 'present_on_one_0', 'present_on_both']
# Side views per (road class, side coding); 150 in all, 98 of them on a side coded 0, because the
# question is whether 0 means "no sidewalk". Present-side cells are the control (does a width mean
# a sidewalk?), and present_on_one_0 also tests the Lt/Rt convention: its zero side is the other side
# of the same street. Collectors have almost no zero-coded segments in Cambridge (1 both_0, 1 one_0),
# so they get mostly controls. Ped/bike paths (Route_System B) are not sampled: a path is not a street.
SAMPLE_PLAN = {
    'arterial':        {'zero_on_both_0': 15, 'zero_on_one_0': 15, 'present_on_one_0': 8, 'present_on_both': 6},
    'collector':       {'zero_on_both_0': 1, 'zero_on_one_0': 1, 'present_on_one_0': 1, 'present_on_both': 10},
    'local_public':    {'zero_on_both_0': 15, 'zero_on_one_0': 12, 'present_on_one_0': 6, 'present_on_both': 8},
    'local_private':   {'zero_on_both_0': 15, 'zero_on_one_0': 10, 'present_on_one_0': 5, 'present_on_both': 4},
    'limited_or_ramp': {'zero_on_both_0': 12, 'zero_on_one_0': 2, 'present_on_one_0': 2, 'present_on_both': 2},
}
REFILL_FROM = ['local_public', 'arterial']   # where a short cell's remainder goes, same side coding


def calibration_sample(sv, classes, seed, max_dist):
    """Stratified sample: road class x side coding, at most one side view per segment, panos
    within max_dist of their segment. Shortfall in a cell moves to the same coding in other
    classes, then is left unfilled (reported)."""
    rng = np.random.default_rng(seed)
    pool = sv[(sv['dist_m'] <= max_dist) & (sv['side_heading_deg'].notna())].copy()
    pool['_r'] = rng.random(len(pool))
    pool = pool.sort_values('_r')
    picked, used_segs, short = [], set(), {}
    for cls in classes:
        for sc, n in SAMPLE_PLAN[cls].items():
            cand = pool[(pool['road_class'] == cls) & (pool['side_coding'] == sc)]
            take = []
            for _, r in cand.iterrows():
                if r['segment_id'] in used_segs:
                    continue
                take.append(r)
                used_segs.add(r['segment_id'])
                if len(take) == n:
                    break
            picked += take
            if len(take) < n:
                short[(cls, sc)] = n - len(take)
    # Refill a short cell within the same side coding, from REFILL_FROM classes only.
    for (cls, sc), n in short.items():
        cand = pool[(pool['side_coding'] == sc) & (pool['road_class'].isin(REFILL_FROM)) &
                    (~pool['segment_id'].isin(used_segs))]
        for _, r in cand.iterrows():
            if n == 0:
                break
            if r['segment_id'] in used_segs:
                continue
            r = r.copy()
            r['refill_for'] = cls
            picked.append(r)
            used_segs.add(r['segment_id'])
            n -= 1
        short[(cls, sc)] = n
    df = pd.DataFrame(picked).drop(columns=['_r'])
    df.insert(0, 'view_id', [f"{p}_{s}" for p, s in zip(df['pano_id'], df['side'])])
    return df, {f'{c}|{s}': n for (c, s), n in short.items() if n}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--town', required=True)
    ap.add_argument('--city-code', type=int, required=True, help='Road Inventory City code (Cambridge = 49)')
    ap.add_argument('--snapshot-city-id', required=True)
    ap.add_argument('--run-date', required=True)
    ap.add_argument('--max-dist-m', type=float, default=25.0)
    ap.add_argument('--thin-m', type=float, default=12.0)
    ap.add_argument('--sample-max-dist-m', type=float, default=12.0,
                    help='only panos this close to their segment enter the calibration sample')
    ap.add_argument('--seed', type=int, default=220)
    ap.add_argument('--refresh', action='store_true', help='ignore the cache and re-fetch')
    ap.add_argument('--out-root', default='docs/data/ma_pilot')
    a = ap.parse_args()

    out = Path(a.out_root) / a.town
    cache = out / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers['User-Agent'] = USER_AGENT
    counts = {}

    # 1. Snapshot -> official Google panos, one row per pano id.
    snap, snap_prov = fetch_snapshot(s, a.snapshot_city_id, a.run_date, cache, a.refresh)
    counts['snapshot_rows'] = len(snap)
    ok = snap[snap['status'] == 'OK'].dropna(subset=['pano_id', 'pano_lat', 'pano_lon'])
    counts['rows_status_ok'] = len(ok)
    counts['unique_panos'] = int(ok['pano_id'].nunique())
    goog = ok[ok['copyright_info'] == GOOGLE_COPYRIGHT]
    counts['unique_google_panos'] = int(goog['pano_id'].nunique())
    panos = goog.drop_duplicates('pano_id')[['pano_id', 'pano_lat', 'pano_lon', 'capture_date']].copy()

    # 2. MassDOT: current sidewalk events in the snapshot's bounds; Road Inventory for the town.
    b = snap_prov['bounds']
    env = {'geometry': f"{b['min_lon']},{b['min_lat']},{b['max_lon']},{b['max_lat']}",
           'geometryType': 'esriGeometryEnvelope', 'inSR': 4326, 'spatialRel': 'esriSpatialRelIntersects'}
    sw_feats, sw_prov = fetch_arcgis(s, SIDEWALK_LAYER, 'To_Date IS NULL', env, cache / 'sidewalks_layer4.geojson',
                                     a.refresh)
    ri_feats, ri_prov = fetch_arcgis(s, ROADINV_LAYER, f'City={a.city_code}', {}, cache / 'roadinventory.geojson',
                                     a.refresh)
    sw = pd.DataFrame([f['properties'] for f in sw_feats])
    ri_geom = [shape(f['geometry']) if f['geometry'] else None for f in ri_feats]
    ri = pd.DataFrame([f['properties'] for f in ri_feats])
    counts['massdot_sidewalk_current_in_bounds'] = len(sw)
    counts['massdot_roadinv_town_rows'] = len(ri)
    counts['layer4_in_bounds_by_coding'] = {str(k): int(v) for k, v in pd.Series(
        [coding(l, r) for l, r in zip(sw['Lt_Sidewlk'], sw['Rt_Sidewlk'])]).value_counts().items()}
    counts['layer4_event_ids_repeated'] = int(sw['Event_ID'].duplicated(keep=False).sum())
    seg = gpd.GeoDataFrame(join_layer4(ri, sw), geometry=ri_geom, crs=4326)
    seg = seg[seg.geometry.notna()].copy()
    counts['town_rows_with_geometry'] = len(seg)
    counts['town_rows_with_layer4_match'] = int(seg['OBJECTID'].notna().sum())
    counts['town_rows_layer4_overlap_ge_0.99'] = int((seg['l4_overlap_frac'] >= 0.99).sum())
    # One row per Road Inventory piece; layer-4 OBJECTID is kept beside it (OBJECTIDs and Event_IDs
    # are not stable ids: Event_ID repeats across routes in layer 4).
    seg['segment_id'] = [f'{r}:{a:.5f}-{b:.5f}' for r, a, b in
                         zip(seg['Route_ID'], seg['From_Measure'], seg['To_Measure'])]
    assert seg['segment_id'].is_unique, 'segment id not unique'
    seg['road_class'] = seg.apply(road_class, axis=1)
    seg['coding'] = [coding(l, r) for l, r in zip(seg['Lt_Sidewlk'], seg['Rt_Sidewlk'])]
    seg = seg.to_crs(CRS_M)
    seg['length_m'] = seg.geometry.length.round(1)
    counts['segments_in_town'] = len(seg)
    counts['km_in_town'] = round(float(seg['length_m'].sum()) / 1000, 2)
    counts['segments_m_increasing'] = {str(k): int(v) for k, v in
                                       seg['_m_increasing'].value_counts(dropna=False).items()}
    both = seg['Lt_Sidewlk'].notna() & seg['ri_Lt_Sidewlk'].notna()
    counts['widths_comparable_layer4_vs_roadinv'] = int(both.sum())
    counts['widths_agree_layer4_vs_roadinv'] = int((both & (seg['Lt_Sidewlk'] == seg['ri_Lt_Sidewlk']) &
                                                    (seg['Rt_Sidewlk'] == seg['ri_Rt_Sidewlk'])).sum())
    counts['roadinv_coding_where_layer4_null'] = {str(k): int(v) for k, v in seg[seg['Lt_Sidewlk'].isna()].apply(
        lambda r: coding(r['ri_Lt_Sidewlk'], r['ri_Rt_Sidewlk']), axis=1).value_counts().items()} \
        if seg['Lt_Sidewlk'].isna().any() else {}

    # 3. Panos within max_dist of a town segment (nearest segment wins).
    pg = gpd.GeoDataFrame(panos, geometry=gpd.points_from_xy(panos['pano_lon'], panos['pano_lat']),
                          crs=4326).to_crs(CRS_M)
    j = gpd.sjoin_nearest(pg, seg[['segment_id', 'geometry']], how='inner', max_distance=a.max_dist_m,
                          distance_col='dist_m')
    j = j.sort_values('dist_m').drop_duplicates('pano_id')   # equidistant ties: keep one
    counts['google_panos_within_%gm_of_town_segment' % a.max_dist_m] = len(j)
    segi = seg.set_index('segment_id')
    j['along_m'] = [segi.geometry[sid].project(p) for sid, p in zip(j['segment_id'], j.geometry)]

    # 4. Thin: newest capture first, keep a pano only if no kept pano on its segment is within thin_m.
    j['_date'] = pd.to_datetime(j['capture_date'], errors='coerce')
    j = j.sort_values(['_date', 'dist_m'], ascending=[False, True], na_position='last')
    kept, by_seg = [], {}
    for idx, r in j.iterrows():
        prev = by_seg.setdefault(r['segment_id'], [])
        if all(abs(r['along_m'] - x) >= a.thin_m for x in prev):
            prev.append(r['along_m'])
            kept.append(idx)
    sel = j.loc[kept].copy()
    counts['after_thinning_%gm' % a.thin_m] = len(sel)

    attrs = segi[['Route_ID', 'From_Measure', 'To_Measure', 'Lt_Sidewlk', 'Rt_Sidewlk', 'coding', 'road_class',
                  'ri_F_F_Class', 'ri_Facility', 'ri_Control', 'ri_Jurisdictn', 'ri_Route_System', 'ri_Curb',
                  'ri_St_Name', '_m_increasing', 'length_m', 'l4_overlap_frac']]
    sel = sel.join(attrs, on='segment_id')
    sel['seg_bearing_deg'] = [bearing_at(segi.geometry[sid], p) for sid, p in zip(sel['segment_id'], sel.geometry)]
    sel['seg_bearing_deg'] = sel['seg_bearing_deg'].round(1)
    sel['ffc_name'] = sel['ri_F_F_Class'].map(FFC)
    sel = sel.rename(columns={'Lt_Sidewlk': 'lt_sidewlk', 'Rt_Sidewlk': 'rt_sidewlk', 'Route_ID': 'route_id',
                              'ri_St_Name': 'street', '_m_increasing': 'm_increasing'})
    sel = sel.sort_values('pano_id')

    # 5. Outputs.
    dl = pd.DataFrame({'pano_id': sel['pano_id'], 'source': 'gsv',
                       'lat': sel['pano_lat'].round(7), 'lng': sel['pano_lon'].round(7)})
    dl.to_csv(out / f'{a.town}_panos_dl.csv', index=False, lineterminator='\n')
    side_cols = ['pano_id', 'pano_lat', 'pano_lon', 'capture_date', 'segment_id', 'route_id', 'street',
                 'lt_sidewlk', 'rt_sidewlk', 'coding', 'road_class', 'ri_F_F_Class', 'ffc_name', 'ri_Facility',
                 'ri_Control', 'ri_Jurisdictn', 'dist_m', 'along_m', 'seg_bearing_deg', 'm_increasing']
    sc = sel[side_cols].copy()
    sc['dist_m'] = sc['dist_m'].round(2)
    sc['pano_lat'] = sc['pano_lat'].round(7)
    sc['pano_lon'] = sc['pano_lon'].round(7)
    sc['along_m'] = sc['along_m'].round(1)
    sc.to_csv(out / f'{a.town}_panos_sidecar.csv', index=False, lineterminator='\n')
    seg_out = seg.drop(columns='geometry').copy()
    seg_cols = ['segment_id', 'OBJECTID', 'Event_ID', 'Route_ID', 'From_Measure', 'To_Measure', 'Lt_Sidewlk', 'Rt_Sidewlk',
                'Pd_Fc_Type', 'PedestrianFac', 'coding', 'road_class', 'ri_F_F_Class', 'ri_Facility', 'ri_Control',
                'ri_Jurisdictn', 'ri_Route_System', 'ri_Curb', 'ri_Lt_Sidewlk', 'ri_Rt_Sidewlk', 'ri_St_Name',
                'l4_overlap_frac', '_m_increasing', 'length_m']
    seg_out[seg_cols].sort_values('segment_id').to_csv(out / f'{a.town}_segments.csv', index=False,
                                                        lineterminator='\n')

    # Counts by road class and coding (segments, km, panos).
    def tab(df, col, w=None):
        g = df.groupby(col)
        return {str(k): (int(len(v)) if w is None else round(float(v[w].sum()) / 1000, 2)) for k, v in g}
    counts['panos_by_road_class'] = tab(sel, 'road_class')
    counts['panos_by_coding'] = tab(sel, 'coding')
    counts['panos_by_class_x_coding'] = {f'{c}|{k}': int(n) for (c, k), n in
                                         sel.groupby(['road_class', 'coding']).size().items()}
    counts['panos_by_ffc'] = tab(sel, 'ffc_name')
    counts['segments_by_road_class'] = tab(seg, 'road_class')
    counts['km_by_road_class'] = tab(seg, 'road_class', 'length_m')
    counts['segments_by_coding'] = tab(seg, 'coding')
    counts['km_by_coding'] = tab(seg, 'coding', 'length_m')
    counts['segments_by_class_x_coding'] = {f'{c}|{k}': int(n) for (c, k), n in
                                            seg.groupby(['road_class', 'coding']).size().items()}
    counts['km_by_class_x_coding'] = {f'{c}|{k}': round(float(v['length_m'].sum()) / 1000, 2) for (c, k), v in
                                      seg.groupby(['road_class', 'coding'])}
    counts['segments_by_facility'] = tab(seg, 'ri_Facility')
    counts['segments_by_jurisdiction'] = tab(seg, 'ri_Jurisdictn')
    counts['segments_by_jurisdiction_x_coding'] = {f'{j}|{k}': int(n) for (j, k), n in
                                                   seg.groupby(['ri_Jurisdictn', 'coding']).size().items()}
    unnamed = seg['ri_St_Name'].fillna('').astype(str).str.strip() == ''
    counts['both_0_unnamed_segments'] = int(((seg['coding'] == 'both_0') & unnamed).sum())
    counts['both_0_unnamed_km'] = round(float(seg.loc[(seg['coding'] == 'both_0') & unnamed, 'length_m'].sum()) / 1000, 2)
    counts['unnamed_segments_by_coding'] = tab(seg[unnamed], 'coding')
    counts['both_0_segments_by_facility'] = tab(seg[seg['coding'] == 'both_0'], 'ri_Facility')
    counts['both_0_segments_by_jurisdiction'] = tab(seg[seg['coding'] == 'both_0'], 'ri_Jurisdictn')
    counts['both_0_km_by_jurisdiction'] = tab(seg[seg['coding'] == 'both_0'], 'ri_Jurisdictn', 'length_m')
    counts['both_0_segments_by_curb'] = tab(seg[seg['coding'] == 'both_0'], 'ri_Curb')
    counts['segments_by_pd_fc_type'] = tab(seg.fillna({'Pd_Fc_Type': -1}), 'Pd_Fc_Type')
    counts['segments_by_pedestrianfac'] = tab(seg.fillna({'PedestrianFac': -1}), 'PedestrianFac')
    counts['width_values_ft'] = {str(k): int(v) for k, v in
                                 pd.concat([seg['Lt_Sidewlk'], seg['Rt_Sidewlk']]).value_counts().sort_index().items()}
    counts['capture_year_of_kept'] = {str(k): int(v) for k, v in
                                      sel['_date'].dt.year.value_counts().sort_index().items()}

    # 6. Calibration sample.
    sv = side_views(sel)
    classes = CLASSES
    sample, short = calibration_sample(sv, classes, a.seed, a.sample_max_dist_m)
    samp_cols = ['view_id', 'pano_id', 'side', 'side_heading_deg', 'side_width_ft', 'side_coding', 'road_class',
                 'coding', 'lt_sidewlk', 'rt_sidewlk', 'segment_id', 'route_id', 'street', 'ffc_name',
                 'ri_Jurisdictn', 'ri_Facility', 'pano_lat', 'pano_lon', 'capture_date', 'dist_m',
                 'seg_bearing_deg', 'm_increasing', 'refill_for']
    sample = sample.reindex(columns=samp_cols)
    sample['dist_m'] = sample['dist_m'].round(2)
    sample['pano_lat'] = sample['pano_lat'].round(7)
    sample['pano_lon'] = sample['pano_lon'].round(7)
    sample.sort_values(['road_class', 'side_coding', 'view_id']).to_csv(
        out / f'{a.town}_calibration_sample.csv', index=False, lineterminator='\n')
    counts['side_views_available'] = int(len(sv))
    counts['calibration_sample'] = int(len(sample))
    counts['calibration_by_stratum'] = {f'{c}|{k}': int(n) for (c, k), n in
                                        sample.groupby(['road_class', 'side_coding']).size().items()}
    counts['calibration_unfilled'] = short

    prov = {'generated_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
            'params': vars(a), 'snapshot': snap_prov, 'massdot_sidewalks': sw_prov, 'massdot_roadinventory': ri_prov,
            'counts': counts}
    (out / f'{a.town}_counts.json').write_text(json.dumps(prov, indent=1, default=str) + '\n', encoding='utf-8')
    for name in (f'{a.town}_panos_dl.csv', f'{a.town}_panos_sidecar.csv', f'{a.town}_segments.csv',
                 f'{a.town}_calibration_sample.csv'):
        print(name, hashlib.sha256((out / name).read_bytes()).hexdigest())
    print(json.dumps(counts, indent=1, default=str))


if __name__ == '__main__':
    main()
