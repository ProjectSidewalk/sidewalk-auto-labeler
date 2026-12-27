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
stratified calibration sample of side views. The pure steps are in `ma_pilot_core.py`, which is tested.

The calibration sample is drawn once. When its file exists it is kept, so the views to be rated stay
the same views; --redraw-sample draws a new one.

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
import time
from collections import Counter
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import mapping, shape

from ma_pilot_core import (CLASSES, FFC, GOOGLE_COPYRIGHT, MIN_OVERLAP, USER_AGENT, bearing_at, calibration_sample,
                           coding, count_tables, esri_paths_to_geom, join_layer4, read_rows, road_class,
                           side_views, write_lists)

TRACKER_DATA = 'https://makeabilitylab.cs.washington.edu/public/streetscape-tracker/data/'
SIDEWALK_LAYER = 'https://gis.massdot.state.ma.us/arcgis/rest/services/Roads/Sidewalks/MapServer/4'
ROADINV_LAYER = 'https://gis.massdot.state.ma.us/arcgis/rest/services/Roads/RoadInventory/MapServer/0'
PAGE = 1000
PAUSE_S = 1.5
CRS_M = 'EPSG:26986'               # NAD83 / Massachusetts Mainland, metres



# ---------------------------------------------------------------- fetching

def http_get(session, url, params=None):
    """GET with a timeout and a status check; returns the Response."""
    r = session.get(url, params=params, timeout=(30, 300))
    r.raise_for_status()
    return r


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
    ap.add_argument('--redraw-sample', action='store_true', help='replace the committed calibration sample')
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
    seg = gpd.GeoDataFrame(pd.DataFrame(join_layer4(ri.to_dict('records'), sw.to_dict('records'))), geometry=ri_geom, crs=4326)
    seg = seg[seg.geometry.notna()].copy()
    counts['town_rows_with_geometry'] = len(seg)
    # One row per Road Inventory piece; layer-4 OBJECTID is kept beside it (OBJECTIDs and Event_IDs
    # are not stable ids: Event_ID repeats across routes in layer 4).
    seg['segment_id'] = [f'{r}:{a:.5f}-{b:.5f}' for r, a, b in
                         zip(seg['Route_ID'], seg['From_Measure'], seg['To_Measure'])]
    assert seg['segment_id'].is_unique, 'segment id not unique'
    seg['road_class'] = seg.apply(road_class, axis=1)
    seg['coding'] = [coding(l, r) for l, r in zip(seg['Lt_Sidewlk'], seg['Rt_Sidewlk'])]
    seg = seg.to_crs(CRS_M)
    seg['length_m'] = seg.geometry.length.round(1)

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

    # 6. Calibration sample.
    sample_path = out / f'{a.town}_calibration_sample.csv'
    if a.redraw_sample or not sample_path.exists():
        sample, short = calibration_sample(side_views(sel.to_dict('records')), CLASSES, a.seed, a.sample_max_dist_m)
        samp_cols = ['view_id', 'pano_id', 'side', 'side_heading_deg', 'side_width_ft', 'side_coding', 'road_class',
                     'coding', 'lt_sidewlk', 'rt_sidewlk', 'segment_id', 'route_id', 'street', 'ffc_name',
                     'ri_Jurisdictn', 'ri_Facility', 'pano_lat', 'pano_lon', 'capture_date', 'dist_m',
                     'seg_bearing_deg', 'm_increasing', 'refill_for']
        sample = pd.DataFrame(sample).reindex(columns=samp_cols)
        sample['dist_m'] = sample['dist_m'].round(2)
        sample['pano_lat'] = sample['pano_lat'].round(7)
        sample['pano_lon'] = sample['pano_lon'].round(7)
        sample.sort_values(['road_class', 'side_coding', 'view_id']).to_csv(sample_path, index=False,
                                                                          lineterminator='\n')
        counts['calibration_unfilled'] = short
    else:
        print(f'{sample_path.name} exists and is kept; --redraw-sample replaces it')

    # 7. Counts, from the files as written, and the download lists.
    counts.update(count_tables(read_rows(out / f'{a.town}_segments.csv'),
                               read_rows(out / f'{a.town}_panos_sidecar.csv')))
    views = read_rows(sample_path)
    counts['calibration_sample'] = len(views)
    counts['calibration_by_stratum'] = dict(sorted(Counter(
        f"{v['road_class']}|{v['side_coding']}" for v in views).items()))
    print(write_lists(out, a.town))

    prov = {'generated_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
            'params': {**vars(a), 'min_overlap': MIN_OVERLAP}, 'snapshot': snap_prov, 'massdot_sidewalks': sw_prov, 'massdot_roadinventory': ri_prov,
            'counts': counts}
    (out / f'{a.town}_counts.json').write_text(json.dumps(prov, indent=1, default=str) + '\n', encoding='utf-8')
    for name in (f'{a.town}_panos_dl.csv', f'{a.town}_panos_sidecar.csv', f'{a.town}_segments.csv',
                 f'{a.town}_calibration_sample.csv', f'{a.town}_calibration_panos_dl.csv'):
        print(name, hashlib.sha256((out / name).read_bytes()).hexdigest())
    print(json.dumps(counts, indent=1, default=str))


if __name__ == '__main__':
    main()
