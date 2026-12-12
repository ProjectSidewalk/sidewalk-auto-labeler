"""Check that every MassDOT crosswalk polygon in a town has a pano in the MA pilot list, and add the nearest one where none does.

The MA pilot (#220) fetches one GSV list for both the NoSidewalk and Crosswalk detectors. The list built by
ma_pilot_panolist.py thins along Road Inventory segments, so a crossing can be left with no pano near it:
thinning may drop it, or it may sit on a way the inventory does not carry. This script reads the town's
MassDOT AI crosswalk polygons (Assets/Crosswalk_Poly, a YOLOv8-OBB model run on 2019/2021 orthos, not a
survey). For each centroid with no listed pano within --radius-m, it adds the nearest official-Google pano
from the same tracker snapshot, but only when that pano is within --radius-m too. Centroids with no snapshot
pano that close are reported as uncovered.

Usage:
    python scripts/ma_pilot_crosswalk_cover.py --town cambridge --massdot-town CAMBRIDGE
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CW_URL = 'https://gis.massdot.state.ma.us/arcgis/rest/services/Assets/Crosswalk_Poly/FeatureServer/0/query'
UA = {'User-Agent': 'sidewalk-auto-labeler/ma-pilot'}
GOOGLE_COPYRIGHT = '© Google'


def fetch_centroids(town, cache):
    """Every polygon's centroid (WGS84) for one MassDOT TOWN value, cached as JSON."""
    if cache.exists():
        return json.loads(cache.read_text())
    rows, offset = [], 0
    while True:
        p = dict(f='json', where=f"TOWN='{town}'", outFields='OBJECTID,Conf_Score,Quality,XLoc', returnCentroid='true',
                 returnGeometry='false', outSR=4326, resultOffset=offset, resultRecordCount=2000, orderByFields='OBJECTID')
        r = requests.get(CW_URL, params=p, headers=UA, timeout=60); r.raise_for_status()
        feats = r.json().get('features', [])
        for f in feats:
            c = f.get('centroid') or {}
            rows.append({**f['attributes'], 'lon': c.get('x'), 'lat': c.get('y')})
        if len(feats) < 2000:
            break
        offset += 2000; time.sleep(1)
    cache.write_text(json.dumps(rows))
    return rows


def local_xy(lat, lon, lat0):
    """Equirectangular metres; fine at town scale."""
    k = 111_320.0
    return np.column_stack([np.asarray(lon) * k * math.cos(math.radians(lat0)), np.asarray(lat) * 110_574.0])


def nearest(q, ref, chunk=512):
    """Distance and index of the nearest ref point for each q point (brute force, chunked; no scipy)."""
    d, i = np.empty(len(q)), np.empty(len(q), dtype=int)
    for s in range(0, len(q), chunk):
        dd = np.sqrt(((q[s:s + chunk, None, :] - ref[None, :, :]) ** 2).sum(-1))
        i[s:s + chunk] = dd.argmin(1); d[s:s + chunk] = dd[np.arange(len(dd)), i[s:s + chunk]]
    return d, i


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--town', required=True)
    ap.add_argument('--massdot-town', required=True, help="MassDOT TOWN value, e.g. CAMBRIDGE")
    ap.add_argument('--radius-m', type=float, default=15.0)
    ap.add_argument('--out-root', default='docs/data/ma_pilot')
    a = ap.parse_args()
    out = Path(a.out_root) / a.town
    cw = pd.DataFrame(fetch_centroids(a.massdot_town, out / 'cache' / 'crosswalk_centroids.json')).dropna(subset=['lat', 'lon'])
    dl = pd.read_csv(out / f'{a.town}_panos_dl.csv', dtype={'pano_id': str})
    snap_path = next((out / 'cache').glob('*_step_20_*.csv.gz'))
    snap = pd.read_csv(snap_path, dtype={'pano_id': str, 'copyright_info': str, 'status': str, 'capture_date': str})
    snap = snap[(snap['status'] == 'OK') & (snap['copyright_info'] == GOOGLE_COPYRIGHT)].dropna(subset=['pano_id', 'pano_lat', 'pano_lon'])
    snap = snap.sort_values('capture_date', ascending=False).drop_duplicates('pano_id')

    lat0 = float(cw['lat'].mean())
    cxy = local_xy(cw['lat'], cw['lon'], lat0)
    d_list, _ = nearest(cxy, local_xy(dl['lat'], dl['lng'], lat0))
    short = d_list > a.radius_m
    d_snap, i_snap = nearest(cxy[short], local_xy(snap['pano_lat'], snap['pano_lon'], lat0), chunk=64)
    fill = d_snap <= a.radius_m
    add = snap.iloc[i_snap[fill]].drop_duplicates('pano_id')
    add = add[~add['pano_id'].isin(dl['pano_id'])]
    added = pd.DataFrame({'pano_id': add['pano_id'], 'source': 'gsv', 'lat': add['pano_lat'], 'lng': add['pano_lon']})
    added.to_csv(out / f'{a.town}_panos_crosswalk_fill.csv', index=False, lineterminator='\n')
    pd.concat([dl, added]).to_csv(out / f'{a.town}_panos_dl.csv', index=False, lineterminator='\n')
    sc = cw[short].assign(nearest_list_m=d_list[short].round(1), nearest_snapshot_m=d_snap.round(1), filled=fill)
    sc.to_csv(out / f'{a.town}_crosswalk_shortfall.csv', index=False, lineterminator='\n')
    summary = {'polygons': int(len(cw)), 'covered_by_list': int((~short).sum()), 'short': int(short.sum()),
               'filled_from_snapshot': int(fill.sum()), 'uncovered': int((~fill).sum()), 'panos_added': int(len(added)),
               'radius_m': a.radius_m, 'list_after': int(len(dl) + len(added)),
               'short_by_xloc': cw[short]['XLoc'].value_counts().to_dict(),
               'uncovered_by_xloc': cw[short][~fill]['XLoc'].value_counts().to_dict()}
    (out / f'{a.town}_crosswalk_cover.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
