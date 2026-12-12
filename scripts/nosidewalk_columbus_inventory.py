"""Columbus truth check (issue #220, Phase 0 follow-up 3): does the Central Ohio sidewalk inventory
(MORPC / TranSystems, CC0) agree with Project Sidewalk Columbus, side by side?

A STUDY, not production. Write-up: docs/nosidewalk-phase0/columbus-inventory.md. Small outputs:
docs/nosidewalk-phase0/columbus/.

Data (public HTTPS only):

* The inventory: ArcGIS MapServer layer
  https://maps2.columbus.gov/arcgis/rest/services/Schemas/RegionalLayers/MapServer/3, queried by the
  bbox of PS Columbus's streets, paged 2,000 at a time. Each page is saved as JSON in its own
  file under ``--inv-dir`` and read as data.
* Project Sidewalk Columbus, v3 API: ``streets`` (geometry and each street's auditors, ``user_ids``),
  ``sidewalkPresence`` and ``rawLabels?labelType=NoSidewalk``; the census's write-once cache.

Join (thresholds fixed before any agreement was computed, following the census's parallel-footway
test): sample each PS street every 10 m; at each sample take the nearest inventory line within 25 m
that runs within 30 degrees of the street and lies at least 2 m to that side; crosswalk and unknown
lines are ignored. ``S``/``MUP`` count as present, ``X`` (None, including TYPE "Missing Sidewalk" and
"No Sidewalk") as absent, ``WP`` (Worn Path) as absent and also counted on its own. A side gets an
inventory call when at least half its samples hit: absent when absent samples are the majority of
hits, else present.

Truths compared, per side:

* ``ps_presence``: PS's own per-side verdict (absent / present).
* ``expert``: on streets an expert (Jon or Mikey) audited, by the street's ``user_ids``: absent if the
  side carries an expert NoSidewalk label, else present.
* ``validated``: sides with a validated-correct NoSidewalk label (absent) vs audited sides with no
  NoSidewalk label at all (present).

Usage::

    python scripts/nosidewalk_columbus_inventory.py fetch --inv-dir <dir>
    python scripts/nosidewalk_columbus_inventory.py join --inv-dir <dir>

Dependencies: numpy, pandas, requests.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nosidewalk_census as census  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'docs' / 'nosidewalk-phase0' / 'columbus'
CID = 'columbus-oh'
BASE = 'https://sidewalk-columbus.cs.washington.edu'
LAYER = 'https://maps2.columbus.gov/arcgis/rest/services/Schemas/RegionalLayers/MapServer/3'
FIELDS = 'OBJECTID,FACILITYID,LBRSCL_SEG_ID,STATUS,TYPE,ROADNAME,CREATED,LASTUPDATE,StatusLifeCycle,MAINTBY,SURFTYPE'
PAGE = 2000

RADIUS_M = 25.0
MAX_ANGLE_DEG = 30.0
MIN_OFFSET_M = 2.0
STEP_M = 10.0
MIN_HIT_FRAC = 0.5
PRESENT = {'S', 'MUP'}
ABSENT = {'X', 'WP'}
SIDES = ('left', 'right')


def ps(endpoint, params, ext):
    st, body = census.http_get(f'{BASE}/v3/api/{endpoint}', f'ps/{CID}/{endpoint}.{ext}', params=params)
    if st != 200:
        raise RuntimeError(f'{endpoint}: HTTP {st}')
    return body


def ps_streets():
    feats = json.loads(ps('streets', {'filetype': 'geojson'}, 'geojson'))['features']
    return [f for f in feats if f['properties'].get('status') == 'open' and f['geometry']
            and f['geometry']['type'] == 'LineString']


def bbox_of(feats, pad=0.005):
    a = np.array([c for f in feats for c in f['geometry']['coordinates']])
    return (a[:, 0].min() - pad, a[:, 1].min() - pad, a[:, 0].max() + pad, a[:, 1].max() + pad)


def cmd_fetch(args):
    import requests
    d = Path(args.inv_dir)
    d.mkdir(parents=True, exist_ok=True)
    w, s, e, n = bbox_of(ps_streets())
    env = f'{w:.5f},{s:.5f},{e:.5f},{n:.5f}'
    base = {'where': '1=1', 'geometry': env, 'geometryType': 'esriGeometryEnvelope', 'inSR': 4326,
            'spatialRel': 'esriSpatialRelIntersects', 'outSR': 4326, 'f': 'json'}
    hdr = {'User-Agent': census.USER_AGENT}
    cnt = requests.get(f'{LAYER}/query', params=dict(base, returnCountOnly='true'), headers=hdr, timeout=120).json()
    total = cnt['count']
    pages = []
    for off in range(0, total, PAGE):
        p = d / f'page_{off:06d}.json'
        if not p.exists():
            time.sleep(1.0)
            r = requests.get(f'{LAYER}/query', params=dict(base, outFields=FIELDS, returnGeometry='true',
                                                           orderByFields='OBJECTID', resultOffset=off,
                                                           resultRecordCount=PAGE), headers=hdr, timeout=300)
            r.raise_for_status()
            js = r.json()
            if 'features' not in js:
                raise RuntimeError(f'page {off}: {str(js)[:300]}')
            p.write_bytes(r.content)
            print(f'  page {off}: {len(js["features"])} features', flush=True)
        pages.append({'file': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
    (d / 'fetch_meta.json').write_text(json.dumps({'layer': LAYER, 'envelope_wgs84': env, 'count': total,
                                                   'fetched_at': datetime.now(timezone.utc).isoformat(),
                                                   'pages': pages}, indent=1))
    print(f'{total} features in {len(pages)} pages')


def load_inventory(inv_dir):
    feats = {}
    for p in sorted(Path(inv_dir).glob('page_*.json')):
        for f in json.loads(p.read_text(encoding='utf-8'))['features']:
            a = f['attributes']
            paths = (f.get('geometry') or {}).get('paths') or []
            feats[a['OBJECTID']] = (a, paths)
    return feats


def kappa(tp, fn, fp, tn):
    n = tp + fn + fp + tn
    if not n:
        return None
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / n / n
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def two_by_two(df, truth, call='inv_call'):
    d = df[df[truth].isin(['absent', 'present']) & df[call].isin(['absent', 'present'])]
    tp = int(((d[truth] == 'absent') & (d[call] == 'absent')).sum())
    fn = int(((d[truth] == 'absent') & (d[call] == 'present')).sum())
    fp = int(((d[truth] == 'present') & (d[call] == 'absent')).sum())
    tn = int(((d[truth] == 'present') & (d[call] == 'present')).sum())
    tr = df[df[truth].isin(['absent', 'present'])]
    return {'truth_sides': int(len(tr)), 'truth_absent': int((tr[truth] == 'absent').sum()),
            'inv_call_coverage': round(len(d) / len(tr), 3) if len(tr) else None, 'n_both': len(d),
            'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn, 'kappa': kappa(tp, fn, fp, tn),
            'agreement': round((tp + tn) / len(d), 3) if len(d) else None,
            'absent_precision': round(tp / (tp + fp), 3) if tp + fp else None,
            'absent_recall': round(tp / (tp + fn), 3) if tp + fn else None,
            'present_precision': round(tn / (tn + fn), 3) if tn + fn else None,
            'present_recall': round(tn / (tn + fp), 3) if tn + fp else None}


def cmd_join(args):  # noqa: C901
    inv = load_inventory(args.inv_dir)
    feats = ps_streets()
    a = np.array([c for f in feats for c in f['geometry']['coordinates']])
    frame = census.LocalFrame(float(np.median(a[:, 1])), float(np.median(a[:, 0])))
    segs, seg_obj = [], []
    status_counts = Counter()
    for oid, (att, paths) in inv.items():
        st = att.get('STATUS')
        status_counts[(st, att.get('TYPE'))] += 1
        if st not in PRESENT | ABSENT:
            continue
        for path in paths:
            if len(path) < 2:
                continue
            xy = frame.xy(path)
            for i in range(len(xy) - 1):
                segs.append((*xy[i], *xy[i + 1]))
                seg_obj.append(oid)
    segs = np.array(segs)
    seg_obj = np.array(seg_obj)
    seg_status = np.array([inv[o][0]['STATUS'] for o in seg_obj])
    idx = census.SegmentIndex(segs)
    cos_max = math.cos(math.radians(MAX_ANGLE_DEG))

    # PS sides
    pres = {(int(s['street_edge_id']), s['street_side']): s
            for s in census.read_csv_bytes(ps('sidewalkPresence', {'filetype': 'csv'}, 'csv'))}
    labs = list(csv.DictReader(io.StringIO(ps('rawLabels', {'labelType': 'NoSidewalk', 'filetype': 'csv'},
                                                'csv').decode('utf-8-sig'))))
    ldf = pd.DataFrame([{'label_uid': f'{CID}:{r["label_id"]}', 'street_edge_id': int(r['street_edge_id'] or -1),
                         'side': r.get('street_side') or '', 'expert': r['user_id'] in census.EXPERT_USER_IDS,
                         'validated': str(r.get('correct')).lower() == 'true'} for r in labs])
    assert ldf['label_uid'].is_unique
    lab_side = ldf[ldf['side'].isin(SIDES)].groupby(['street_edge_id', 'side']).agg(
        n_lab=('label_uid', 'size'), n_exp=('expert', 'sum'), n_val=('validated', 'sum')).reset_index()
    rows = []
    for f in feats:
        p = f['properties']
        eid = int(p['street_edge_id'])
        xy = frame.xy(f['geometry']['coordinates'])
        seg = np.diff(xy, axis=0)
        sl = np.hypot(seg[:, 0], seg[:, 1])
        keep = sl > 1e-6
        seg, sl, starts = seg[keep], sl[keep], xy[:-1][keep]
        cum = np.concatenate(([0.0], np.cumsum(sl)))
        total = cum[-1]
        ds = np.arange(STEP_M / 2, total, STEP_M) if total > STEP_M else np.array([total / 2])
        hits = {s: Counter() for s in SIDES}
        oids = {s: set() for s in SIDES}
        for dd in ds:
            k = min(np.searchsorted(cum, dd, side='right') - 1, len(seg) - 1)
            t = seg[k] / sl[k]
            q0 = starts[k] + t * (dd - cum[k])
            ids = idx.near(q0, RADIUS_M)
            if not len(ids):
                continue
            A, B = idx.a[ids], idx.b[ids]
            AB = B - A
            L2 = (AB ** 2).sum(1)
            u = np.clip(((q0 - A) * AB).sum(1) / np.where(L2 > 0, L2, 1), 0, 1)
            Q = A + AB * u[:, None]
            dist = np.hypot(*(Q - q0).T)
            cosang = np.abs((AB * t).sum(1)) / np.sqrt(np.where(L2 > 0, L2, 1))
            lat = (Q - q0) @ np.array([-t[1], t[0]])
            ok = (dist <= RADIUS_M) & (cosang >= cos_max) & (np.abs(lat) >= MIN_OFFSET_M)
            for side, m in (('left', ok & (lat > 0)), ('right', ok & (lat < 0))):
                if m.any():
                    j = ids[m][np.argmin(dist[m])]
                    hits[side][seg_status[j]] += 1
                    oids[side].add(int(seg_obj[j]))
        n = len(ds)
        expert_audited = bool(set(p.get('user_ids') or []) & census.EXPERT_USER_IDS)
        for side in SIDES:
            h = hits[side]
            nh = sum(h.values())
            n_abs = h['X'] + h['WP']
            call = None
            if n and nh / n >= MIN_HIT_FRAC:
                call = 'absent' if n_abs > nh / 2 else 'present'
            s = pres.get((eid, side), {})
            r = {'face_uid': f'{CID}:{eid}:{side}', 'street_edge_id': eid, 'side': side,
                 'way_type': p.get('way_type'), 'region': p.get('region_name'), 'len_m': round(total, 1),
                 'n_samples': n, 'hit_frac': round(nh / n, 3) if n else 0,
                 'inv_S': h['S'], 'inv_MUP': h['MUP'], 'inv_X': h['X'], 'inv_WP': h['WP'],
                 'inv_absent_frac_of_hits': round(n_abs / nh, 3) if nh else None,
                 'inv_call': call, 'inv_worn_path': h['WP'] > 0,
                 'inv_objectids': ';'.join(str(o) for o in sorted(oids[side])),
                 'ps_presence': s.get('presence') if s.get('presence') in ('absent', 'present') else None,
                 'audited': int(s.get('audit_count') or 0) > 0, 'expert_audited': expert_audited}
            rows.append(r)
    df = pd.DataFrame(rows)
    df = df.merge(lab_side.rename(columns={'side': 'side_'}), left_on=['street_edge_id', 'side'],
                  right_on=['street_edge_id', 'side_'], how='left', validate='one_to_one').drop(columns='side_')
    for c in ('n_lab', 'n_exp', 'n_val'):
        df[c] = df[c].fillna(0).astype(int)
    assert df['face_uid'].is_unique
    df['expert_truth'] = np.where(~df['expert_audited'], None, np.where(df['n_exp'] > 0, 'absent', 'present'))
    df['validated_truth'] = np.where(df['n_val'] > 0, 'absent',
                                     np.where(df['audited'] & (df['n_lab'] == 0), 'present', None))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'faces.csv', index=False)
    res = {'inventory_status_type_counts_in_bbox': {f'{k[0]}|{k[1]}': v for k, v in status_counts.most_common()},
           'ps_open_streets': len(feats), 'ps_sides': len(df),
           'inv_call_counts': df['inv_call'].fillna('none').value_counts().to_dict(),
           'sides_with_worn_path': int(df['inv_worn_path'].sum()),
           'expert_audited_streets': int(df.loc[df['expert_audited'], 'street_edge_id'].nunique()),
           'ns_labels_total': len(ldf), 'ns_labels_unsided': int((~ldf['side'].isin(SIDES)).sum()),
           'thresholds': {'radius_m': RADIUS_M, 'max_angle_deg': MAX_ANGLE_DEG, 'min_offset_m': MIN_OFFSET_M,
                          'step_m': STEP_M, 'min_hit_frac': MIN_HIT_FRAC}}
    for truth in ('ps_presence', 'expert_truth', 'validated_truth'):
        res[truth] = {'all': two_by_two(df, truth)}
        res[truth]['by_way_type'] = {wt: two_by_two(g, truth) for wt, g in df.groupby('way_type')}
    # partial sides: both present and absent inventory segments on one side
    hit = df[df['inv_call'].notna()]
    res['mixed_sides'] = int(((hit['inv_absent_frac_of_hits'] > 0.2) & (hit['inv_absent_frac_of_hits'] < 0.8)).sum())
    # worn path: what PS says on those sides
    wp = df[df['inv_worn_path']]
    res['worn_path_sides_ps_presence'] = wp['ps_presence'].fillna('unknown/unaudited').value_counts().to_dict()
    res['worn_path_sides_expert_truth'] = wp['expert_truth'].fillna('not expert-audited').value_counts().to_dict()
    # disagreement examples (expert truth)
    ex = df[df['expert_truth'].isin(['absent', 'present']) & df['inv_call'].isin(['absent', 'present'])
            & (df['expert_truth'] != df['inv_call'])]
    res['expert_disagreements_by_way_type'] = ex.groupby(['way_type', 'expert_truth']).size().rename(
        'n').reset_index().to_dict('records')
    res['expert_disagreement_examples'] = ex.sort_values('len_m', ascending=False).head(12)[
        ['face_uid', 'way_type', 'region', 'len_m', 'expert_truth', 'inv_call', 'inv_S', 'inv_X', 'inv_WP',
         'n_exp', 'n_lab', 'ps_presence']].to_dict('records')
    (OUT / 'results.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in res if k not in ('expert_disagreement_examples',)}, indent=1,
                     default=str)[:9000])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('fetch', 'join'):
        p = sub.add_parser(name)
        p.add_argument('--inv-dir', required=True)
    a = ap.parse_args(argv)
    {'fetch': cmd_fetch, 'join': cmd_join}[a.cmd](a)


if __name__ == '__main__':
    main()
