"""E5 rig scout: for each candidate city's streetscape-tracker Mapillary street walk, list the top
creators among 360 samples and look up camera make/model on a few of their panos (Graph API,
read-only, <= 3 req/s). Token read from a .env file path (argv[1]); never printed.

Usage: python -I rig_scout.py <.env> <csv_dir> <out.json>
"""
import csv, gzip, json, os, re, sys, time, collections, urllib.request, urllib.error

env, csv_dir, out_p = sys.argv[1:4]
tok = None
for line in open(env):
    m = re.match(r'\s*MAPILLARY_ACCESS_TOKEN\s*=\s*(.+)', line)
    if m:
        tok = m.group(1).strip().strip('"\'')
assert tok, 'no token'

cache = json.load(open(out_p)) if os.path.exists(out_p) else {}


def graph(pid):
    url = (f'https://graph.mapillary.com/{pid}?fields=make,model,camera_type,creator,captured_at,'
           f'width,height&access_token={tok}')
    for attempt in range(4):
        try:
            return json.load(urllib.request.urlopen(url, timeout=60))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(10 * (attempt + 1)); continue
            return {'err': e.code}
        except Exception as e:  # noqa: BLE001
            return {'err': str(e)[:60]}
    return {'err': 'retries'}


for fn in sorted(os.listdir(csv_dir)):
    city = fn.replace('.csv.gz', '')
    if city in cache:
        continue
    rows = [r for r in csv.DictReader(gzip.open(os.path.join(csv_dir, fn), 'rt', encoding='utf-8'))
            if r['status'] == 'OK' and r['is_pano'] == 'True']
    byc = collections.defaultdict(list)
    for r in rows:
        byc[r['creator_id']].append(r)
    n = len(rows)
    top = sorted(byc.items(), key=lambda kv: -len(kv[1]))[:3]
    res = {'n_pano_samples': n, 'creators': []}
    for cid, rs in top:
        rs.sort(key=lambda r: r['capture_date'])
        pick = [rs[0], rs[len(rs) // 2], rs[-1]]
        looks = []
        for r in pick:
            g = graph(r['pano_id'])
            time.sleep(0.35)
            looks.append({'pano_id': r['pano_id'], 'date': r['capture_date'], 'make': g.get('make'),
                          'model': g.get('model'), 'camera_type': g.get('camera_type'),
                          'user': (g.get('creator') or {}).get('username'), 'w': g.get('width'),
                          'err': g.get('err')})
        dates = sorted(r['capture_date'] for r in rs)
        res['creators'].append({'creator_id': cid, 'share': round(len(rs) / n, 3), 'n': len(rs),
                                'date_median': dates[len(dates) // 2], 'looks': looks})
    cache[city] = res
    json.dump(cache, open(out_p, 'w'), indent=1)
    print(city, n, [(c['share'], c['looks'][0]['user'], c['looks'][1]['make'], c['looks'][1]['model'],
                     c['date_median']) for c in res['creators']], flush=True)
