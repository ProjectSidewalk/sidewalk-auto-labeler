"""Find the densest square core (by tracker 360 street-walk samples of one creator) in a city.
Usage: python -I densest_core.py <city.csv.gz> <creator_username_or_id> <side_km> [<max_age_years>]"""
import csv, gzip, math, sys, collections
p, creator, side = sys.argv[1], sys.argv[2], float(sys.argv[3])
rows = [r for r in csv.DictReader(gzip.open(p, 'rt', encoding='utf-8')) if r['status'] == 'OK' and r['is_pano'] == 'True']
cid = collections.Counter(r['creator_id'] for r in rows).most_common(1)[0][0] if creator == 'top' else creator
pts = [(float(r['query_lat']), float(r['query_lon']), r['creator_id'] == cid) for r in rows]
allq = list(csv.DictReader(gzip.open(p, 'rt', encoding='utf-8')))
lat0 = sum(a for a, _, _ in pts) / len(pts)
kx = 111.32 * math.cos(math.radians(lat0)); ky = 110.57
cell = 0.25
g = collections.Counter(); gall = collections.Counter()
for a, o, mine in pts:
    if mine: g[(int(o * kx / cell), int(a * ky / cell))] += 1
for r in allq:
    gall[(int(float(r['query_lon']) * kx / cell), int(float(r['query_lat']) * ky / cell))] += 1
n = int(round(side / cell)); best = None
xs = [k[0] for k in g]; ys = [k[1] for k in g]
for x0 in range(min(xs), max(xs) + 1):
    for y0 in range(min(ys), max(ys) + 1):
        s = sum(g.get((x, y), 0) for x in range(x0, x0 + n) for y in range(y0, y0 + n))
        if best is None or s > best[0]:
            best = (s, x0, y0)
s, x0, y0 = best
tot = sum(gall.get((x, y), 0) for x in range(x0, x0 + n) for y in range(y0, y0 + n))
W, E = x0 * cell / kx, (x0 + n) * cell / kx; S, N = y0 * cell / ky, (y0 + n) * cell / ky
print(f'creator {cid}: {s} own 360 samples of {tot} street samples in the square ({s/max(tot,1):.2f}); ~{tot*15/1000:.1f} street-km')
print(f'bbox W {W:.5f} S {S:.5f} E {E:.5f} N {N:.5f}')
