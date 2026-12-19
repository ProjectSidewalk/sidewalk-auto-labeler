"""Read-only G2 failure diagnostics on DC QC-a (Neon g2r1, D-G2b): no derivation change, no new truth.
1. OSM class x GIS class on the 248 M2 faces.  2. Where each NoSidewalk label on M2 faces lands: the 2023
primary station class at the label's projected position (built / absent / crossing / unobserved / trim).
3. w5 / w12 flips on discordant (full_present + partial) M2 faces."""
import csv, gzip, json, sys, collections
sys.path.insert(0, 'code/scripts'); sys.path.insert(0, 'code')
import gis_face_truth as g, gis_face_raycast as rc
from shapely.geometry import LineString, Point
D = 'dc'
tf = g.transformer('EPSG:4326', g.CITY_CRS['dc'])
faces = {(int(r['edge_id']), r['side']): r for r in csv.DictReader(gzip.open(f'{D}/raycast/raycast_qc_a.csv.gz', 'rt'))
         if r['changed'] == 'False'}
lab = collections.defaultdict(list)
for r in csv.DictReader(gzip.open(f'{D}/labels/dc_labels_c3.csv.gz', 'rt')):
    k = (int(r['street_edge_id']), r['ps_side'])
    if r['label_type'] == 'NoSidewalk' and r['not_invalidated'] == 't' and k in faces:
        lab[k].append(r)
m2 = {k: v for k, v in lab.items() if len(v) >= 2}
streets = g.load_ps_streets(f'{D}/raw/streets_dc.geojson')
edges = sorted({k[0] for k in m2})
em = {e: g.to_metric(LineString(streets[e]['coords']), tf) for e in edges}
# 1 OSM x GIS
boxes = g.region_boxes(streets, edges)
bbox = (min(b['xmin'] for b in boxes.values()), min(b['ymin'] for b in boxes.values()),
        max(b['xmax'] for b in boxes.values()), max(b['ymax'] for b in boxes.values()))
ways, _ = g.fetch_osm_ways(bbox, f'{D}/raw/overpass')
sw = [('built', g.to_metric(LineString(w['coords']), tf)) for w in ways.values()
      if w['tags'].get('highway') == 'footway' and w['tags'].get('footway') == 'sidewalk' and len(w['coords']) >= 2]
osm = g.line_faces(em, sw, 'plan', gap_m=g.GAP_BRIDGE_M)
conf = collections.Counter()
for k in m2:
    o = osm[k]
    oc = 'osm_none' if o['built_frac'] == 0 else g.layer_class(o['built_frac'], o['side_ambiguous'])
    conf[f"{faces[k]['class_2023']}|{oc}"] += 1
# 2 label landing
g._raycast_init(f'{D}/raw/planimetrics', (2023,))
land = collections.defaultdict(collections.Counter)
for k, labels in m2.items():
    e, side = k
    line = em[e]
    L = {n: g._RC['idx'][(n, 2023)].local(line, g.NEIGHBOURHOOD_M, dissolve=(n == 'carriageway'))
         for n in ('carriageway', 'sidewalk', 'stairs', 'drive', 'obstructed')}
    cw = L['carriageway']
    if cw is not None:
        L['carriageway'] = cw.buffer(rc.SEAM_CLOSE_M).buffer(-rc.SEAM_CLOSE_M)
    t = min(10, line.length / 4)
    for r in labels:
        x, y = tf.transform(float(r['lng']), float(r['lat']))
        d = line.project(Point(x, y))
        if d < t or d > line.length - t:
            land[faces[k]['class_2023']]['trim'] += 1
            continue
        a, b = line.interpolate(max(d - 10, 0)), line.interpolate(min(d + 10, line.length))
        h = ((b.x - a.x) ** 2 + (b.y - a.y) ** 2) ** 0.5
        u = rc.side_normal(((b.x - a.x) / h, (b.y - a.y) / h), side)
        P = line.interpolate(d)
        Q, c = rc.curb_origin(P, u, L['carriageway'])
        if Q is None or c > rc.CURB_MAX_M:
            land[faces[k]['class_2023']]['unobserved'] += 1
            continue
        ray = LineString([(Q.x, Q.y), (Q.x + rc.RAY_LEN_M * u[0], Q.y + rc.RAY_LEN_M * u[1])])
        iv = {'road': rc.ray_intervals(ray, L['carriageway'])}
        for n in ('sidewalk', 'stairs', 'drive', 'obstructed'):
            iv[n] = rc.ray_intervals(ray, L[n])
        land[faces[k]['class_2023']][rc.classify_station(c, iv)] += 1
# 3 sensitivity flips on discordant M2
flip = collections.Counter()
for k in m2:
    f = faces[k]
    if f['class_2023'] in ('full_present', 'partial'):
        for v in ('w5', 'w12', 'stairs', 'canopy_asym'):
            flip[f"{f['class_2023']}|{v}|{f[f'class_2023_{v}']}"] += 1
out = {'m2_faces': len(m2), 'osm_x_gis_on_m2': dict(conf), 'label_landing_2023_station_class': {c: dict(v) for c, v in land.items()},
       'sensitivity_on_discordant_m2': dict(flip)}
json.dump(out, open(f'{D}/gates/g2_diag.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
