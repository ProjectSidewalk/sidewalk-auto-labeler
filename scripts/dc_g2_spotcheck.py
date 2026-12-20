"""DC G2 option O0 (issue 246): a blind visual spot-check of the full-present QC-a faces that carry >= 2
NoSidewalk labels (docs/data/whole_face/multicity_dc_houston/dc/G2_failure_report.md, options section).

These faces are where the GIS (Planimetrics 2023) says "sidewalk along the whole face" while Project Sidewalk users
said "no sidewalk". The question is why. Each sampled face gets two cards: the panorama the label was placed on
(historical, 2007-2017) and today's default GSV panorama near the label. Both look at the label's spot. The rater
sees neither the date nor which card is which, only "is there a sidewalk here".

    historical no, current yes  -> built after the pano (a temporal mismatch, not a GIS error)
    historical no, current no   -> 2023 GIS false present (or a setback walk outside the window)
    historical yes              -> label error or a label projected onto the wrong face

QC-a faces are already spent by G2, so nothing here touches QC-b.

Steps:
    plan    (klone: needs the ray-cast table, labels, streets and the OSM cache) -> spotcheck_plan.csv
    render  (Mac: fetches 2 GSV panoramas per face via streetlevel)              -> img/, pano/, cards.csv
            "current" = the newest pano in the location's GSV history. Google turned down the lat/lng search
            (SingleImageSearch) that streetlevel 0.12.x uses; 0.13.0 works, so run render from a venv with it.
    sheet   -> index.html (shared review-sheet module)

Sampling (fixed before any card was looked at): stratified by the face's OSM class, seed 246:
all osm_none (15), all osm partial (4), the osm unknown face (1), and 10 of the 32 osm full_present.
One label per face: the interior NoSidewalk label nearest the face's midpoint.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 246
TAKE = {'osm_none': None, 'partial': None, 'unknown': None, 'full_present': 10}   # None = all
SHEET = 'dc_g2_spotcheck'
CROP_HALF_DEG = 60          # card image: +-60 deg around the label bearing
CROP_PITCH = (25, -45)      # degrees above / below the horizon


def cmd_plan(args):
    sys.path.insert(0, str(Path(args.code) / 'scripts'))
    import gis_face_truth as g
    from shapely.geometry import LineString, Point
    D = Path(args.dc)
    tf = g.transformer('EPSG:4326', g.CITY_CRS['dc'])
    faces = {(int(r['edge_id']), r['side']): r
             for r in csv.DictReader(gzip.open(D / 'raycast/raycast_qc_a.csv.gz', 'rt'))}
    lab, users = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(gzip.open(D / 'labels/dc_labels_c3.csv.gz', 'rt')):
        k = (int(r['street_edge_id']), r['ps_side'])
        if r['label_type'] == 'NoSidewalk' and r['not_invalidated'] == 't' and k in faces:
            lab[k].append(r)
            users[k].add(r['user_id'])
    target = sorted(k for k, v in lab.items()
                    if len(v) >= 2 and faces[k]['changed'] == 'False' and faces[k]['class_2023'] == 'full_present')
    streets = g.load_ps_streets(str(D / 'raw/streets_dc.geojson'))
    edges = sorted({k[0] for k in target})
    em = {e: g.to_metric(LineString(streets[e]['coords']), tf) for e in edges}
    boxes = g.region_boxes(streets, edges)
    bbox = (min(b['xmin'] for b in boxes.values()), min(b['ymin'] for b in boxes.values()),
            max(b['xmax'] for b in boxes.values()), max(b['ymax'] for b in boxes.values()))
    ways, _ = g.fetch_osm_ways(bbox, str(D / 'raw/overpass'))
    sw = [('built', g.to_metric(LineString(w['coords']), tf)) for w in ways.values()
          if w['tags'].get('highway') == 'footway' and w['tags'].get('footway') == 'sidewalk' and len(w['coords']) >= 2]
    osm = g.line_faces(em, sw, 'plan', gap_m=g.GAP_BRIDGE_M)
    strata = defaultdict(list)
    for k in target:
        o = osm[k]
        oc = 'osm_none' if o['built_frac'] == 0 else g.layer_class(o['built_frac'], o['side_ambiguous'])
        strata[oc].append(k)
    print('strata', {s: len(v) for s, v in strata.items()})
    rng = random.Random(SEED)
    rows = []
    for s in sorted(strata):
        ks = sorted(strata[s])
        n = TAKE.get(s)
        pick = ks if n is None or n >= len(ks) else sorted(rng.sample(ks, n))
        for k in pick:
            e, side = k
            line = em[e]
            t = min(10, line.length / 4)
            mid = line.length / 2
            best = None
            for r in lab[k]:
                x, y = tf.transform(float(r['lng']), float(r['lat']))
                d = line.project(Point(x, y))
                if t <= d <= line.length - t and (best is None or abs(d - mid) < best[0]):
                    best = (abs(d - mid), r)
            if best is None:
                continue
            r = best[1]
            opp = faces.get((e, 'left' if side == 'right' else 'right'), {})
            rows.append({'face_uid': f'dc:{e}:{side}', 'osm_stratum': s, 'stratum_size': len(ks),
                         'label_uid': f"dc:{r['label_id']}", 'label_lat': r['lat'], 'label_lng': r['lng'],
                         'label_year': r['time_created'][:4], 'n_ns_labels': len(lab[k]), 'n_ns_users': len(users[k]),
                         'built_frac_2023': faces[k]['built_frac_2023'], 'opposite_class_2023': opp.get('class_2023', '')})
    out = Path(args.out)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} faces -> {out}')


def bearing(lat1, lng1, lat2, lng2):
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lng2 - lng1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360


def crop(img, rel_deg):
    """Equirect crop centred rel_deg right of the image centre (wraps at the seam)."""
    from PIL import Image
    W, H = img.size
    cx = (0.5 + rel_deg / 360) * W
    half = CROP_HALF_DEG / 360 * W
    top, bot = (90 - CROP_PITCH[0]) / 180 * H, (90 - CROP_PITCH[1]) / 180 * H
    x0 = int(cx - half) % W
    wide = Image.new('RGB', (2 * W, H))
    wide.paste(img, (0, 0))
    wide.paste(img, (W, 0))
    out = wide.crop((x0, int(top), x0 + int(2 * half), int(bot)))
    from PIL import ImageDraw
    d, w, h = ImageDraw.Draw(out), out.size[0], out.size[1]
    for y0, y1 in ((0, 14), (h - 14, h)):          # ticks at top and bottom edges mark the bearing to the spot
        d.polygon([(w / 2 - 8, y0), (w / 2 + 8, y0), (w / 2, y1)] if y0 == 0 else
                  [(w / 2 - 8, y1), (w / 2 + 8, y1), (w / 2, y0)], fill=(255, 40, 40), outline=(0, 0, 0))
    return out


def cmd_render(args):
    sys.path.insert(0, str(HERE.parent))
    from streetlevel import streetview
    import panorama
    from review_sheet import pano_script
    out = Path(args.out)
    (out / 'img').mkdir(parents=True, exist_ok=True)
    (out / 'pano').mkdir(exist_ok=True)
    cap = {f"dc:{r['label_id']}": r['pano_id'] for r in csv.DictReader(gzip.open(args.capture, 'rt'))}
    plan = list(csv.DictReader(open(args.plan)))
    cards = []
    for p in plan:
        lat, lng = float(p['label_lat']), float(p['label_lng'])
        hist = streetview.find_panorama_by_id(cap[p['label_uid']])     # None: Google no longer serves it
        base = hist or streetview.find_panorama(lat, lng, radius=30)    # lat/lng search needs streetlevel >= 0.13
        cur = None
        if base is not None:
            dated = [h for h in [base] + list(base.historical or []) if h.date]
            newest = max(dated, key=lambda h: (h.date.year, h.date.month or 0), default=None)
            if newest is not None and (hist is None or newest.id != hist.id):
                cur = streetview.find_panorama_by_id(newest.id)
        for role, meta in (('historical', hist), ('current', cur)):
            if meta is None:
                print('no pano', p['face_uid'], role)
                continue
            img = panorama.fetch_panorama(meta)
            if img is None:
                print('fetch failed', p['face_uid'], role)
                continue
            img = img.resize((2048, 1024))
            b = bearing(meta.lat, meta.lon, lat, lng)
            rel = (b - math.degrees(meta.heading) + 180) % 360 - 180
            buf = io.BytesIO()
            img.save(buf, 'JPEG', quality=85)
            pid = meta.id
            (out / 'pano' / f'{pid}.js').write_text(pano_script(pid, buf.getvalue()), encoding='ascii')
            cid = hashlib.sha256(f"{SEED}|{p['face_uid']}|{role}".encode()).hexdigest()[:8]
            crop(img, rel).save(out / 'img' / f'{cid}.jpg', quality=88)
            d = meta.date
            cards.append({'card_id': cid, 'face_uid': p['face_uid'], 'role': role, 'pano_id': pid,
                          'capture': f'{d.year}-{d.month:02d}' if d else '', 'yaw': round(rel, 1),
                          'dist_m': round(math.dist(*(((meta.lat - lat) * 111320,
                                                       (meta.lon - lng) * 111320 * math.cos(math.radians(lat))),
                                                      (0, 0))), 1)})
    with open(out / 'cards.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cards[0]))
        w.writeheader()
        w.writerows(cards)
    print(f"{len(cards)} cards for {len(plan)} faces; roles {Counter(c['role'] for c in cards)}")


INTRO = '''<p>Each card looks from a Google Street View panorama in Washington, DC toward one spot beside the street,
straight ahead in the middle of the image, under the red ticks at the top and bottom edges. The spot may be
up to about 30 m away, down the street. Open the zoom view to look around. Cards are shuffled, and some
pairs show the same spot at different times.</p>
<p><strong>Question: is there a sidewalk at the spot straight ahead, on the side of the street the card faces?</strong></p>
<ul>
<li><strong>sidewalk</strong>: a paved walkway runs along the street at that spot (brick counts; behind parked cars
counts).</li>
<li><strong>no sidewalk</strong>: no walkway along the street there (grass, dirt, curb only, ditch, parking).</li>
<li><strong>setback</strong>: a walkway is there but set far back from the curb (more than about 8 m).</li>
<li><strong>can't tell</strong>: blocked, blurred, too dark, or the spot is not visible.</li>
</ul>
<p>Driveways and alleys crossing a sidewalk do not make it absent. Use the note for anything odd (construction,
a sidewalk on the other side only, a path through a park).</p>'''


def cmd_sheet(args):
    from review_sheet import build_card_sheet
    out = Path(args.out)
    cards = list(csv.DictReader(open(out / 'cards.csv')))
    rng = random.Random(SEED + 1)
    rng.shuffle(cards)
    html = build_card_sheet(
        sheet=SHEET, title='DC: is there a sidewalk at this spot?', intro_html=INTRO,
        question='is there a sidewalk at the spot straight ahead?',
        verdicts=[('sidewalk', 'sidewalk'), ('no_sidewalk', 'no sidewalk'), ('setback', 'setback'),
                  ('cant_tell', "can't tell")],
        cards=[{'id': c['card_id'], 'label': f'Card {i}', 'img': f"img/{c['card_id']}.jpg",
                'alt': f'Card {i}: street view toward the spot, straight ahead in the middle',
                'pano_id': c['pano_id'], 'yaw': float(c['yaw']), 'pitch': -10} for i, c in enumerate(cards, 1)],
        export_name=f'{SHEET}_verdicts.json')
    (out / 'index.html').write_text(html, encoding='utf-8', newline='\n')
    print(f'{len(cards)} cards -> {out / "index.html"}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser('plan')
    s.add_argument('--dc', required=True)
    s.add_argument('--code', required=True)
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser('render')
    s.add_argument('--plan', required=True)
    s.add_argument('--capture', required=True, help='ns_capture_dates.csv.gz (label_id, pano_id, capture_date)')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_render)
    s = sub.add_parser('sheet')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_sheet)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
