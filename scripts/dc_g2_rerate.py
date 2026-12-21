"""DC G2 stage 1 (issue 246): a blind re-rate of today's imagery at the NoSidewalk label spots of QC-a faces.

Why: the O0 spot-check (dc_g2_spotcheck.py) could not separate a 2023 GIS false present from change since the label
era, because its cards marked only a bearing (no ground point, no side of street) and its question was read as
"is there sidewalk in this image". Claude and Neon agreed a stage-1 gate (G2_failure_report.md, "Plan agreed by
Claude and Neon"): re-rate the CURRENT cards (pano 2018 or later) of the O0 faces whose GIS class is full_present,
shuffled with decoy cards from QC-a faces the GIS calls full_absent or partial, so the rater cannot tell which is
which. The output is the stratum-weighted GIS false-present rate on today's imagery:
    <= 10% -> stage 2 (O2-temporal);  10-15% -> look at the failure modes;  > 15-20% -> O3 (drop DC).

The rubric mirrors Project Sidewalk: "would you place a No Sidewalk label at the dot?" (Jon, 2026-12-21).

Each card: an equirect crop centred on the face's kerb point at the label's station (the label projected onto the
street edge, then offset FACE_OFFSET_M to the face's side), a dot there and a bracket +-5 m along the face, a caption
saying which side of the street the face is, and an overhead map (north up) with the streets, the face, the camera
and the view cone.

Steps:
    plan    (klone: ray-cast table, labels, streets) -> rerate_plan.json
    render  (Mac, streetlevel >= 0.13 for the lat/lng fallback) -> img/, pano/, cards.csv
    sheet   (--review-sheet-dir: a checkout with the undo module, PR 243) -> index.html
    score   (added once the verdicts are exported)

QC-a faces are already spent by G2; nothing here touches QC-b.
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
SEED = 248
SHEET = 'dc_g2_rerate'
N_DECOY = {'full_absent': 7, 'partial': 7}
FACE_OFFSET_M = 7.0      # PS edges are centrelines; DC residential kerbs are about 5-6 m out
BRACKET_M = 5.0
MIN_YEAR = 2018
CAM_H = 2.5
CROP_HALF_DEG = 60
CROP_PITCH = (25, -45)
MAP_PX, MAP_M = 300, 120  # overhead map: 300 px square showing 120 m


def _interior_label(line, labs, tf):
    from shapely.geometry import Point
    t, mid, best = min(10, line.length / 4), line.length / 2, None
    for r in labs:
        x, y = tf.transform(float(r['lng']), float(r['lat']))
        d = line.project(Point(x, y))
        if t <= d <= line.length - t and (best is None or abs(d - mid) < best[0]):
            best = (abs(d - mid), r, d)
    return best


def cmd_plan(args):
    sys.path.insert(0, str(Path(args.code) / 'scripts'))
    import gis_face_truth as g
    from shapely.geometry import LineString, Point
    D = Path(args.dc)
    tf = g.transformer('EPSG:4326', g.CITY_CRS['dc'])
    inv = g.transformer(g.CITY_CRS['dc'], 'EPSG:4326')
    faces = {(int(r['edge_id']), r['side']): r
             for r in csv.DictReader(gzip.open(D / 'raycast/raycast_qc_a.csv.gz', 'rt'))}
    lab, users = defaultdict(list), defaultdict(set)
    for r in csv.DictReader(gzip.open(D / 'labels/dc_labels_c3.csv.gz', 'rt')):
        k = (int(r['street_edge_id']), r['ps_side'])
        if r['label_type'] == 'NoSidewalk' and r['not_invalidated'] == 't' and k in faces:
            lab[k].append(r)
            users[k].add(r['user_id'])
    m2 = {k for k, v in lab.items() if len(v) >= 2 and faces[k]['changed'] == 'False'}
    # targets: the O0 faces (their label is the one O0 used); decoys: fresh M2 faces of the other classes
    o0 = {r['face_uid']: r for r in csv.DictReader(open(args.o0_plan))}
    pool = defaultdict(list)
    for k in sorted(m2):
        c = faces[k]['class_2023']
        if c in N_DECOY and f'dc:{k[0]}:{k[1]}' not in o0:
            pool[c].append(k)
    rng = random.Random(SEED)
    picks = [(tuple([int(u.split(':')[1]), u.split(':')[2]]), 'target', r['label_uid']) for u, r in o0.items()]
    for c, n in N_DECOY.items():
        # oversample 2x: render drops faces without a 2018+ pano, and the sheet keeps the first n per class
        picks += [(k, f'decoy_{c}', None) for k in sorted(rng.sample(pool[c], min(len(pool[c]), 2 * n)))]
    streets = g.load_ps_streets(str(D / 'raw/streets_dc.geojson'))
    em = {e: g.to_metric(LineString(s['coords']), tf) for e, s in streets.items()}

    def ll(x, y):
        lng, lat = inv.transform(x, y)
        return [round(lat, 7), round(lng, 7)]

    rows = []
    for k, role, want in picks:
        e, side = k
        line = em[e]
        if want:
            r = next(x for x in lab[k] if f"dc:{x['label_id']}" == want)
            x, y = tf.transform(float(r['lng']), float(r['lat']))
            s = line.project(Point(x, y))
        else:
            best = _interior_label(line, lab[k], tf)
            if best is None:
                continue
            _, r, s = best
        sgn = 1 if side == 'left' else -1

        def kerb(st, sign):
            st = min(max(st, 0.0), line.length)
            a, b = line.interpolate(max(st - 1, 0)), line.interpolate(min(st + 1, line.length))
            dx, dy = b.x - a.x, b.y - a.y
            n = math.hypot(dx, dy) or 1
            p = line.interpolate(st)
            return ll(p.x - dy / n * FACE_OFFSET_M * sign, p.y + dx / n * FACE_OFFSET_M * sign)   # left = (-dy, dx)

        here = Point(x, y) if want else Point(*tf.transform(float(r['lng']), float(r['lat'])))
        near = [[ll(*c) for c in em[e2].coords] for e2 in em
                if e2 != e and em[e2].distance(here) <= MAP_M * 0.75]
        opp = faces.get((e, 'left' if side == 'right' else 'right'), {})
        rows.append({'face_uid': f'dc:{e}:{side}', 'role': role, 'class_2023': faces[k]['class_2023'],
                     'built_frac_2023': faces[k]['built_frac_2023'], 'opposite_class_2023': opp.get('class_2023', ''),
                     'label_uid': f"dc:{r['label_id']}", 'label_lat': float(r['lat']), 'label_lng': float(r['lng']),
                     'n_ns_labels': len(lab[k]), 'n_ns_users': len(users[k]),
                     'face_pt': kerb(s, sgn), 'other_pt': kerb(s, -sgn),
                     'bracket': [kerb(s - BRACKET_M, sgn), kerb(s + BRACKET_M, sgn)],
                     'edge': [ll(*c) for c in line.coords], 'near_edges': near})
    meta = {'seed': SEED, 'n_decoy': N_DECOY, 'm2_sizes': dict(Counter(faces[k]['class_2023'] for k in m2)),
            'decoy_pool': {c: len(v) for c, v in pool.items()}, 'face_offset_m': FACE_OFFSET_M}
    json.dump({'meta': meta, 'faces': rows}, open(args.out, 'w'))
    print(meta, Counter(r['role'] for r in rows), '->', args.out)


def bearing(lat1, lng1, lat2, lng2):
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lng2 - lng1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360


def dist_m(lat1, lng1, lat2, lng2):
    return math.hypot((lat2 - lat1) * 111320, (lng2 - lng1) * 111320 * math.cos(math.radians(lat1)))


def rel_deg(a, b):
    return (a - b + 180) % 360 - 180


def card_image(img, meta, f):
    """Crop centred on the face's kerb point, with a dot, a bracket along the face, and the overhead map."""
    from PIL import Image, ImageDraw
    W, H = img.size
    head = math.degrees(meta.heading)
    fl, fg = f['face_pt']
    centre = rel_deg(bearing(meta.lat, meta.lon, fl, fg), head)
    cx, half = (0.5 + centre / 360) * W, CROP_HALF_DEG / 360 * W
    top, bot = (90 - CROP_PITCH[0]) / 180 * H, (90 - CROP_PITCH[1]) / 180 * H
    x0 = int(cx - half) % W
    wide = Image.new('RGB', (2 * W, H))
    wide.paste(img, (0, 0))
    wide.paste(img, (W, 0))
    crop = wide.crop((x0, int(top), x0 + int(2 * half), int(bot)))
    cw, ch = crop.size

    def px(lat, lng):
        r = rel_deg(rel_deg(bearing(meta.lat, meta.lon, lat, lng), head), centre)
        dep = math.degrees(math.atan2(CAM_H, max(dist_m(meta.lat, meta.lon, lat, lng), 0.5)))
        return cw / 2 + r / (2 * CROP_HALF_DEG) * cw, (CROP_PITCH[0] + dep) / (CROP_PITCH[0] - CROP_PITCH[1]) * ch

    d = ImageDraw.Draw(crop)
    b0, b1 = (px(*p) for p in f['bracket'])
    d.line([b0, px(fl, fg), b1], fill=(255, 220, 0), width=3)
    for p in (b0, b1):
        d.line([(p[0], p[1] - 8), (p[0], p[1] + 8)], fill=(255, 220, 0), width=3)
    x, y = px(fl, fg)
    d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(255, 40, 40), outline=(255, 255, 255), width=2)
    # side of street, as the camera sees it
    side = 'LEFT' if rel_deg(bearing(meta.lat, meta.lon, *f['face_pt']),
                             bearing(meta.lat, meta.lon, *f['other_pt'])) < 0 else 'RIGHT'
    # overhead map, north up, metres around the face point
    m = Image.new('RGB', (MAP_PX, ch), (245, 245, 240))
    md = ImageDraw.Draw(m)
    s = MAP_PX / MAP_M

    def mp(lat, lng):
        return (MAP_PX / 2 + (lng - fg) * 111320 * math.cos(math.radians(fl)) * s,
                ch / 2 - (lat - fl) * 111320 * s)

    for e in f['near_edges']:
        md.line([mp(*c) for c in e], fill=(170, 170, 170), width=6)
    md.line([mp(*c) for c in f['edge']], fill=(120, 120, 120), width=8)
    md.line([mp(*p) for p in (f['bracket'][0], f['face_pt'], f['bracket'][1])], fill=(230, 180, 0), width=5)
    cam = mp(meta.lat, meta.lon)
    for a in (-CROP_HALF_DEG, CROP_HALF_DEG):
        t = math.radians(bearing(meta.lat, meta.lon, fl, fg) + a)
        md.line([cam, (cam[0] + 60 * math.sin(t), cam[1] - 60 * math.cos(t))], fill=(60, 110, 200), width=2)
    md.ellipse([cam[0] - 6, cam[1] - 6, cam[0] + 6, cam[1] + 6], fill=(60, 110, 200))
    q = mp(fl, fg)
    md.ellipse([q[0] - 6, q[1] - 6, q[0] + 6, q[1] + 6], fill=(255, 40, 40), outline=(0, 0, 0))
    md.line([(10, ch - 12), (10 + 20 * s, ch - 12)], fill=(0, 0, 0), width=3)
    md.text((10, ch - 30), '20 m', fill=(0, 0, 0))
    md.text((MAP_PX - 20, 6), 'N', fill=(0, 0, 0))
    out = Image.new('RGB', (cw + MAP_PX, ch), (255, 255, 255))
    out.paste(crop, (0, 0))
    out.paste(m, (cw, 0))
    ImageDraw.Draw(out).line([(cw, 0), (cw, ch)], fill=(0, 0, 0), width=2)
    return out, side, round(centre, 1)


def cmd_render(args):
    sys.path.insert(0, str(HERE.parent))
    sys.path.insert(0, str(Path(args.review_sheet_dir)))
    from streetlevel import streetview
    import panorama
    from review_sheet import pano_script
    out = Path(args.out)
    (out / 'img').mkdir(parents=True, exist_ok=True)
    (out / 'pano').mkdir(exist_ok=True)
    cap = {f"dc:{r['label_id']}": r['pano_id'] for r in csv.DictReader(gzip.open(args.capture, 'rt'))}
    o0_cur = {r['face_uid']: r['pano_id'] for r in csv.DictReader(open(args.o0_cards)) if r['role'] == 'current'}
    plan = json.load(open(args.plan))['faces']
    cards, skipped = [], []
    for f in plan:
        lat, lng = f['label_lat'], f['label_lng']
        if f['role'] == 'target' and f['face_uid'] in o0_cur:
            cur = streetview.find_panorama_by_id(o0_cur[f['face_uid']])     # the same pano O0 showed
        else:
            base = streetview.find_panorama_by_id(cap[f['label_uid']]) if f['label_uid'] in cap else None
            base = base or streetview.find_panorama(lat, lng, radius=30)
            cur = None
            if base is not None:
                dated = [h for h in [base] + list(base.historical or []) if h.date]
                newest = max(dated, key=lambda h: (h.date.year, h.date.month or 0), default=None)
                if newest is not None:
                    cur = base if newest.id == base.id else streetview.find_panorama_by_id(newest.id)
        if cur is None or cur.date is None or cur.date.year < MIN_YEAR:
            skipped.append((f['face_uid'], f['role'], 'no pano' if cur is None else f'newest {cur.date}'))
            continue
        if 'google' not in str(getattr(cur, 'copyright_message', '') or 'google').lower():
            skipped.append((f['face_uid'], f['role'], 'not an official pano'))
            continue
        img = panorama.fetch_panorama(cur)
        if img is None:
            skipped.append((f['face_uid'], f['role'], 'fetch failed'))
            continue
        img = img.resize((2048, 1024))
        card, side, yaw = card_image(img, cur, f)
        cid = hashlib.sha256(f"{SEED}|{f['face_uid']}".encode()).hexdigest()[:8]
        card.save(out / 'img' / f'{cid}.jpg', quality=88)
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=85)
        (out / 'pano' / f'{cur.id}.js').write_text(pano_script(cur.id, buf.getvalue()), encoding='ascii')
        cards.append({'card_id': cid, 'face_uid': f['face_uid'], 'role': f['role'], 'class_2023': f['class_2023'],
                      'pano_id': cur.id, 'capture': f'{cur.date.year}-{cur.date.month:02d}', 'side': side,
                      'yaw': yaw, 'dist_m': round(dist_m(cur.lat, cur.lon, *f['face_pt']), 1)})
        print(cid, f['face_uid'], f['role'], cards[-1]['capture'], side, cards[-1]['dist_m'])
    with open(out / 'cards.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(cards[0]))
        w.writeheader()
        w.writerows(cards)
    json.dump(skipped, open(out / 'skipped.json', 'w'), indent=1)
    print(f"{len(cards)} cards; {Counter(c['role'] for c in cards)}; skipped {len(skipped)}")


INTRO = '''<p>Each card shows a Google Street View panorama in Washington, DC. Rate it the way you would label in
Project Sidewalk: <strong>would you place a No Sidewalk label at the red dot?</strong></p>
<ul>
<li>The <strong>red dot</strong> is the spot. The <strong>yellow bracket</strong> runs about 5 m along the street
either side of it, on the same side of the street. The caption says whether that side is to the LEFT or RIGHT of the
camera's view; the map on the right shows the camera (blue), its view, the street and the spot (red), north up.</li>
<li>The dot is placed by geometry, not by hand: it can sit a few metres off the kerb. Judge the strip of the street
side at the dot, not the dot's exact pixel.</li>
</ul>
<ul>
<li><strong>sidewalk</strong>: a paved walkway runs along the street at the dot (brick counts; behind parked cars
counts). You would not place a No Sidewalk label there.</li>
<li><strong>no sidewalk</strong>: no walkway along the street at the dot (grass, dirt, gravel, curb only, ditch,
parking). You would place a No Sidewalk label there.</li>
<li><strong>ends here</strong>: a sidewalk starts or stops within the bracket.</li>
<li><strong>setback</strong>: a walkway is there but set far back from the curb (more than about 8 m).</li>
<li><strong>can't tell</strong>: blocked, blurred, or the spot is not visible.</li>
</ul>
<p>Driveways and alleys crossing a sidewalk do not make it absent. Undo is Cmd+Z (or Ctrl+Z). Use the note for anything odd.</p>'''


def cmd_sheet(args):
    sys.path.insert(0, str(Path(args.review_sheet_dir)))
    from review_sheet import build_card_sheet
    out = Path(args.out)
    cards = list(csv.DictReader(open(out / 'cards.csv')))
    keep, per = [], Counter()
    for c in cards:          # decoys: the first n per class in plan order (the plan sampled 2n)
        cls = c['role'].removeprefix('decoy_')
        if c['role'] == 'target' or per[cls] < N_DECOY[cls]:
            keep.append(c)
            per[cls] += c['role'] != 'target'
    random.Random(SEED + 1).shuffle(keep)
    with open(out / 'sheet_cards.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(keep[0]))
        w.writeheader()
        w.writerows(keep)
    html = build_card_sheet(
        sheet=SHEET, title='DC: would you place a No Sidewalk label at the dot?', intro_html=INTRO,
        question='would you place a No Sidewalk label at the red dot?',
        verdicts=[('sidewalk', 'sidewalk'), ('no_sidewalk', 'no sidewalk'), ('ends_here', 'ends here'),
                  ('setback', 'setback'), ('cant_tell', "can't tell")],
        cards=[{'id': c['card_id'], 'label': f'Card {i}', 'img': f"img/{c['card_id']}.jpg",
                'alt': f"Card {i}: street view toward the red dot, on the {c['side'].lower()} side of the view, "
                       f"with an overhead map",
                'caption': f"The spot is on the street side to the {c['side']} of the view.",
                'pano_id': c['pano_id'], 'yaw': float(c['yaw']), 'pitch': -10} for i, c in enumerate(keep, 1)],
        export_label='jonf')
    (out / 'index.html').write_text(html, encoding='utf-8', newline='\n')
    print(f"{len(keep)} cards ({Counter(c['role'] for c in keep)}) -> {out / 'index.html'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser('plan')
    s.add_argument('--dc', required=True)
    s.add_argument('--code', required=True)
    s.add_argument('--o0-plan', required=True, help='O0 spotcheck_plan.csv')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser('render')
    s.add_argument('--plan', required=True)
    s.add_argument('--capture', required=True, help='ns_capture_dates.csv.gz (label_id, pano_id, capture_date)')
    s.add_argument('--o0-cards', required=True, help="O0 cards.csv: targets reuse O0's current pano")
    s.add_argument('--review-sheet-dir', required=True)
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_render)
    s = sub.add_parser('sheet')
    s.add_argument('--review-sheet-dir', required=True)
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_sheet)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
