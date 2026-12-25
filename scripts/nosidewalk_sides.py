"""Which side of the street is a sideless NoSidewalk label on? (follow-up to #208 / #209)

Project Sidewalk leaves `street_side` empty when its estimated label position falls within
1 m of the street centerline (measured on the 2026-12-09 Laurens snapshot: every sided expert
NoSidewalk label is >= 1.0007 m off, every sideless one <= 0.9854 m). 159 of the 1,791 expert
NoSidewalk labels there have no side; 39 of them sit on the streets of #209's 8 "unknown" faces.

This script builds Jon's hand labels for those 159 and scores side rules against them:

    # local: geometry for every expert NoSidewalk label, and the crop job list for the sideless ones
    python scripts/nosidewalk_sides.py prepare
    # on a host that mounts the lab share (recycle): context crops from the PS pano store
    python3 scripts/nosidewalk_sides.py crops --jobs crop_jobs.csv --out <dir>/img
    # local: the review page (one label at a time, keys 1/2/3, localStorage, Export JSON)
    python scripts/nosidewalk_sides.py page --out <dir>
    # local: score the side rules on the sided labels and on Jon's exported verdicts
    python scripts/nosidewalk_sides.py score --verdicts <dir>/side_verdicts.json

The page shows the label in the image, the camera on an aerial map, and the two faces of the
street in two colours. It is NOT blind to the heading rule: the crop is centred on the label's
bearing and `side_marks` draws, from the street's bearing, the bearings that face each side and
which half of the screen is which face, so the label's position against those marks IS the
heading rule's answer (review 1 of PR 213 found the marks imply the rule's side on 159 of 159).
Agreement between hand sides made on this page and the rule is therefore not independent; the
hand overrides of the rule are. `page --blind N` writes the independent version: a seeded random N
with every heading- or bearing-derived cue removed (see `blind_page`); `score` reads its export,
side_verdicts_blind.json, when present (`rule.blind`). `page --second-look <ids>` re-shows the blind
disagreements with the compass and the PS link (an adjudication, reported apart in `rule.blind.second_look`). `crops` needs only numpy, Pillow and this repo's store_frame.py; a label whose
store file is not the whole panorama gets no crop (#238). The page loads Leaflet from
unpkg and aerial tiles from Esri, so it needs the network.
"""
import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

SIDES_DIR = REPO_ROOT / 'docs' / 'data' / 'nosidewalk_laurens' / 'sides'
STORE = '/projects/makeabilitylab/sidewalk_panos/Panoramas/laurens-ia'
FACE_OFFSET_M = 7.0          # where the page draws each face, metres from the centerline
RAY_M = 45.0                 # length of the viewing-direction line on the map
CTX_HALF_DEG = 55.0          # context crop: +-55 deg around the label's bearing
COMPASS8 = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')


def compass8(bearing):
    return COMPASS8[int(((bearing % 360) + 22.5) // 45) % 8]


# --- prepare -------------------------------------------------------------------------------
def cmd_prepare(args):
    import nosidewalk_laurens as nl
    snap = nl.study_snapshot()
    _, cutoff, rows, streets, _ = nl.load_snapshot(snap)
    geoms = {e: nl.nz.EdgeGeom(st['coords']) for e, st in streets.items()}
    with gzip.open(snap / 'ps_panos.csv.gz', 'rt', encoding='utf-8') as f:
        panos = {r['pano_id']: r for r in csv.DictReader(f)}
    raw = {r['label_id']: r for r in rows}
    labels = nl.expert_ns_labels(rows, cutoff)
    out, jobs = [], []
    for lab in labels:
        g = geoms.get(lab['street_edge_id'])
        p = panos.get(lab['pano_id'])
        r = raw[str(lab['label_id'])]
        rec = {'label_uid': f"{nl.CITY}:{lab['label_id']}", 'label_id': lab['label_id'],
               'street_edge_id': lab['street_edge_id'], 'stored_side': lab['side'] or '',
               'tags': '|'.join(sorted(lab['tags'])), 'pano_id': lab['pano_id'],
               'pano_source': r.get('pano_source', ''), 'centerline_offset_m': r.get('centerline_offset_m', '')}
        if g is None or p is None or lab['camera_heading'] is None:
            rec['geometry'] = 'missing'
            out.append(rec)
            continue
        bearing = nl.label_bearing(lab)
        _, cam_cross, tangent = g.project(float(p['lat']), float(p['lng']))
        other = other_edge_m(geoms, lab['street_edge_id'], float(p['lat']), float(p['lng']))
        rec.update(geometry='ok', cam_lat=p['lat'], cam_lng=p['lng'],
                   cam_cross_m=round(cam_cross, 3), tangent_deg=round(tangent, 3),
                   bearing_deg=round(bearing, 3), lateral_sin=round(lateral_sin(bearing, tangent), 4),
                   other_edge_m='' if other is None else round(other, 3))
        out.append(rec)
        if not lab['side']:
            jobs.append({'label_id': lab['label_id'], 'pano_id': lab['pano_id'],
                         'pano_x': r['pano_x'], 'pano_y': r['pano_y'],
                         'pano_width': r['pano_width'], 'pano_height': r['pano_height'],
                         'camera_heading': r['camera_heading']})
    SIDES_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(SIDES_DIR / 'labels.csv', out)
    write_csv(SIDES_DIR / 'crop_jobs.csv', jobs)
    n_sideless = sum(1 for r in out if not r['stored_side'])
    print(f'{len(out)} expert NoSidewalk labels, {n_sideless} sideless, '
          f"{sum(r['geometry'] != 'ok' for r in out)} without geometry; {len(jobs)} crop jobs")


def lateral_sin(bearing, tangent):
    """How far the camera-to-label bearing points to the LEFT of the street's digitized direction:
    -sin(bearing - tangent), so > 0 = left (the side #201 and Project Sidewalk call 'left').

    Example: a street running due north (tangent 0) and a label due west (bearing 270):
        >>> round(lateral_sin(270.0, 0.0), 6)
        1.0
    """
    return -math.sin(math.radians(bearing - tangent))


def other_edge_m(geoms, edge_id, lat, lng):
    """Distance (m) from the camera to the nearest OTHER Project Sidewalk street edge whose closest
    point to the camera is interior to that edge (not one of its end nodes), or None if there is none.

    The corner test in `score` flags a label when this is smaller than the camera's offset from its
    own street: the camera then sits nearer a cross street than the labelled one. Requiring an
    interior foot keeps the edges that only meet the labelled one at a shared node (its continuation
    past an intersection) from flagging every label near a node."""
    best = None
    for e, g in geoms.items():
        if e == edge_id:
            continue
        s, cross, _ = g.project(lat, lng)
        if 0.0 < s < g.length and (best is None or abs(cross) < best):
            best = abs(cross)
    return best


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


# --- crops (lab-share host; numpy + Pillow only) -------------------------------------------
def cmd_crops(args):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from store_frame import WRONG_FRAME, frame_counts_text, frame_status, wrong_frame_text
    Image.MAX_IMAGE_PIXELS = None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    cache = {}
    done = missing = aside = 0
    statuses = []
    for j in csv.DictReader(open(args.jobs, encoding='utf-8')):
        pid = j['pano_id']
        path = Path(args.store) / pid[:2] / f'{pid}.jpg'
        if not path.exists():
            print('MISSING', j['label_id'], path)
            missing += 1
            continue
        recorded = (j['pano_width'], j['pano_height'])
        with Image.open(path) as im:                 # lazy: the header, before the decode
            W, H = im.size
            statuses.append(frame_status((W, H), recorded))
            if statuses[-1] == WRONG_FRAME:
                print('WRONG FRAME', j['label_id'], path, wrong_frame_text((W, H), recorded))
                for kind in ('ctx', 'strip'):        # an earlier run's: off the page, not lost
                    old = out / f"{j['label_id']}_{kind}.jpg"
                    if old.exists():
                        new, n = old.with_suffix('.refused.jpg'), 1
                        while new.exists():          # one set aside before: keep both
                            n += 1
                            new = old.with_suffix(f'.refused-{n}.jpg')
                        old.replace(new)
                        print(f'SET ASIDE {old.name} (cut by an earlier run) -> {new.name}')
                        aside += 1
                continue
            if pid not in cache:
                cache.clear()
                cache[pid] = np.asarray(im.convert('RGB'))
        img = cache[pid]
        fx = float(j['pano_x']) / float(j['pano_width'])
        fy = float(j['pano_y']) / float(j['pano_height'])
        heading = float(j['camera_heading'])
        lx, ly = fx * W, fy * H
        deg_px = W / 360.0
        # context: +-CTX_HALF_DEG around the label, 20 deg above the horizon to 50 below
        y0 = int(max(0, min(H / 2 - 20 * deg_px, ly - 12 * deg_px)))
        y1 = int(min(H, max(H / 2 + 50 * deg_px, ly + 15 * deg_px)))
        cols = (np.arange(int(lx - CTX_HALF_DEG * deg_px), int(lx + CTX_HALF_DEG * deg_px)) % W)
        ctx = Image.fromarray(img[y0:y1][:, cols])
        scale = 1400 / ctx.width
        ctx = ctx.resize((1400, round(ctx.height * scale)), Image.BILINEAR)
        mx, my = (lx - (lx - CTX_HALF_DEG * deg_px)) * scale, (ly - y0) * scale
        d = ImageDraw.Draw(ctx)
        draw_ring(d, mx, my, 26)
        ticks(d, font, heading, CTX_HALF_DEG, ctx.width, centre_frac=fx)
        ctx.save(out / f"{j['label_id']}_ctx.jpg", quality=88)
        # strip: the whole 360, 25 deg above to 45 below the horizon, with the context window boxed
        sy0, sy1 = int(H / 2 - 25 * deg_px), int(H / 2 + 45 * deg_px)
        strip = Image.fromarray(img[sy0:sy1])
        s2 = 1600 / strip.width
        strip = strip.resize((1600, round(strip.height * s2)), Image.BILINEAR)
        d = ImageDraw.Draw(strip)
        draw_ring(d, lx * s2, (ly - sy0) * s2, 14)
        bx0 = (lx - CTX_HALF_DEG * deg_px) * s2
        bx1 = (lx + CTX_HALF_DEG * deg_px) * s2
        for off in (0, -1600, 1600):
            d.rectangle([bx0 + off, 2, bx1 + off, strip.height - 3], outline=(255, 255, 0), width=3)
        ticks(d, font, heading, 180.0, strip.width, centre_frac=0.5)
        strip.save(out / f"{j['label_id']}_strip.jpg", quality=85)
        done += 1
    print(f'crops: {done} labels, {missing} panos missing from the store, {aside} old crops set aside; '
          f'labels by their store file: {frame_counts_text(statuses)}')


def draw_ring(d, x, y, r):
    d.ellipse([x - r - 3, y - r - 3, x + r + 3, y + r + 3], outline=(255, 255, 255), width=4)
    d.ellipse([x - r, y - r, x + r, y + r], outline=(230, 0, 60), width=5)


def ticks(d, font, heading, half_deg, width, centre_frac):
    """Compass labels along the top edge: column x shows bearing heading + (x_frac - 0.5) 360."""
    centre_bearing = heading + (centre_frac - 0.5) * 360.0
    for b in range(0, 360, 15):
        rel = (b - centre_bearing + 540) % 360 - 180          # -180..180 from the image centre
        if abs(rel) > half_deg:
            continue
        x = width / 2 + rel / half_deg * width / 2
        major = b % 45 == 0
        d.line([x, 0, x, 18 if major else 9], fill=(255, 255, 255), width=3 if major else 2)
        if major:
            t = COMPASS8[b // 45]
            d.text((x + 4, 18), t, fill=(255, 255, 255), font=font, stroke_width=3, stroke_fill=(0, 0, 0))


# --- page -------------------------------------------------------------------------------------
def offset_line(g, metres):
    """lat/lng list of the edge's polyline shifted `metres` to its left (negative = right)."""
    import numpy as np
    pts = []
    n = len(g.xy)
    for i in range(n):
        a = g.xy[max(i - 1, 0)]
        b = g.xy[min(i + 1, n - 1)]
        d = b - a
        L = float(np.hypot(*d)) or 1.0
        left = np.array([-d[1], d[0]]) / L
        x, y = g.xy[i] + metres * left
        lat, lng = g.frame.to_latlng(x, y)
        pts.append([round(lat, 7), round(lng, 7)])
    return pts


def wrap180(a):
    return (a + 540.0) % 360.0 - 180.0


def side_marks(tangent, label_bearing, camera_heading):
    """Horizontal positions (% of image width) of the bearings that face each side of the street.

    Uses only the street's orientation, never the camera position, so a camera recorded metres off
    the street cannot move them. The context crop is centred on the label's bearing and spans
    +-CTX_HALF_DEG; the strip is the whole 360, centred on the camera heading. Because the label sits
    at the crop's centre, its place against these marks is the heading rule's answer: the marks
    show the rater the rule's side (see the module docstring)."""
    out = {'ctx': [], 'strip': [], 'ctx_along': None, 'strip_along': []}
    for side, normal in (('left', tangent - 90.0), ('right', tangent + 90.0)):
        rel = wrap180(normal - label_bearing)
        if abs(rel) <= CTX_HALF_DEG:
            out['ctx'].append({'side': side, 'x': round(50 + rel / CTX_HALF_DEG * 50, 2)})
        out['strip'].append({'side': side, 'x': round(50 + wrap180(normal - camera_heading) / 360 * 100, 2)})
    # Looking along the street: facing the digitized direction, its left face is on screen-left.
    for along, screen_left in ((tangent, 'left'), (tangent + 180.0, 'right')):
        out['strip_along'].append({'x': round(50 + wrap180(along - camera_heading) / 360 * 100, 2),
                                   'name': compass8(along)})
        rel = wrap180(along - label_bearing)
        if abs(rel) <= CTX_HALF_DEG:
            out['ctx_along'] = {'x': round(50 + rel / CTX_HALF_DEG * 50, 2), 'name': compass8(along),
                                'screen_left': screen_left}
    return out


def page_item(r, g, camera_heading):
    """One label's entry in the review page: map lines, the two faces, their compass names, marks.

    `r` is a labels.csv row, `g` its street's EdgeGeom. The blue face ('left', keys 1) is the one
    left of the edge's digitized direction, drawn FACE_OFFSET_M to that side."""
    tangent = float(r['tangent_deg']) if r.get('tangent_deg') else None
    cam = [float(r['cam_lat']), float(r['cam_lng'])] if r.get('cam_lat') else None
    ray = None
    if cam is not None:
        b = math.radians(float(r['bearing_deg']))
        dlat = RAY_M * math.cos(b) / 111_320.0
        dlng = RAY_M * math.sin(b) / (111_320.0 * math.cos(math.radians(cam[0])))
        ray = [cam, [cam[0] + dlat, cam[1] + dlng]]
    no_marks = {'ctx': [], 'strip': [], 'ctx_along': None, 'strip_along': []}
    return {'id': int(r['label_id']), 'uid': r['label_uid'],
            'street': int(r['street_edge_id']), 'tags': r['tags'],
            'cam': cam, 'ray': ray,
            'line': [[round(lat, 7), round(lng, 7)] for lat, lng in
                     (g.frame.to_latlng(x, y) for x, y in g.xy)],
            'left': offset_line(g, FACE_OFFSET_M), 'right': offset_line(g, -FACE_OFFSET_M),
            'left_name': compass8((tangent - 90) % 360) if tangent is not None else '?',
            'right_name': compass8((tangent + 90) % 360) if tangent is not None else '?',
            'marks': (side_marks(tangent, float(r['bearing_deg']), camera_heading)
                      if r.get('geometry') == 'ok' and camera_heading is not None else no_marks)}


def cmd_page(args):
    import nosidewalk_laurens as nl
    snap = nl.study_snapshot()
    _, _, _, streets, _ = nl.load_snapshot(snap)
    geoms = {e: nl.nz.EdgeGeom(st['coords']) for e, st in streets.items()}
    labels = [r for r in csv.DictReader(open(SIDES_DIR / 'labels.csv', encoding='utf-8'))
              if not r['stored_side']]
    labels.sort(key=lambda r: (int(r['street_edge_id']), int(r['label_id'])))
    heading = {r['label_id']: float(r['camera_heading'])
               for r in csv.DictReader(open(SIDES_DIR / 'crop_jobs.csv', encoding='utf-8'))}
    items = [page_item(r, geoms[int(r['street_edge_id'])], heading.get(r['label_id'])) for r in labels]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.second_look:
        ids = [int(x) for x in args.second_look.split(',')]
        html = second_look_page(items, nl.SERVER, ids)
        (out / 'side_adjudicate.html').write_text(html, encoding='utf-8')
        print(f"wrote {out / 'side_adjudicate.html'}: {len(ids)} labels")
        return
    if args.blind:
        if args.recheck:
            raise SystemExit('--blind and --recheck do not combine')
        html, sample = blind_page(items, nl.SERVER, args.blind, args.seed)
        (out / 'side_blind.html').write_text(html, encoding='utf-8')
        print(f"wrote {out / 'side_blind.html'}: {len(sample)} of {len(items)} labels, seed {args.seed}")
        return
    recheck = [int(x) for x in args.recheck.split(',')] if args.recheck else None
    unknown = sorted(set(recheck or []) - {it['id'] for it in items})
    if unknown:
        raise SystemExit(f'--recheck: {unknown} are not among the {len(items)} sideless labels')
    name = 'side_recheck.html' if recheck else 'side_review.html'
    html = (PAGE.replace('__ITEMS__', json.dumps(items)).replace('__SERVER__', nl.SERVER)
            .replace('__RECHECK__', json.dumps(recheck)))
    (out / name).write_text(html, encoding='utf-8')
    print(f"wrote {out / name}: {len(items)} labels" + (f', re-checking {len(recheck)}' if recheck else ''))


TICK_PX = 52   # the compass ticks `crops` draws fill the top ~45 px of both images
BLIND_SEED = 20261209


def blind_page(items, server, n, seed):
    """The blind re-rate page: a seeded random `n` of the sideless labels, in that random order, with
    everything derived from the camera heading or the label bearing taken away.

    Review 1 of PR 213 showed the main page drew the heading rule's answer (side marks, the
    street-ahead line, the map's viewing ray, and the compass ticks with the north-up map). Here the
    marks and the ray are dropped and the ticks are covered, so the rater must place the label by
    matching what the panorama shows to the aerial map. The Project Sidewalk link goes too (its viewer
    shows a heading). Verdicts save under their own localStorage key and export to
    side_verdicts_blind.json with the seed and the sample. Returns (html, sampled ids)."""
    import random
    by_id = {it['id']: it for it in items}
    sample = random.Random(seed).sample(sorted(by_id), n)
    no_marks = {'ctx': [], 'strip': [], 'ctx_along': None, 'strip_along': []}
    bitems = [dict(by_id[i], marks=no_marks, ray=None) for i in sample]
    html = (PAGE.replace('__ITEMS__', json.dumps(bitems)).replace('__SERVER__', server)
            .replace('__RECHECK__', 'null'))
    swaps = [
        ('<title>Laurens: which side', '<title>Laurens BLIND re-rate: which side'),
        ('<strong>Which side of the street is this NoSidewalk label on?</strong>',
         '<strong>Blind re-rate: which side of the street is this NoSidewalk label on?</strong>'),
        ('  #map { height: 430px; }',
         '  #map { height: 430px; }\n  .tickmask { position: absolute; left: 0; right: 0; top: 0; background: #111; '
         'pointer-events: none; }'),
        ('alt="The label\'s view, with the label circled in red; compass bearings along the top edge; dashed blue and '
         'orange lines mark the directions that face each side of the street"',
         'alt="The label\'s view, with the label circled in red"'),
        ('alt="The whole panorama, label circled, yellow box = the view above; dashed blue and orange lines mark the '
         'directions that face each side of the street"',
         'alt="The whole panorama, label circled, yellow box = the view above"'),
        ('<div class="meta">Dashed blue / orange lines: looking that way you face that side of the street. White dashed '
         'line: looking along the street; left of it is the side named on the left badge. All from the street\'s '
         'direction only, not the camera position.</div>',
         '<div class="meta">No side marks and no compass, on purpose. Match what the panorama shows (houses, '
         'driveways, trees, a cross street) to the aerial map; the white dot is the camera. If you cannot place the '
         'label, press 3.</div>'),
        (', the camera as a white dot and the viewing direction as a white line"', ', the camera as a white dot"'),
        ("const STORE = 'nosidewalk_sides_208_laurens';",
         f"const STORE = 'nosidewalk_sides_208_laurens_blind_{seed}';\nconst SEED = {seed};"),
        ("  document.getElementById('strip').src = 'img/' + it.id + '_strip.jpg';\n",
         "  document.getElementById('strip').src = 'img/' + it.id + '_strip.jpg';\n"
         "  for (const id of ['ctx', 'strip']) {   // hide each image until its compass ticks are covered\n"
         "    const im = document.getElementById(id), w = im.parentNode;\n"
         "    let m = w.querySelector('.tickmask');\n"
         "    if (!m) { m = document.createElement('div'); m.className = 'tickmask'; w.appendChild(m); }\n"
         "    im.style.visibility = 'hidden';\n"
         f"    const cover = () => {{ m.style.height = ({TICK_PX} / im.naturalHeight * 100) + '%'; "
         "im.style.visibility = 'visible'; };\n"
         "    if (im.complete && im.naturalHeight) cover(); else im.onload = cover;\n"
         "  }\n"),
        (" +\n    `<br><a href=\"${SERVER}/label/${it.id}\" target=\"_blank\" rel=\"noopener\">Open in Project "
         "Sidewalk</a>`;", ';'),
        ("    L.polyline(it.ray, {color: '#fff', weight: 2, dashArray: '2 5'}).addTo(layer);\n", ''),
        ("const out = {page: 'nosidewalk_sides_208', exported: new Date().toISOString(), n_items: ITEMS.length,",
         "const out = {page: 'nosidewalk_sides_208_blind', exported: new Date().toISOString(), n_items: ITEMS.length, "
         "seed: SEED, sample: ITEMS.map(it => it.uid),"),
        ("a.download = 'side_verdicts.json';", "a.download = 'side_verdicts_blind.json';"),
    ]
    for old, new in swaps:
        if html.count(old) != 1:
            raise RuntimeError(f'blind_page: expected one {old[:60]!r} in the page template')
        html = html.replace(old, new)
    return html, sample


def second_look_page(items, server, ids):
    """The second-look page for the blind re-rate's disagreements (Jon's request, 2026-12-09): those labels
    with no side marks and no viewing ray, but with the compass ticks and the Project Sidewalk link, so the
    rater can orient. Its answers are an adjudication of the blind disagreements, reported apart from the
    blind number (`rule.blind.second_look`): a second look at disagreements only can move agreement one way.
    Own localStorage key; exports side_verdicts_adjudicate.json (committed as side_verdicts_second_look.json)."""
    by_id = {it['id']: it for it in items}
    missing = sorted(set(ids) - set(by_id))
    if missing:
        raise SystemExit(f'--second-look: {missing} are not among the {len(items)} sideless labels')
    no_marks = {'ctx': [], 'strip': [], 'ctx_along': None, 'strip_along': []}
    shown = [dict(by_id[i], marks=no_marks, ray=None) for i in ids]
    html = (PAGE.replace('__ITEMS__', json.dumps(shown)).replace('__SERVER__', server)
            .replace('__RECHECK__', 'null'))
    heading = ', '.join(f'laurens:{i}' for i in ids)
    for old, new in [
            ("const STORE = 'nosidewalk_sides_208_laurens';", "const STORE = 'nosidewalk_sides_208_laurens_adjudicate';"),
            ("<strong>Which side of the street is this NoSidewalk label on?</strong>",
             f"<strong>Second look at the {len(ids)} blind disagreements ({heading})</strong>"),
            ("    L.polyline(it.ray, {color: '#fff', weight: 2, dashArray: '2 5'}).addTo(layer);\n", ''),
            ("a.download = 'side_verdicts.json';", "a.download = 'side_verdicts_adjudicate.json';"),
            ("page: 'nosidewalk_sides_208',", "page: 'nosidewalk_sides_208_adjudicate',")]:
        if html.count(old) != 1:
            raise RuntimeError(f'second_look_page: expected one {old[:60]!r} in the page template')
        html = html.replace(old, new)
    return html


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Laurens: which side is each NoSidewalk label on?</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #111; color: #eee; }
  header { padding: 8px 14px; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; background: #222; }
  header button { font-size: 15px; padding: 6px 12px; }
  main { display: grid; grid-template-columns: 1fr 430px; gap: 10px; padding: 10px; }
  .imgwrap { position: relative; }
  #ctx { width: 100%; display: block; }
  #strip { width: 100%; display: block; margin-top: 6px; }
  .mark { position: absolute; top: 0; bottom: 0; width: 0; border-left: 3px dashed; pointer-events: none; opacity: 0.85; }
  .mark span { position: absolute; bottom: 6px; left: 50%; transform: translateX(-50%); white-space: nowrap;
               font-size: 14px; font-weight: 600; padding: 2px 6px; border-radius: 3px; }
  .mark.left { border-color: #2b8cf0; } .mark.left span { background: #2b8cf0; color: #fff; }
  .mark.right { border-color: #ff8c00; } .mark.right span { background: #ff8c00; color: #000; }
  .mark.along { border-color: #fff; } .mark.along span { background: #fff; color: #000; }
  .edge { position: absolute; top: 40%; font-size: 17px; font-weight: 700; padding: 4px 10px; border-radius: 4px; pointer-events: none; }
  .edge.left { background: #2b8cf0; color: #fff; } .edge.right { background: #ff8c00; color: #000; }
  #map { height: 430px; }
  .choice { display: block; width: 100%; font-size: 17px; padding: 10px; margin: 6px 0; border: 3px solid transparent; cursor: pointer; }
  .choice.sel { border-color: #fff; }
  #c-left { background: #1f6fb4; color: #fff; }
  #c-right { background: #e07b00; color: #000; }
  #c-unsure { background: #555; color: #fff; }
  .meta { font-size: 14px; color: #bbb; line-height: 1.5; }
  a { color: #8cf; }
  kbd { background: #333; border: 1px solid #666; border-radius: 3px; padding: 0 4px; }
</style>
</head>
<body>
<header>
  <strong>Which side of the street is this NoSidewalk label on?</strong>
  <span id="pos"></span>
  <button id="prev" aria-label="Previous label">&larr; Prev</button>
  <button id="next" aria-label="Next label">Next &rarr;</button>
  <button id="nextopen">Next unrated</button>
  <button id="export">Export verdicts</button>
  <span class="meta"><kbd>1</kbd> blue face, <kbd>2</kbd> orange face, <kbd>3</kbd> can't tell, <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> move. Saved in this browser as you go.</span>
</header>
<main>
  <section>
    <div class="imgwrap" id="ctxwrap"><img id="ctx" alt="The label's view, with the label circled in red; compass bearings along the top edge; dashed blue and orange lines mark the directions that face each side of the street"></div>
    <div class="imgwrap" id="stripwrap"><img id="strip" alt="The whole panorama, label circled, yellow box = the view above; dashed blue and orange lines mark the directions that face each side of the street"></div>
    <div class="meta">Dashed blue / orange lines: looking that way you face that side of the street. White dashed line: looking along the street; left of it is the side named on the left badge. All from the street's direction only, not the camera position.</div>
  </section>
  <aside>
    <div id="map" role="img" aria-label="Aerial map: the street with its two faces in blue and orange, the camera as a white dot and the viewing direction as a white line"></div>
    <button class="choice" id="c-left" data-v="left">1 &middot; Blue face (<span id="ln"></span> side, solid)</button>
    <button class="choice" id="c-right" data-v="right">2 &middot; Orange face (<span id="rn"></span> side, dashed)</button>
    <button class="choice" id="c-unsure" data-v="unsure">3 &middot; Can't tell</button>
    <div class="meta" id="info"></div>
  </aside>
</main>
<script>
const ITEMS = __ITEMS__;
const RECHECK = __RECHECK__;   // label ids to step through again (null = all)
const VIEW = RECHECK ? ITEMS.filter(it => RECHECK.includes(it.id)) : ITEMS;
const SERVER = '__SERVER__';
const STORE = 'nosidewalk_sides_208_laurens';
let verdicts = JSON.parse(localStorage.getItem(STORE) || '{}');
let i = 0;
const map = L.map('map');
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom: 21, maxNativeZoom: 19, attribution: 'Imagery &copy; Esri'}).addTo(map);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}',
  {maxZoom: 21, maxNativeZoom: 19, opacity: 0.6}).addTo(map);
let layer = L.layerGroup().addTo(map);
function save() { localStorage.setItem(STORE, JSON.stringify(verdicts)); }
function show() {
  const it = VIEW[i];
  document.getElementById('ctx').src = 'img/' + it.id + '_ctx.jpg';
  document.getElementById('strip').src = 'img/' + it.id + '_strip.jpg';
  for (const [wrap, key] of [['ctxwrap', 'ctx'], ['stripwrap', 'strip']]) {
    const w = document.getElementById(wrap);
    w.querySelectorAll('.mark').forEach(m => m.remove());
    w.querySelectorAll('.edge').forEach(m => m.remove());
    const add = (cls, x, text) => {
      const d = document.createElement('div');
      d.className = 'mark ' + cls; d.style.left = x + '%';
      d.innerHTML = '<span>' + text + '</span>'; w.appendChild(d);
    };
    for (const m of it.marks[key]) add(m.side, m.x, m.side === 'left' ? 'blue side' : 'orange side');
    const along = key === 'ctx' ? (it.marks.ctx_along ? [it.marks.ctx_along] : []) : it.marks.strip_along;
    for (const a of along) add('along', a.x, 'street ahead (' + a.name + ')');
    if (key === 'ctx' && it.marks.ctx_along) {
      const sl = it.marks.ctx_along.screen_left, sr = sl === 'left' ? 'right' : 'left';
      const nm = s => s === 'left' ? 'blue side' : 'orange side';
      const L_ = document.createElement('div'); L_.className = 'edge ' + sl; L_.style.left = '8px';
      L_.textContent = '◀ ' + nm(sl); w.appendChild(L_);
      const R_ = document.createElement('div'); R_.className = 'edge ' + sr; R_.style.right = '8px';
      R_.textContent = nm(sr) + ' ▶'; w.appendChild(R_);
    }
  }
  document.getElementById('ln').textContent = it.left_name;
  document.getElementById('rn').textContent = it.right_name;
  const n = Object.keys(verdicts).length;
  document.getElementById('pos').textContent = RECHECK
    ? `Re-check ${i + 1} of ${VIEW.length} (your earlier answer is outlined) · ${n} of ${ITEMS.length} rated`
    : `Label ${i + 1} of ${ITEMS.length} · ${n} rated`;
  document.getElementById('info').innerHTML =
    `${it.uid} · street ${it.street}` + (it.tags ? ` · tags: ${it.tags.replaceAll('|', ', ')}` : '') +
    `<br><a href="${SERVER}/label/${it.id}" target="_blank" rel="noopener">Open in Project Sidewalk</a>`;
  layer.clearLayers();
  L.polyline(it.line, {color: '#fff', weight: 2, opacity: 0.8}).addTo(layer);
  L.polyline(it.left, {color: '#2b8cf0', weight: 7, opacity: 0.85}).addTo(layer);
  L.polyline(it.right, {color: '#ff8c00', weight: 7, opacity: 0.85, dashArray: '10 8'}).addTo(layer);
  const pts = it.line.concat(it.left, it.right);
  if (it.cam) {
    L.polyline(it.ray, {color: '#fff', weight: 2, dashArray: '2 5'}).addTo(layer);
    L.circleMarker(it.cam, {radius: 7, color: '#000', weight: 2, fillColor: '#fff', fillOpacity: 1}).addTo(layer);
    pts.push(it.cam);
  }
  map.fitBounds(L.latLngBounds(pts).pad(0.15));
  for (const b of document.querySelectorAll('.choice')) b.classList.toggle('sel', verdicts[it.id] === b.dataset.v);
}
function rate(v) { verdicts[VIEW[i].id] = v; save(); if (i < VIEW.length - 1) i++; show(); }
for (const b of document.querySelectorAll('.choice')) b.onclick = () => rate(b.dataset.v);
document.getElementById('prev').onclick = () => { if (i > 0) i--; show(); };
document.getElementById('next').onclick = () => { if (i < VIEW.length - 1) i++; show(); };
document.getElementById('nextopen').onclick = () => {
  const j = VIEW.findIndex(it => !(it.id in verdicts)); if (j >= 0) { i = j; show(); } else alert('All labels rated. Export when ready.'); };
document.getElementById('export').onclick = () => {
  const left = ITEMS.filter(it => !(it.id in verdicts)).length;
  if (left && !confirm(left + ' labels are unrated. Export anyway?')) return;
  const out = {page: 'nosidewalk_sides_208', exported: new Date().toISOString(), n_items: ITEMS.length,
               verdicts: Object.fromEntries(ITEMS.filter(it => it.id in verdicts).map(it => [it.uid, verdicts[it.id]]))};
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
  a.download = 'side_verdicts.json'; a.click();
};
document.addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT') return;
  if (ev.key === '1') rate('left'); else if (ev.key === '2') rate('right'); else if (ev.key === '3') rate('unsure');
  else if (ev.key === 'ArrowLeft') document.getElementById('prev').click();
  else if (ev.key === 'ArrowRight') document.getElementById('next').click();
});
const first = RECHECK ? -1 : VIEW.findIndex(it => !(it.id in verdicts)); i = first >= 0 ? first : 0;
show();
</script>
</body>
</html>
"""


# --- score -----------------------------------------------------------------------------------
VERDICTS = ('left', 'right', 'unsure')
TRUTH_KEYS = ('truth', 'truth_hand')
BANDS = (('camera_0_4m', 0, 4), ('camera_4_8m', 4, 8), ('camera_8m_plus', 8, 1e9))
BOOTSTRAP_METHOD = ("each truth bootstrapped as #209 bootstraps its own: AUC over streets resampled within that "
                    "truth's discordant / other strata; discordant AUC over that truth's discordant streets alone")
CORNER_DEFINITION = ("other_edge_m < |cam_cross_m|: the camera is nearer another Project Sidewalk street edge "
                     "(its closest point interior to that edge) than the labelled one")


def heading_side(r):
    """The heading rule (SidewalkWebpage#2886's 'heading method'): which side of the street's digitized
    direction the camera-to-label bearing points to. Never reads the estimated label position, so it can
    decide the sub-metre band the stored side leaves empty.

    Reads the SIGN of `lateral_sin`, the sign of a zero included: prepare rounds to 4 decimals and
    Python keeps the sign of a value rounded to zero (-1e-6 -> -0.0), so a tiny lateral still reads on
    its own side. Only an exact 0 (bearing exactly along the street) is a tie; it reads left.

    Example:
        >>> heading_side({'lateral_sin': '0.0'}), heading_side({'lateral_sin': '-0.0'})
        ('left', 'right')
    """
    return 'left' if math.copysign(1.0, float(r['lateral_sin'])) > 0 else 'right'


def at_corner(r):
    """The corner test (#2886's RQ5 idea, CORNER_DEFINITION). Needs prepare's `other_edge_m`."""
    v = r.get('other_edge_m')
    return v not in (None, '') and float(v) < abs(float(r['cam_cross_m']))


def check_verdicts(labels, verdicts):
    """Refuse a verdict file that does not cover exactly the sideless labels, or holds another value."""
    sideless = {u for u, r in labels.items() if not r['stored_side']}
    if set(verdicts) != sideless:
        raise SystemExit(f'verdicts cover {len(verdicts)} labels, expected the {len(sideless)} sideless ones')
    bad = sorted({v for v in verdicts.values() if v not in VERDICTS})
    if bad:
        raise SystemExit(f'verdict values {bad}: expected one of {VERDICTS}')


def rule_agreement(labels, verdicts):
    """The heading rule against the hand sides and against the stored side, by camera offset band
    (|cam_cross_m|, metres from the centerline), plus the two checks section 4.1 and 5 quote: hand
    answers within one camera-and-street group, and the corner test."""
    check_verdicts(labels, verdicts)
    by_id = lambda u: int(u.split(':')[1])  # noqa: E731
    decided = {u: v for u, v in verdicts.items() if v in ('left', 'right')}
    agree = {u for u in decided if heading_side(labels[u]) == decided[u]}
    sided = [r for r in labels.values() if r['stored_side']]
    rule = {'hand_n_rated': len(verdicts), 'hand_n_decided': len(decided), 'hand_n_unsure': len(verdicts) - len(decided),
            'heading_agrees_with_hand': len(agree),
            'heading_disagrees_with_hand': sorted(set(decided) - agree, key=by_id),
            'stored_n': len(sided),
            'heading_agrees_with_stored': sum(heading_side(r) == r['stored_side'] for r in sided)}
    bands = {}
    for name, lo, hi in BANDS:
        h = [u for u in decided if lo <= abs(float(labels[u]['cam_cross_m'])) < hi]
        st = [r for r in sided if lo <= abs(float(r['cam_cross_m'])) < hi]
        bands[name] = {'hand': [sum(u in agree for u in h), len(h)],
                       'stored': [sum(heading_side(r) == r['stored_side'] for r in st), len(st)]}
    rule['by_camera_offset'] = bands
    groups = {}
    for u in decided:
        groups.setdefault((labels[u]['pano_id'], labels[u]['street_edge_id']), set()).add(decided[u])
    rule['camera_street_groups'] = {'n': len(groups), 'n_mixed': sum(len(v) > 1 for v in groups.values())}
    flagged = [u for u in decided if at_corner(labels[u])]
    rule['corner_test'] = {'definition': CORNER_DEFINITION,
                           'misses_flagged': sorted((u for u in flagged if u not in agree), key=by_id),
                           'agreements_flagged': sum(u in agree for u in flagged)}
    return rule


def overlay_side(r, camera_heading):
    """The side the review page's marks imply for a label (review 1 of PR 213, B1), and what it showed.

    The label sits at the context crop's centre (x = 50). A side mark inside the crop is a bearing
    that faces that side; the along-street line splits the crop, with the face named by the badge on
    the label's half. Returns (side, shown) with shown in {'mark', 'along', 'both', 'none'}; side is
    None when nothing is shown, and the function raises if the two marks contradict each other.

    Example: street digitized NNE (30 deg), label WSW (250 deg): the left face's mark is inside the
    crop, and the label is right of the SW along-line, whose screen-right face is left.
        >>> overlay_side({'tangent_deg': '30', 'bearing_deg': '250'}, 200.0)
        ('left', 'both')
    """
    m = side_marks(float(r['tangent_deg']), float(r['bearing_deg']), camera_heading)
    implied = {mk['side'] for mk in m['ctx']}
    a = m['ctx_along']
    if a is not None:
        on_screen_left = 50.0 < a['x']
        implied.add(a['screen_left'] if on_screen_left else ('right' if a['screen_left'] == 'left' else 'left'))
    if len(implied) > 1:
        raise ValueError(f"{r.get('label_uid')}: marks imply both sides")
    shown = {(True, False): 'mark', (False, True): 'along', (True, True): 'both'}.get(
        (bool(m['ctx']), a is not None), 'none')
    return (implied.pop() if implied else None), shown


def overlay_agreement(labels, heading):
    """How often the page's marks imply the heading rule's side, over the sideless labels."""
    shown, same, n = {}, 0, 0
    for u, r in labels.items():
        if r['stored_side']:
            continue
        side, how = overlay_side(r, heading[r['label_id']])
        n += 1
        same += side == heading_side(r)
        shown[how] = shown.get(how, 0) + 1
    return {'n': n, 'marks_imply_heading_rule_side': same, 'shown': shown}


def hand_truth(faces, labels, verdicts):
    """{face_uid: truth} with #209's unknown faces resolved by the hand sides: absent if any
    hand-sided label sits on the face, else present. Known faces keep #209's primary truth.
    'unsure' verdicts side nothing; any other value is refused."""
    on_face = {}
    for uid, side in verdicts.items():
        if side == 'unsure':
            continue
        if side not in ('left', 'right'):
            raise ValueError(f'{uid}: verdict {side!r}')
        r = labels[uid]
        on_face.setdefault(f"laurens:{r['street_edge_id']}:{side}", []).append(uid)
    out = {}
    for f in faces:
        t = f['truth']
        if t == 'unknown':
            t = 'absent' if f['face_uid'] in on_face else 'present'
        out[f['face_uid']] = t
    return out


def face_rows(faces, labels, verdicts, sources):
    """#209's face rows (face_scores.csv) with `truth_hand` and, per truth, `disc_<truth>`: the street
    has one absent and one present face under that truth. Under `truth` that is #209's own pattern AP,
    which is checked."""
    ht = hand_truth(faces, labels, verdicts)
    rows = []
    for f in faces:
        row = dict(f)
        row['street_edge_id'] = int(f['street_edge_id'])
        row['truth_hand'] = ht[f['face_uid']]
        for src in sources:
            v = f.get(f'score_{src}')
            row[f'score_{src}'] = float(v) if v not in (None, '') else None
        rows.append(row)
    by_street = {}
    for r in rows:
        by_street.setdefault(r['street_edge_id'], {})[r['street_side']] = r
    for r in rows:
        for tk in TRUTH_KEYS:
            pair = [by_street[r['street_edge_id']][s][tk] for s in ('left', 'right')]
            r[f'disc_{tk}'] = sorted(pair) == ['absent', 'present']
        if 'pattern' in r and r['disc_truth'] != (r['pattern'] == 'AP'):
            raise SystemExit(f"{r['face_uid']}: discordance under truth disagrees with #209's pattern {r['pattern']}")
    return rows


def stratified(rows, tk):
    """Copies of `rows` with #209's bootstrap stratum for truth `tk`: 'D' on its discordant streets, else 'O'."""
    return [dict(r, stratum='D' if r[f'disc_{tk}'] else 'O') for r in rows]


def wilson95(k, n):
    """Wilson score 95% interval for k successes in n (rounded to 3 places)."""
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def blind_agreement(labels, blind, marked):
    """The heading rule against the blind re-rate (page --blind): the independent measurement review 1
    of PR 213 asked for. `blind` is side_verdicts_blind.json; its sample must be the one blind_page draws
    from its seed, and every sampled label must be rated. `marked` are the first-pass verdicts, for the
    rater's agreement with themselves across the two pages."""
    sideless = sorted(int(u.split(':')[1]) for u, r in labels.items() if not r['stored_side'])
    import random
    expect = [f'laurens:{i}' for i in random.Random(blind['seed']).sample(sideless, len(blind['sample']))]
    if blind['sample'] != expect:
        raise SystemExit('side_verdicts_blind.json: its sample is not the one page --blind draws from its seed')
    v = blind['verdicts']
    if set(v) != set(expect) or set(v.values()) - set(VERDICTS):
        raise SystemExit('side_verdicts_blind.json: every sampled label needs one of ' + ', '.join(VERDICTS))
    decided = [u for u in expect if v[u] in ('left', 'right')]
    k = sum(heading_side(labels[u]) == v[u] for u in decided)
    return {'seed': blind['seed'], 'exported': blind['exported'], 'n_sample': len(expect),
            'n_decided': len(decided), 'n_unsure': len(expect) - len(decided),
            'unsure': [u for u in expect if v[u] not in ('left', 'right')],
            'heading_agrees': k, 'wilson95': wilson95(k, len(decided)),
            'agrees_with_marked_rating': sum(marked[u] == v[u] for u in decided),
            'disagreements': [{'label': u, 'blind': v[u], 'heading_rule': heading_side(labels[u]),
                               'marked_page': marked[u]} for u in decided if heading_side(labels[u]) != v[u]]}


def second_look(labels, blind, look):
    """The rater's second look at the blind disagreements (page --second-look): must cover exactly
    those labels. Reported beside the blind number, never folded into it."""
    ids = [d['label'] for d in blind['disagreements']]
    v = look['verdicts']
    if sorted(v) != sorted(ids) or set(v.values()) - set(VERDICTS):
        raise SystemExit('side_verdicts_second_look.json must rate exactly the blind disagreements: ' + ', '.join(ids))
    return {'exported': look['exported'],
            'note': 'adjudication of the blind disagreements only, on a page with the compass and the PS link; '
                    'not part of the blind agreement',
            'labels': {u: {'second_look': v[u], 'heading_rule': heading_side(labels[u])} for u in ids},
            'agrees_with_rule': sum(v[u] == heading_side(labels[u]) for u in ids)}


def cmd_score(args):
    import nosidewalk_laurens as nl
    verdicts = json.loads(Path(args.verdicts).read_text(encoding='utf-8'))['verdicts']
    labels = {r['label_uid']: r for r in csv.DictReader(open(SIDES_DIR / 'labels.csv', encoding='utf-8'))}
    # 1. the heading rule against the hand sides, and against the stored side where one exists
    rule = rule_agreement(labels, verdicts)
    heading = {r['label_id']: float(r['camera_heading'])
               for r in csv.DictReader(open(SIDES_DIR / 'crop_jobs.csv', encoding='utf-8'))}
    rule['page_marks'] = overlay_agreement(labels, heading)
    blind_path = SIDES_DIR / 'side_verdicts_blind.json'
    if blind_path.exists():
        rule['blind'] = blind_agreement(labels, json.loads(blind_path.read_text(encoding='utf-8')), verdicts)
        look_path = SIDES_DIR / 'side_verdicts_second_look.json'
        if look_path.exists():
            rule['blind']['second_look'] = second_look(labels, rule['blind'],
                                                       json.loads(look_path.read_text(encoding='utf-8')))
    # 2. #209's metrics with the hand truth, as a named post-hoc sensitivity (never the primary)
    faces = nl.nz.read_csv(nl.DATA_DIR / 'face_scores.csv')
    rows = face_rows(faces, labels, verdicts, nl.SOURCES)
    prev = nl.seattle_prevalence()
    unknown_streets = {f['street_edge_id'] for f in faces if f['truth'] == 'unknown'}

    def block(rr):
        out = {}
        for tk in TRUTH_KEYS:
            for src in nl.SOURCES:
                m = nl.metric_block(rr, tk, f'score_{src}', nl.SEATTLE_TAU_GSV, prev)
                for k in ('n', 'n_absent', 'n_present', 'auc', 'recall', 'specificity'):
                    out[f'{tk}|{src}|{k}'] = m.get(k)
                d = nl.metric_block([r for r in rr if r[f'disc_{tk}']], tk, f'score_{src}')
                out[f'{tk}|{src}|disc_auc'] = d.get('auc')
                out[f'{tk}|{src}|disc_n_streets'] = len({r['street_edge_id'] for r in rr if r[f'disc_{tk}']})
        return out

    def cis(rr):
        """95% CIs of the AUC and the discordant AUC, per BOOTSTRAP_METHOD."""
        out = {}
        for tk in TRUTH_KEYS:
            def auc(smp):
                return {src: nl.metric_block(smp, tk, f'score_{src}').get('auc') for src in nl.SOURCES}
            st = stratified(rr, tk)
            reps = nl.paired_bootstrap(st, auc, args.n_boot)
            disc = [r for r in st if r['stratum'] == 'D']
            n_disc = len({r['street_edge_id'] for r in disc})
            dreps = nl.paired_bootstrap(disc, auc, args.n_boot) if n_disc >= nl.DISC_CI_MIN_STREETS else []
            for src in nl.SOURCES:
                out[f'{tk}|{src}|auc'] = nl.nz.ci(reps, src)
                out[f'{tk}|{src}|disc_auc'] = nl.nz.ci(dreps, src)
        return out
    result = {'rule': rule,
              'unknown_faces_resolved': {r['face_uid']: r['truth_hand'] for r in rows if r['truth'] == 'unknown'},
              'sideless_on_unknown_face_streets': sum(1 for r in labels.values() if not r['stored_side']
                                                      and r['street_edge_id'] in unknown_streets),
              'bootstrap': {'seed': nl.SEED, 'n_boot': args.n_boot, 'method': BOOTSTRAP_METHOD},
              'populations': {}}
    for tag, rr in (('all', rows), ('test', [r for r in rows if r['split'] == 'test'])):
        point = block(rr)
        result['populations'][tag] = {'point': point, 'ci95': {k: v for k, v in cis(rr).items() if v is not None}}
    # #209's published `truth` numbers must reproduce (AUC, CI, discordant AUC and its CI)
    pub = json.loads((nl.DATA_DIR / 'metrics.json').read_text(encoding='utf-8'))
    mismatch = []
    for tag in ('all', 'test'):
        mine, theirs = result['populations'][tag], pub['populations'][tag]
        for src in nl.SOURCES:
            k = f'truth|{src}|auc'
            if mine['point'][k] != theirs['point'][k] or mine['ci95'].get(k) != theirs['ci95'][k]:
                mismatch.append(f'{tag}|{k}')
    for src in nl.SOURCES:
        d, mine = pub['descriptive'][f'discordant|{src}'], result['populations']['all']
        if mine['point'][f'truth|{src}|disc_auc'] != d['auc'] or mine['ci95'].get(f'truth|{src}|disc_auc') != d['auc_ci95']:
            mismatch.append(f'all|truth|{src}|disc_auc')
    result['truth_reproduces_209'] = {'checked': 'point + ci95 of AUC (all, test) and discordant AUC (all)',
                                      'mismatches': mismatch}
    out = SIDES_DIR / 'side_metrics.json'
    with open(out, 'w', encoding='utf-8', newline='\n') as f:   # LF on every OS: byte-identical re-runs
        f.write(json.dumps(result, indent=1, sort_keys=True) + '\n')
    print(json.dumps(rule, indent=1))
    print(f"sideless labels on unknown-face streets: {result['sideless_on_unknown_face_streets']}; "
          f"#209 truth mismatches: {mismatch or 'none'}")
    for tag in ('all', 'test'):
        P, C = result['populations'][tag]['point'], result['populations'][tag]['ci95']
        for src in nl.SOURCES:
            for tk in TRUTH_KEYS:
                ci = C.get(f'{tk}|{src}|auc') or [float('nan')] * 2
                dci = C.get(f'{tk}|{src}|disc_auc') or [float('nan')] * 2
                print(f"{tag:4s} {src} {tk:10s} n={P[f'{tk}|{src}|n']:3d} AUC {P[f'{tk}|{src}|auc']:.3f} "
                      f"[{ci[0]:.3f}, {ci[1]:.3f}]  recall {P[f'{tk}|{src}|recall']:.3f} spec "
                      f"{P[f'{tk}|{src}|specificity']:.3f}  discordant {P[f'{tk}|{src}|disc_n_streets']} streets "
                      f"AUC {P[f'{tk}|{src}|disc_auc']:.3f} [{dci[0]:.3f}, {dci[1]:.3f}]")
    print(f'wrote {out}')


def cmd_figures(args):
    """docs/figures/nosidewalk-laurens-sides/misses.jpg: the context crops of the labels where the hand side
    and the heading rule disagree (side_metrics.json), 2 per row, each captioned with both answers as
    compass faces. Needs the crops `crops` wrote (--img); the figure is committed, the crops are not."""
    from PIL import Image, ImageDraw, ImageFont
    metrics = json.load(open(SIDES_DIR / 'side_metrics.json', encoding='utf-8'))
    verdicts = json.load(open(SIDES_DIR / 'side_verdicts.json', encoding='utf-8'))['verdicts']
    labels = {r['label_uid']: r for r in csv.DictReader(open(SIDES_DIR / 'labels.csv', encoding='utf-8'))}
    misses = metrics['rule']['heading_disagrees_with_hand']
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    w, cap, gap = 700, 34, 10
    tiles = []
    for uid in misses:
        r = labels[uid]
        t = float(r['tangent_deg'])
        face = {'left': compass8((t - 90) % 360), 'right': compass8((t + 90) % 360)}
        im = Image.open(Path(args.img) / f"{r['label_id']}_ctx.jpg").convert('RGB')
        im = im.resize((w, round(im.height * w / im.width)), Image.BILINEAR)
        tile = Image.new('RGB', (w, im.height + cap), (255, 255, 255))
        tile.paste(im, (0, 0))
        ImageDraw.Draw(tile).text((6, im.height + 5), f"{uid}: hand {face[verdicts[uid]]} side, heading rule "
                                  f"{face[heading_side(r)]} side", fill=(0, 0, 0), font=font)
        tiles.append(tile)
    cols = 2
    rows = (len(tiles) + cols - 1) // cols
    th = max(t.height for t in tiles)
    out = Image.new('RGB', (cols * w + (cols - 1) * gap, rows * th + (rows - 1) * gap), (255, 255, 255))
    for k, t in enumerate(tiles):
        out.paste(t, ((k % cols) * (w + gap), (k // cols) * (th + gap)))
    dest = REPO_ROOT / 'docs' / 'figures' / 'nosidewalk-laurens-sides'
    dest.mkdir(parents=True, exist_ok=True)
    out.save(dest / 'misses.jpg', quality=82)
    print(f"wrote {dest / 'misses.jpg'}: {len(tiles)} labels")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('prepare')
    c = sub.add_parser('crops')
    c.add_argument('--jobs', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--store', default=STORE)
    p = sub.add_parser('page')
    p.add_argument('--out', required=True)
    sc = sub.add_parser('score')
    sc.add_argument('--verdicts', default=str(SIDES_DIR / 'side_verdicts.json'))
    sc.add_argument('--n-boot', type=int, default=2000)
    p.add_argument('--recheck', help='comma list of label ids: write side_recheck.html stepping through only these '
                                       '(same saved verdicts; Export still writes every label)')
    p.add_argument('--blind', type=int, metavar='N',
                   help='write side_blind.html: a seeded random N of the sideless labels with no side marks, no '
                        'viewing ray, the compass ticks covered and no Project Sidewalk link (own saved verdicts)')
    p.add_argument('--seed', type=int, default=BLIND_SEED, help=f'seed for --blind (default {BLIND_SEED})')
    p.add_argument('--second-look', help='comma list of label ids: write side_adjudicate.html, those labels with no '
                                         'side marks or ray but with the compass and the PS link (an adjudication)')
    f = sub.add_parser('figures')
    f.add_argument('--img', required=True, help='the crops directory `crops` wrote')
    args = ap.parse_args()
    {'prepare': cmd_prepare, 'crops': cmd_crops, 'page': cmd_page, 'score': cmd_score,
     'figures': cmd_figures}[args.cmd](args)


if __name__ == '__main__':
    main()
