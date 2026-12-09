"""Which side of the street is a sideless NoSidewalk label on? (follow-up to #208 / #209)

Project Sidewalk leaves `street_side` empty when its estimated label position falls within
1 m of the street centerline (measured on the 2026-12-09 Laurens snapshot: every sided label
is >= 1.0007 m off, every sideless one < 0.994 m). 159 of the 1,791 expert NoSidewalk labels
there have no side; 39 of them are the only labels on #209's 8 "unknown" faces.

This script builds Jon's hand labels for those 159 and scores side rules against them:

    # local: geometry for every expert NoSidewalk label, and the crop job list for the sideless ones
    python scripts/nosidewalk_sides.py prepare
    # on a host that mounts the lab share (recycle): context crops from the PS pano store
    python3 scripts/nosidewalk_sides.py crops --jobs crop_jobs.csv --out <dir>/img
    # local: the review page (one label at a time, keys 1/2/3, localStorage, Export JSON)
    python scripts/nosidewalk_sides.py page --out <dir>
    # local: score the side rules on the sided labels and on Jon's exported verdicts
    python scripts/nosidewalk_sides.py score --verdicts <dir>/side_verdicts.json

The page is blind: it shows the label in the image, the camera on an aerial map, and the two
faces of the street in two colours, never a rule's guess. `crops` needs only numpy and Pillow.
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
        lateral = -math.sin(math.radians(bearing - tangent))          # + = toward left
        rec.update(geometry='ok', cam_lat=p['lat'], cam_lng=p['lng'],
                   cam_cross_m=round(cam_cross, 3), tangent_deg=round(tangent, 3),
                   bearing_deg=round(bearing, 3), lateral_sin=round(lateral, 4))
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
    Image.MAX_IMAGE_PIXELS = None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    cache = {}
    done = missing = 0
    for j in csv.DictReader(open(args.jobs, encoding='utf-8')):
        pid = j['pano_id']
        path = Path(args.store) / pid[:2] / f'{pid}.jpg'
        if not path.exists():
            print('MISSING', j['label_id'], path)
            missing += 1
            continue
        if pid not in cache:
            cache.clear()
            cache[pid] = np.asarray(Image.open(path).convert('RGB'))
        img = cache[pid]
        H, W = img.shape[:2]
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
    print(f'crops: {done} labels, {missing} panos missing from the store')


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
    +-CTX_HALF_DEG; the strip is the whole 360, centred on the camera heading."""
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
    items = []
    for r in labels:
        g = geoms[int(r['street_edge_id'])]
        tangent = float(r['tangent_deg']) if r.get('tangent_deg') else None
        left_name = compass8((tangent - 90) % 360) if tangent is not None else '?'
        right_name = compass8((tangent + 90) % 360) if tangent is not None else '?'
        cam = [float(r['cam_lat']), float(r['cam_lng'])] if r.get('cam_lat') else None
        ray = None
        if cam is not None:
            b = math.radians(float(r['bearing_deg']))
            dlat = RAY_M * math.cos(b) / 111_320.0
            dlng = RAY_M * math.sin(b) / (111_320.0 * math.cos(math.radians(cam[0])))
            ray = [cam, [cam[0] + dlat, cam[1] + dlng]]
        items.append({'id': int(r['label_id']), 'uid': r['label_uid'],
                      'street': int(r['street_edge_id']), 'tags': r['tags'],
                      'cam': cam, 'ray': ray,
                      'line': [[round(lat, 7), round(lng, 7)] for lat, lng in
                               (g.frame.to_latlng(x, y) for x, y in g.xy)],
                      'left': offset_line(g, FACE_OFFSET_M), 'right': offset_line(g, -FACE_OFFSET_M),
                      'left_name': left_name, 'right_name': right_name,
                      'marks': side_marks(float(r['tangent_deg']), float(r['bearing_deg']),
                                          heading[r['label_id']])})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recheck = [int(x) for x in args.recheck.split(',')] if args.recheck else None
    name = 'side_recheck.html' if recheck else 'side_review.html'
    html = (PAGE.replace('__ITEMS__', json.dumps(items)).replace('__SERVER__', nl.SERVER)
            .replace('__RECHECK__', json.dumps(recheck)))
    (out / name).write_text(html, encoding='utf-8')
    print(f"wrote {out / name}: {len(items)} labels" + (f', re-checking {len(recheck)}' if recheck else ''))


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
def heading_side(r):
    """The heading rule (SidewalkWebpage#2886's 'heading method'): the sign of the angle between
    the camera-to-label bearing and the street's bearing at the camera's foot. Never reads the
    estimated label position, so it can decide the sub-metre band the stored side leaves empty."""
    return 'left' if float(r['lateral_sin']) > 0 else 'right'


def hand_truth(faces, labels, verdicts):
    """{face_uid: truth} with #209's unknown faces resolved by the hand sides: absent if any
    hand-sided label sits on the face, else present. Known faces keep #209's primary truth."""
    on_face = {}
    for uid, side in verdicts.items():
        if side in ('left', 'right'):
            r = labels[uid]
            on_face.setdefault(f"laurens:{r['street_edge_id']}:{side}", []).append(uid)
    out = {}
    for f in faces:
        t = f['truth']
        if t == 'unknown':
            t = 'absent' if f['face_uid'] in on_face else 'present'
        out[f['face_uid']] = t
    return out


def cmd_score(args):
    import nosidewalk_laurens as nl
    data = nl.DATA_DIR
    verdicts = json.loads(Path(args.verdicts).read_text(encoding='utf-8'))['verdicts']
    labels = {r['label_uid']: r for r in csv.DictReader(open(SIDES_DIR / 'labels.csv', encoding='utf-8'))}
    sideless = {u for u, r in labels.items() if not r['stored_side']}
    if set(verdicts) != sideless:
        raise SystemExit(f'verdicts cover {len(verdicts)} labels, expected the {len(sideless)} sideless ones')
    # 1. the heading rule against the hand sides, and against the stored side where one exists
    decided = {u: v for u, v in verdicts.items() if v in ('left', 'right')}
    agree = [u for u in decided if heading_side(labels[u]) == decided[u]]
    sided = [r for r in labels.values() if r['stored_side']]
    rule = {'hand_n_rated': len(verdicts), 'hand_n_decided': len(decided), 'hand_n_unsure': len(verdicts) - len(decided),
            'heading_agrees_with_hand': len(agree),
            'heading_disagrees_with_hand': sorted(set(decided) - set(agree), key=lambda u: int(u.split(':')[1])),
            'stored_n': len(sided),
            'heading_agrees_with_stored': sum(heading_side(r) == r['stored_side'] for r in sided)}
    bands = {}
    for name, lo, hi in (('camera_0_4m', 0, 4), ('camera_4_8m', 4, 8), ('camera_8m_plus', 8, 1e9)):
        h = [u for u in decided if lo <= abs(float(labels[u]['cam_cross_m'])) < hi]
        st = [r for r in sided if lo <= abs(float(r['cam_cross_m'])) < hi]
        bands[name] = {'hand': [sum(heading_side(labels[u]) == decided[u] for u in h), len(h)],
                       'stored': [sum(heading_side(r) == r['stored_side'] for r in st), len(st)]}
    rule['by_camera_offset'] = bands
    # 2. #209's metrics with the hand truth, as a named post-hoc sensitivity (never the primary)
    faces = [r for r in nl.nz.read_csv(data / 'face_scores.csv')]
    ht = hand_truth(faces, labels, verdicts)
    rows = []
    for f in faces:
        row = dict(f)
        row['street_edge_id'] = int(f['street_edge_id'])
        row['truth_hand'] = ht[f['face_uid']]
        for src in nl.SOURCES:
            v = f.get(f'score_{src}')
            row[f'score_{src}'] = float(v) if v not in (None, '') else None
        rows.append(row)
    by_street = {}
    for r in rows:
        by_street.setdefault(r['street_edge_id'], {})[r['street_side']] = r
    for r in rows:
        for tk in ('truth', 'truth_hand'):
            pair = {s: by_street[r['street_edge_id']][s][tk] for s in nl.SIDES}
            r[f'disc_{tk}'] = sorted(pair.values()) == ['absent', 'present']
        r['stratum'] = 'D' if r['disc_truth_hand'] else 'O'
    prev = nl.seattle_prevalence()

    def block(rr):
        out = {}
        for tk in ('truth', 'truth_hand'):
            for src in nl.SOURCES:
                m = nl.metric_block(rr, tk, f'score_{src}', nl.SEATTLE_TAU_GSV, prev)
                for k in ('n', 'n_absent', 'n_present', 'auc', 'recall', 'specificity'):
                    out[f'{tk}|{src}|{k}'] = m.get(k)
                d = nl.metric_block([r for r in rr if r[f'disc_{tk}']], tk, f'score_{src}')
                out[f'{tk}|{src}|disc_auc'] = d.get('auc')
                out[f'{tk}|{src}|disc_n_streets'] = len({r['street_edge_id'] for r in rr if r[f'disc_{tk}']})
        return out
    result = {'rule': rule, 'unknown_faces_resolved': {f['face_uid']: ht[f['face_uid']]
                                                       for f in faces if f['truth'] == 'unknown'},
              'populations': {}}
    for tag, rr in (('all', rows), ('test', [r for r in rows if r['split'] == 'test'])):
        point = block(rr)
        reps = nl.paired_bootstrap(rr, block, args.n_boot)
        result['populations'][tag] = {'point': point, 'ci95': {k: nl.nz.ci(reps, k) for k in point
                                                               if k.endswith(('|auc', '|disc_auc'))}}
    out = SIDES_DIR / 'side_metrics.json'
    with open(out, 'w', encoding='utf-8', newline='\n') as f:   # LF on every OS: byte-identical re-runs
        f.write(json.dumps(result, indent=1, sort_keys=True) + '\n')
    print(json.dumps(rule, indent=1))
    for tag in ('all', 'test'):
        P, C = result['populations'][tag]['point'], result['populations'][tag]['ci95']
        for src in nl.SOURCES:
            for tk in ('truth', 'truth_hand'):
                ci = C.get(f'{tk}|{src}|auc') or [float('nan')] * 2
                dci = C.get(f'{tk}|{src}|disc_auc') or [float('nan')] * 2
                print(f"{tag:4s} {src} {tk:10s} n={P[f'{tk}|{src}|n']:3d} AUC {P[f'{tk}|{src}|auc']:.3f} "
                      f"[{ci[0]:.3f}, {ci[1]:.3f}]  recall {P[f'{tk}|{src}|recall']:.3f} spec "
                      f"{P[f'{tk}|{src}|specificity']:.3f}  discordant {P[f'{tk}|{src}|disc_n_streets']} streets "
                      f"AUC {P[f'{tk}|{src}|disc_auc']:.3f} [{dci[0]:.3f}, {dci[1]:.3f}]")
    print(f'wrote {out}')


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
    args = ap.parse_args()
    {'prepare': cmd_prepare, 'crops': cmd_crops, 'page': cmd_page, 'score': cmd_score}[args.cmd](args)


if __name__ == '__main__':
    main()
