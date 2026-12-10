"""Street-view count page, St. Louis (SW#6117 step 4): the count page re-based on 2026 street imagery.

Why: the first pass (build_count_page.py) was rated from Esri's z20 aerial, which at these intersections is
the 15 cm "St Louis2022" layer dated 2022-03-09, while the AI ran on GSV panos captured 2026-08..10. Jon's
first export (count_verdicts_stlouis.json, 2026-12-10) and a spot check of 2026 panos showed crosswalks
painted since 2022 (cards 7, 11, 14, 16, 17, 20, 25). This page asks the same two questions about the
same 25 cards (same cards_key.json, same FROZEN clusters, same card order) as of the 2026 street view:

  step 1  how many marked crosswalks (0-4, 5+, can't tell), judged from the panos; aerials are context
  step 2  (after step 1 is locked) how many dots sit on no crosswalk: buttons 0..n for the card's n dots
          (no 3+ cap, which in the first pass forced 1 extra on every 4-dot card)
  step 3  has the crosswalk paint changed since the 2022 aerial (added, removed or faded, judged against the 2026
          satellite and street view)? yes / unsure / no; stored as aerial_differs

Each card shows up to three panos (2026 captures first, nearest first; older ones only to fill, dated on
the caption) as equirect strips with N/E/S/W ticks and the intersection marked, plus two north-up aerials,
each stamped with Esri's capture date for that zoom: z20 (2022 aerial, 15 cm) and z19 (2026-03 Vantor
satellite, 46 cm). After step 1 the FROZEN dots appear, numbered alike, on both aerials and every strip
(flat-ground projection, corner_gallery.pano_view, camera height 2.5 m).

Reuses: build_count_page (geometry, the cards key), the labeler's corner_gallery (pano_view,
esri_metadata_at) and panorama.fetch_panorama (GSV pixels, as main.py fetches them).

    python build_count_page_sv.py views                    # choose panos -> views_key.json (local only)
    python build_count_page_sv.py fetch --allow-network    # GSV panos, z19 Esri tiles, Esri dates
    python build_count_page_sv.py page                     # -> count_page_stlouis_sv.html (+ strips/)

Images sit beside the page (panos/, strips/, aerial/, aerial19/), referenced by relative path.
"""
import argparse
import hashlib
import html
import json
import math
import os
import shutil
import sys

import build_count_page as B

HERE = B.HERE
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', 'sidewalk-auto-labeler'))
sys.path[:0] = [REPO, os.path.join(REPO, 'scripts')]
from corner_gallery import pano_view  # noqa: E402

RESULTS = os.path.join(B.HELD, 'results.jsonl')
VIEWS = os.path.join(HERE, 'views_key.json')
PANO_DIR = os.path.join(HERE, 'panos')
STRIP_DIR = os.path.join(HERE, 'strips')
AERIAL19_DIR = os.path.join(HERE, 'aerial19')
PAGE = os.path.join(HERE, 'count_page_stlouis_sv.html')
PAGE_ID = 'count_page_stlouis_6117_step4_sv'
K_VIEWS = 3
MAX_VIEW_M = 40.0
MIN_VIEW_M = 3.0
PREFER_FROM = '2026'          # capture_date prefix order: these first
CAMERA_H = 2.5
BAND = (0.40, 0.82)           # equirect rows kept in a strip (fraction of height)
STRIP_W = 2048
Z19 = 19


# --------------------------------------------------------------------------- views

def choose(cands):
    """Up to K_VIEWS panos: those captured >= PREFER_FROM first, each group nearest-first (>= MIN_VIEW_M,
    then nearer ones). Returned nearest-first within the preferred group, then the fillers.

    >>> [c['pano_id'] for c in choose([dict(pano_id='old', dist_m=4, capture_date='2009-09'),
    ...     dict(pano_id='n1', dist_m=12, capture_date='2026-08'), dict(pano_id='n0', dist_m=2, capture_date='2026-08')])]
    ['n1', 'n0', 'old']
    """
    def order(cs):
        far = sorted((c for c in cs if c['dist_m'] >= MIN_VIEW_M), key=lambda c: (c['dist_m'], c['pano_id']))
        near = sorted((c for c in cs if c['dist_m'] < MIN_VIEW_M), key=lambda c: (-c['dist_m'], c['pano_id']))
        return far + near
    cs = [c for c in cands if c['dist_m'] <= MAX_VIEW_M]
    new = order([c for c in cs if (c.get('capture_date') or '') >= PREFER_FROM])
    old = order([c for c in cs if (c.get('capture_date') or '') < PREFER_FROM])
    return (new + old)[:K_VIEWS]


def build_views():
    key = json.load(open(B.KEY, encoding='utf-8'))
    panos = [json.loads(l)['pano'] for l in open(RESULTS, encoding='utf-8')]
    cards = []
    for cd in sorted(key['cards'], key=lambda d: d['order']):
        cands = []
        for p in panos:
            v = pano_view(p['lat'], p['lng'], p['camera_heading'], cd['lat'], cd['lng'], CAMERA_H)
            if v['dist_m'] <= MAX_VIEW_M:
                cands.append(dict(pano_id=p['panorama_id'], dist_m=v['dist_m'], capture_date=p['capture_date'],
                                  lat=p['lat'], lng=p['lng'], heading=p['camera_heading']))
        views = []
        for c in choose(cands):
            centre = pano_view(c['lat'], c['lng'], c['heading'], cd['lat'], cd['lng'], CAMERA_H)
            dots = [pano_view(c['lat'], c['lng'], c['heading'], f['lat'], f['lng'], CAMERA_H)
                    for f in cd['frozen_clusters']]
            ticks = {d: round(((b - c['heading']) / 360 + 0.5) % 1, 6) for d, b in (('N', 0), ('E', 90), ('S', 180), ('W', 270))}
            views.append(dict(pano_id=c['pano_id'], capture_date=c['capture_date'], dist_m=round(c['dist_m'], 1),
                              heading=c['heading'], centre={'x': centre['x'], 'y': centre['y']},
                              dots=[{'x': d['x'], 'y': d['y'], 'dist_m': d['dist_m']} for d in dots], ticks=ticks))
        cards.append(dict(card_id=cd['card_id'], order=cd['order'], lat=cd['lat'], lng=cd['lng'], views=views,
                          n_candidates=len(cands)))
    out = {'page_id': PAGE_ID, 'cards_key_sha256': B.sha256(B.KEY), 'camera_height_m': CAMERA_H,
           'rule': f'<= {K_VIEWS} panos within {MAX_VIEW_M} m, captured >= {PREFER_FROM} first, nearest first '
                   f'(>= {MIN_VIEW_M} m before nearer)', 'cards': cards}
    with open(VIEWS, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write('\n')
    nv = sum(len(c['views']) for c in cards)
    print(f'views_key.json: {len(cards)} cards, {nv} views, '
          f'{sum(v["capture_date"] < PREFER_FROM for c in cards for v in c["views"])} older than {PREFER_FROM}')


# --------------------------------------------------------------------------- fetch

LOCAL_PANO_DIRS = [os.path.join(B.KEEP, '..', 'xwalk-gsv-test-2026-12', 'rating', 'st-louis', 'panos')]


def local_pano(pid):
    """A copy of the pano from earlier St. Louis work (the 2026-12 crosswalk GSV test), or None."""
    for d in LOCAL_PANO_DIRS:
        p = os.path.join(d, pid + '.jpg')
        if os.path.exists(p):
            return p
    return None


def fetch(allow_network):
    from PIL import Image
    views = json.load(open(VIEWS, encoding='utf-8'))
    os.makedirs(PANO_DIR, exist_ok=True)
    want = sorted({v['pano_id'] for c in views['cards'] for v in c['views']})
    missing = [p for p in want if not os.path.exists(os.path.join(PANO_DIR, p + '.jpg'))]
    copied = 0
    for p in list(missing):
        src = local_pano(p)
        if src:
            with Image.open(src) as im:
                if im.size == (4096, 2048):
                    shutil.copyfile(src, os.path.join(PANO_DIR, p + '.jpg'))
                    missing.remove(p)
                    copied += 1
    need_tiles = tiles19_needed()
    if (missing or need_tiles) and not allow_network:
        sys.exit(f'{len(missing)} GSV panos and {len(need_tiles)} z19 Esri tiles to fetch; re-run with --allow-network')
    if missing:
        from streetlevel import streetview
        from panorama import fetch_panorama
        failed = []
        for k, p in enumerate(missing, 1):
            meta = streetview.find_panorama_by_id(p)
            img = fetch_panorama(meta) if meta else None
            if img is None:
                failed.append(p)
                continue
            img.save(os.path.join(PANO_DIR, p + '.jpg'), 'JPEG', quality=90)
            print(f'  pano {k}/{len(missing)} {p}', flush=True)
        if failed:
            print(f'FAILED panos (left out of the page): {failed}')
    print(f'panos: {len(want)} wanted, {copied} copied from earlier work, {len(missing)} fetched')
    if need_tiles:
        import requests
        for tx, ty, path in need_tiles:
            r = requests.get(B.TILE_URL.format(z=Z19, x=tx, y=ty), timeout=30, headers={'User-Agent': B.USER_AGENT})
            r.raise_for_status()
            if not r.headers.get('Content-Type', '').startswith('image/'):
                raise RuntimeError(f'tile z19 {tx},{ty}: not an image')
            open(path, 'wb').write(r.content)
        print(f'fetched {len(need_tiles)} z19 tiles')
    make_aerial19()
    esri_dates()


def window19(lat, lng):
    cx, cy = B.world_px(lat, lng, Z19)
    h = B.HALF_M / B.metres_per_world_px(lat, Z19)
    return {'x0': int(math.floor(cx - h)), 'y0': int(math.floor(cy - h)),
            'x1': int(math.ceil(cx + h)), 'y1': int(math.ceil(cy + h))}


def tiles19_needed():
    key = json.load(open(B.KEY, encoding='utf-8'))
    need = set()
    for cd in key['cards']:
        w = window19(cd['lat'], cd['lng'])
        for tx in range(w['x0'] // 256, (w['x1'] - 1) // 256 + 1):
            for ty in range(w['y0'] // 256, (w['y1'] - 1) // 256 + 1):
                p = os.path.join(B.TILE_DIR, f'{Z19}_{tx}_{ty}.jpg')
                if not os.path.exists(p):
                    need.add((tx, ty, p))
    return sorted(need)


def make_aerial19():
    from PIL import Image
    key = json.load(open(B.KEY, encoding='utf-8'))
    os.makedirs(AERIAL19_DIR, exist_ok=True)
    for cd in key['cards']:
        w = window19(cd['lat'], cd['lng'])
        tx0, ty0, tx1, ty1 = w['x0'] // 256, w['y0'] // 256, (w['x1'] - 1) // 256, (w['y1'] - 1) // 256
        mosaic = Image.new('RGB', ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                with Image.open(os.path.join(B.TILE_DIR, f'{Z19}_{tx}_{ty}.jpg')) as t:
                    mosaic.paste(t.convert('RGB'), ((tx - tx0) * 256, (ty - ty0) * 256))
        crop = mosaic.crop((w['x0'] - tx0 * 256, w['y0'] - ty0 * 256, w['x1'] - tx0 * 256, w['y1'] - ty0 * 256))
        crop.resize((B.PX, B.PX), Image.LANCZOS).save(os.path.join(AERIAL19_DIR, cd['card_id'] + '.jpg'), 'JPEG', quality=88)
    print(f'aerial19: {len(key["cards"])} in {AERIAL19_DIR}')


def esri_dates():
    """Esri's capture date at each card centre for z20 and z19 (corner_gallery.esri_metadata_at), into views_key.json."""
    from corner_gallery import esri_metadata_at
    views = json.load(open(VIEWS, encoding='utf-8'))
    for c in views['cards']:
        c['aerial_dates'] = {str(z): esri_metadata_at(c['lat'], c['lng'], z) for z in (20, 19)}
    with open(VIEWS, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(views, fh, indent=1, sort_keys=True)
        fh.write('\n')
    seen = sorted({(z, (d or {}).get('date')) for c in views['cards'] for z, d in c['aerial_dates'].items()})
    print(f'Esri dates: {seen}')


# --------------------------------------------------------------------------- page

def make_strips(views):
    from PIL import Image
    os.makedirs(STRIP_DIR, exist_ok=True)
    for c in views['cards']:
        for v in c['views']:
            out = os.path.join(STRIP_DIR, v['pano_id'] + '.jpg')
            src = os.path.join(PANO_DIR, v['pano_id'] + '.jpg')
            if os.path.exists(out) or not os.path.exists(src):
                continue
            with Image.open(src) as im:
                w, h = im.size
                band = im.crop((0, int(BAND[0] * h), w, int(BAND[1] * h)))
                band.resize((STRIP_W, round(STRIP_W * band.size[1] / w)), Image.LANCZOS).save(out, 'JPEG', quality=85)


def build_page():
    key = json.load(open(B.KEY, encoding='utf-8'))
    views = json.load(open(VIEWS, encoding='utf-8'))
    if views['cards_key_sha256'] != B.sha256(B.KEY):
        sys.exit('views_key.json was built from another cards_key.json; re-run `views`')
    make_strips(views)
    byid = {c['card_id']: c for c in views['cards']}
    cards, problems = [], []
    for cd in sorted(key['cards'], key=lambda d: d['order']):
        vc = byid[cd['card_id']]
        w19 = window19(cd['lat'], cd['lng'])
        sc = lambda lat, lng: [round((a - b) / (w19[e] - w19[s]) * B.PX, 1) for a, b, s, e in  # noqa: E731
                               zip(B.world_px(lat, lng, Z19), (w19['x0'], w19['y0']), ('x0', 'y0'), ('x1', 'y1'))]
        strips = []
        for v in vc['views']:
            if not os.path.exists(os.path.join(STRIP_DIR, v['pano_id'] + '.jpg')):
                problems.append(f"{cd['card_id']}: pano {v['pano_id']} missing")
                continue
            band = lambda y: round((y - BAND[0]) / (BAND[1] - BAND[0]), 4)  # noqa: E731
            strips.append(dict(src=f"strips/{v['pano_id']}.jpg", full=f"panos/{v['pano_id']}.jpg", date=v['capture_date'],
                               dist=v['dist_m'], ticks=v['ticks'], c=[v['centre']['x'], band(v['centre']['y'])],
                               dots=[[d['x'], band(d['y'])] for d in v['dots']]))
        ad = vc.get('aerial_dates') or {}
        cards.append(dict(id=cd['card_id'], ring=cd['ring_px'], dots=cd['dots_px'],
                          ring19=round(B.RING_M / B.metres_per_world_px(cd['lat'], Z19) / (w19['x1'] - w19['x0']) * B.PX, 1),
                          dots19=[sc(f['lat'], f['lng']) for f in cd['frozen_clusters']],
                          a20=f"aerial/{cd['card_id']}.jpg", a19=f"aerial19/{cd['card_id']}.jpg",
                          d20=(ad.get('20') or {}).get('date'), d19=(ad.get('19') or {}).get('date'), strips=strips))
    if problems:
        print('WARNING:', *problems, sep='\n  ')
    data = {'page_id': PAGE_ID, 'key_sha256': B.sha256(B.KEY), 'px': B.PX, 'placeholder': False, 'cards': cards}
    out = TEMPLATE.replace('__DATA__', json.dumps(data, separators=(',', ':'), sort_keys=True))
    out = out.replace('__TITLE__', html.escape('Crosswalk count from 2026 street view, St. Louis (25 intersections)'))
    with open(PAGE, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(out)
    print(f'{PAGE}: {len(cards)} cards, {sum(len(c["strips"]) for c in cards)} strips, key {data["key_sha256"][:16]}')


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  body { font: 16px/1.4 system-ui, sans-serif; margin: 0; background: #1b1b1b; color: #eee; }
  main { display: flex; gap: 18px; padding: 12px; align-items: flex-start; }
  #views { flex: 1; min-width: 0; }
  .aerials { display: flex; gap: 10px; }
  figure { margin: 0; }
  .aer { position: relative; width: min(38vh, 22vw); aspect-ratio: 1; background: #444; }
  .aer img, .aer svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  figcaption { font-size: 14px; padding: 3px 0 8px; }
  .stamp { font-weight: 700; }
  .old { color: #ffb74d; }
  .new { color: #81c784; }
  .strip { position: relative; width: 100%; margin-top: 4px; }
  .strip img { display: block; width: 100%; }
  .strip svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  aside { width: 360px; flex: none; }
  h1 { font-size: 18px; margin: 0 0 6px; }
  .q { font-size: 18px; font-weight: 600; margin: 12px 0 6px; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; }
  button { font: inherit; font-size: 17px; min-width: 50px; padding: 8px 11px; border-radius: 6px; border: 2px solid #888;
           background: #2c2c2c; color: #fff; cursor: pointer; }
  button:focus-visible, textarea:focus-visible, a:focus-visible { outline: 3px solid #ffd54f; outline-offset: 2px; }
  button.sel { background: #1565c0; border-color: #90caf9; }
  button:disabled { opacity: .35; cursor: default; }
  .done { color: #a5d6a7; }
  .muted { color: #aaa; font-size: 14px; }
  kbd { background: #333; border: 1px solid #666; border-radius: 3px; padding: 0 4px; font-size: 13px; }
  #prog { height: 6px; background: #333; margin-top: 8px; }
  #prog > div { height: 100%; background: #43a047; width: 0; }
  textarea { font: inherit; width: 100%; box-sizing: border-box; background: #2c2c2c; color: #fff; border: 2px solid #888;
             border-radius: 6px; padding: 8px; resize: vertical; }
  a { color: #90caf9; }
</style>
</head>
<body>
<main>
  <section id="views" aria-label="Imagery for this intersection">
    <div class="aerials">
      <figure>
        <div class="aer"><img id="a20" alt="Aerial, north up, 25 m ring around the intersection"><svg id="o20" viewBox="0 0 640 640" aria-hidden="true"></svg></div>
        <figcaption id="c20"></figcaption>
      </figure>
      <figure>
        <div class="aer"><img id="a19" alt="Satellite image, north up, 25 m ring around the intersection"><svg id="o19" viewBox="0 0 640 640" aria-hidden="true"></svg></div>
        <figcaption id="c19"></figcaption>
      </figure>
    </div>
    <div id="strips"></div>
  </section>
  <aside>
    <h1>Card <span id="pos"></span> of <span id="tot"></span> <span id="st" class="done"></span></h1>
    <div id="prog"><div></div></div>
    <p class="muted">Judge the intersection <b>as it is in 2026</b>: the street view first, the 2026 satellite for the layout.
      The 2022 aerial is only for the last question.</p>
    <div class="q" id="q1">How many marked crosswalks does this intersection have in 2026?</div>
    <p class="muted">Count those inside or touching the ring. Faded paint counts if you can still make it out.</p>
    <div class="row" id="b1" role="group" aria-labelledby="q1"></div>
    <div id="s2" hidden>
      <div class="q" id="q2">How many dots are false alarms (no crosswalk there)?</div>
      <p class="muted">A dot on or just beside a crosswalk (its edge, the stop line next to it) is not a false alarm.
        Dot positions are approximate, by a metre or two.</p>
      <div class="row" id="b2" role="group" aria-labelledby="q2"></div>
    </div>
    <div class="q" id="q3">Has the crosswalk paint changed since the 2022 aerial?</div>
    <p class="muted">Compare the 2022 aerial with the 2026 satellite and street view: paint added, removed or faded.</p>
    <div class="row" id="b3" role="group" aria-labelledby="q3"></div>
    <label class="q" for="cm" style="display:block">Comment (optional)</label>
    <textarea id="cm" rows="3" placeholder="Anything worth noting about this card"></textarea>
    <p class="muted">Keys: <kbd>0</kbd>-<kbd>5</kbd> (5 = 5+), <kbd>C</kbd> can't tell; then dots <kbd>0</kbd>-<kbd>9</kbd>;
      paint changed <kbd>Y</kbd> yes / <kbd>U</kbd> unsure / <kbd>O</kbd> no, same. <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> move,
      <kbd>Backspace</kbd> redo card (keeps comment), <kbd>M</kbd> comment, <kbd>Esc</kbd> leave it.
      Click a selected answer again to clear it. Click a strip to open the full panorama. Saved in this browser as you go.</p>
    <div class="row">
      <button id="exp" type="button">Export verdicts (<kbd>E</kbd>)</button>
      <button id="nextun" type="button">Next unrated (<kbd>N</kbd>)</button>
    </div>
    <p class="muted" id="msg" aria-live="polite"></p>
    <nav class="row" aria-label="Card navigation" style="margin-top:12px">
      <button id="prev" type="button">&larr; Previous</button>
      <button id="next" type="button">Next &rarr;</button>
    </nav>
  </aside>
</main>
<script>
const D = __DATA__;
const LS = 'verdicts:' + D.page_id + ':' + D.key_sha256;
let V = {};
try { V = JSON.parse(localStorage.getItem(LS) || '{}'); } catch (e) { V = {}; }
let i = 0, shownAt = Date.now();
const C1 = ['0', '1', '2', '3', '4', '5+', "can't tell"], K1 = ['0', '1', '2', '3', '4', '5', 'c'];
const C3 = [['yes', 'Yes, changed', 'y'], ['unsure', 'Unsure', 'u'], ['no', 'No, same', 'o']];
const $ = (id) => document.getElementById(id);
const save = () => localStorage.setItem(LS, JSON.stringify(V));
const PANO_MONTHS = (d) => { const [y, m] = d.split('-').map(Number); return y * 12 + m; };
const counted = (v) => v && v.count !== undefined;
const dotsDone = (c, v) => counted(v) && (v.count === 'cant_tell' || v.no_crosswalk_dots !== undefined);
const complete = (c, v) => dotsDone(c, v) && v.aerial_differs !== undefined;
function first() { const k = D.cards.findIndex(c => !complete(c, V[c.id])); return k < 0 ? 0 : k; }
// Clicking the selected button again clears that answer (onclear).
function mk(row, labels, onpick, sel, onclear) {
  row.innerHTML = '';
  labels.forEach((t, k) => {
    const b = document.createElement('button'); b.type = 'button'; b.textContent = t;
    if (sel === k) { b.classList.add('sel'); b.setAttribute('aria-pressed', 'true'); } else b.setAttribute('aria-pressed', 'false');
    b.onclick = () => (sel === k ? onclear() : onpick(k)); row.appendChild(b);
  });
}
function esc(s) { return String(s).replace(/[&<>"]/g, ch => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[ch])); }
function newestPano(c) { return c.strips.map(s => s.date).sort().pop(); }
function ageNote(d, c) {
  const p = newestPano(c); if (!d || !p) return '';
  const m = PANO_MONTHS(p) - PANO_MONTHS(d.slice(0, 7));
  return m > 0 ? ` (${m} months before the newest pano)` : '';
}
function dotSvg(x, y, n, r) {
  return `<circle cx="${x}" cy="${y}" r="${r}" fill="#e91e63" fill-opacity=".5" stroke="#fff" stroke-width="2.5"/>` +
         `<text x="${x + r + 2}" y="${y - r}" fill="#fff" stroke="#000" stroke-width="3" paint-order="stroke" font-size="${r * 2}" font-weight="700">${n}</text>`;
}
function draw() {
  const c = D.cards[i], v = V[c.id] || {};
  $('pos').textContent = i + 1; $('tot').textContent = D.cards.length;
  $('st').textContent = complete(c, v) ? 'done' : '';
  $('prog').firstElementChild.style.width = (100 * D.cards.filter(x => complete(x, V[x.id])).length / D.cards.length) + '%';
  const locked = counted(v) && v.count !== 'cant_tell';
  $('a20').src = c.a20; $('a19').src = c.a19;
  $('c20').innerHTML = `<span class="stamp old">Aerial ${esc(c.d20 || 'date unknown')}</span>, 15 cm (Esri z20)${esc(ageNote(c.d20, c))}`;
  $('c19').innerHTML = `<span class="stamp">Satellite ${esc(c.d19 || 'date unknown')}</span>, 46 cm (Esri z19)${esc(ageNote(c.d19, c))}`;
  for (const [o, ring, dots] of [['o20', c.ring, c.dots], ['o19', c.ring19, c.dots19]]) {
    let s = `<circle cx="320" cy="320" r="${ring}" fill="none" stroke="#ffeb3b" stroke-width="2.5" stroke-dasharray="10 6"/>` +
            `<path d="M312 320h16M320 312v16" stroke="#ffeb3b" stroke-width="2.5"/>`;
    if (locked) dots.forEach(([x, y], k) => { s += dotSvg(x, y, k + 1, 9); });
    $(o).innerHTML = s;
  }
  const box = $('strips'); box.innerHTML = '';
  if (!c.strips.length) box.innerHTML = '<p class="muted">No street panorama within 40 m.</p>';
  c.strips.forEach((st, k) => {
    const fig = document.createElement('figure'); fig.className = 'strip';
    const cls = st.date >= '2026' ? 'new' : 'old';
    const a = document.createElement('a'); a.href = st.full; a.target = '_blank'; a.rel = 'noopener';
    a.innerHTML = `<img src="${esc(st.src)}" alt="Street panorama ${k + 1}, captured ${esc(st.date)}, ${st.dist} m from the intersection; opens full size">`;
    let s = '<svg viewBox="0 0 1000 100" preserveAspectRatio="none">';
    for (const [d, x] of Object.entries(st.ticks))
      s += `<line x1="${x * 1000}" y1="0" x2="${x * 1000}" y2="7" stroke="#fff" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
    s += '</svg>';
    // Labels and markers in an un-stretched overlay (percent positions), so text and circles keep their shape.
    let lab = '';
    for (const [d, x] of Object.entries(st.ticks))
      lab += `<span style="position:absolute;left:${x * 100}%;top:2px;transform:translateX(-50%);font:700 14px system-ui;color:#fff;text-shadow:0 0 3px #000">${d}</span>`;
    lab += `<span title="intersection centre" style="position:absolute;left:${st.c[0] * 100}%;top:${st.c[1] * 100}%;transform:translate(-50%,-50%);color:#ffeb3b;font:700 22px system-ui;text-shadow:0 0 3px #000">+</span>`;
    if (locked) st.dots.forEach(([x, y], n) => {
      if (y > 1.02) return;
      lab += `<span style="position:absolute;left:${x * 100}%;top:${Math.min(y, 0.97) * 100}%;transform:translate(-50%,-50%);width:16px;height:16px;border-radius:50%;background:rgba(233,30,99,.5);border:2.5px solid #fff"></span>` +
             `<span style="position:absolute;left:calc(${x * 100}% + 11px);top:calc(${Math.min(y, 0.97) * 100}% - 22px);font:700 16px system-ui;color:#fff;text-shadow:0 0 3px #000,0 0 3px #000">${n + 1}</span>`;
    });
    const ov = document.createElement('div'); ov.style.cssText = 'position:absolute;inset:0;pointer-events:none'; ov.innerHTML = lab;
    const cap = document.createElement('figcaption');
    cap.innerHTML = `<span class="stamp ${cls}">Street view ${esc(st.date)}</span>, ${st.dist} m from the intersection`;
    fig.appendChild(a); fig.insertAdjacentHTML('beforeend', s); fig.appendChild(ov); fig.appendChild(cap); box.appendChild(fig);
  });
  const sel1 = v.count === undefined ? undefined : (v.count === 'cant_tell' ? 6 : C1.indexOf(v.count));
  mk($('b1'), C1, pick1, sel1, () => clear(['count', 'no_crosswalk_dots', 't_count_ms', 't_dots_ms']));
  $('s2').hidden = !locked;
  if (locked) {
    const labels = Array.from({length: c.dots.length + 1}, (_, k) => String(k));
    mk($('b2'), labels, pick2, v.no_crosswalk_dots === undefined ? undefined : +v.no_crosswalk_dots,
       () => clear(['no_crosswalk_dots', 't_dots_ms']));
  }
  mk($('b3'), C3.map(x => x[1]), pick3, v.aerial_differs === undefined ? undefined : C3.findIndex(x => x[0] === v.aerial_differs),
     () => clear(['aerial_differs']));
  $('cm').value = v.comment || '';
  $('prev').disabled = i === 0; $('next').disabled = i === D.cards.length - 1;
  shownAt = Date.now();
}
function maybeAdvance(c, v) { if (complete(c, v)) { if (i < D.cards.length - 1) i++; else $('msg').textContent = 'Last card. Export when all are done.'; } draw(); }
function clear(keys) {
  const c = D.cards[i], v = V[c.id]; if (!v) return;
  for (const k of keys) delete v[k];
  if (!Object.keys(v).filter(k => k !== 'at').length) delete V[c.id]; else v.at = new Date().toISOString();
  save(); draw();
}
function pick1(k) {
  const c = D.cards[i]; const v = V[c.id] = V[c.id] || {};
  v.count = k === 6 ? 'cant_tell' : C1[k]; delete v.no_crosswalk_dots; v.t_count_ms = Date.now() - shownAt; v.at = new Date().toISOString();
  if (k !== 6 && c.dots.length === 0) v.no_crosswalk_dots = '0';
  save(); maybeAdvance(c, v);
}
function pick2(k) {
  const c = D.cards[i]; const v = V[c.id]; if (!v || !counted(v) || v.count === 'cant_tell' || k > c.dots.length) return;
  v.no_crosswalk_dots = String(k); v.t_dots_ms = Date.now() - shownAt; v.at = new Date().toISOString(); save(); maybeAdvance(c, v);
}
function pick3(k) {
  const c = D.cards[i]; const v = V[c.id] = V[c.id] || {};
  v.aerial_differs = C3[k][0]; v.at = new Date().toISOString(); save(); maybeAdvance(c, v);
}
function exportJSON() {
  const out = { page_id: D.page_id, key_sha256: D.key_sha256, placeholder: D.placeholder, exported_at: new Date().toISOString(),
                ground_truth: 'street view 2026', n_cards: D.cards.length, n_complete: D.cards.filter(c => complete(c, V[c.id])).length,
                verdicts: Object.fromEntries(D.cards.filter(c => V[c.id]).map(c => [c.id, V[c.id]])) };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], { type: 'application/json' }));
  a.download = 'count_verdicts_stlouis_sv.json'; a.click();
  $('msg').textContent = `Exported ${out.n_complete} of ${out.n_cards} complete cards.`;
}
$('cm').addEventListener('input', () => {
  const c = D.cards[i], t = $('cm').value;
  if (t.trim()) { (V[c.id] = V[c.id] || {}).comment = t; }
  else if (V[c.id]) { delete V[c.id].comment; if (!Object.keys(V[c.id]).length) delete V[c.id]; }
  save();
});
$('cm').addEventListener('keydown', (e) => { if (e.key === 'Escape') { $('cm').blur(); e.preventDefault(); } });
$('exp').onclick = exportJSON;
$('nextun').onclick = () => { i = first(); draw(); };
$('prev').onclick = () => { if (i > 0) { i--; draw(); } };
$('next').onclick = () => { if (i < D.cards.length - 1) { i++; draw(); } };
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.tagName === 'TEXTAREA') return;
  const c = D.cards[i], v = V[c.id] || {}, k = e.key.toLowerCase();
  const step2 = counted(v) && v.count !== 'cant_tell' && v.no_crosswalk_dots === undefined;
  if (step2 && /^[0-9]$/.test(k)) { pick2(+k); e.preventDefault(); return; }
  if (!step2 && K1.includes(k)) { pick1(K1.indexOf(k)); e.preventDefault(); return; }
  const k3 = C3.findIndex(x => x[2] === k);
  if (k3 >= 0) { pick3(k3); e.preventDefault(); return; }
  if (k === 'arrowright') { if (i < D.cards.length - 1) { i++; draw(); } }
  else if (k === 'arrowleft') { if (i > 0) { i--; draw(); } }
  else if (k === 'backspace') { const cm = v.comment; delete V[c.id]; if (cm) V[c.id] = { comment: cm }; save(); draw(); e.preventDefault(); }
  else if (k === 'm') { $('cm').focus(); e.preventDefault(); }
  else if (k === 'e') exportJSON();
  else if (k === 'n') { i = first(); draw(); }
});
i = first(); draw();
</script>
</body>
</html>
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('views')
    f = sub.add_parser('fetch')
    f.add_argument('--allow-network', action='store_true')
    sub.add_parser('page')
    args = ap.parse_args()
    {'views': build_views, 'page': build_page}.get(args.cmd, lambda: fetch(args.allow_network))()


if __name__ == '__main__':
    main()
