"""Blind per-intersection crosswalk count page, St. Louis (SW#6117 step 4, PLAN_v3 section 5, decision 4).

One card per intersection. Step 1: the aerial with a 25 m ring and no dots; Jon clicks how many marked
crosswalks the intersection has (0-4, 5+, can't tell). Step 2 (only after step 1 is locked): FROZEN's simulated
server clusters appear as dots and he clicks how many sit on no crosswalk (0, 1, 2, 3+). The page never shows
OSM counts, AI counts, cluster sizes or method names; those live only in cards_key.json, which the scorer reads.

Subcommands (run in order; each is deterministic and re-runnable):

    python build_count_page.py cards     # intersections + clusters -> cards_key.json (needs only local files)
    python build_count_page.py aerials --allow-network   # Esri World Imagery z20 tiles -> aerial/*.jpg
    python build_count_page.py page      # -> count_page_stlouis.html (refuses if any aerial is missing)
    python build_count_page.py page --placeholder        # structure check only; page is stamped NOT FOR RATING

`aerials` is the only network step (public Esri tiles, cached in tiles/; never klone, makelab or a PS server).
It refuses without --allow-network so that nothing is fetched by accident.

Inputs: KEEP/tracker_osm (pipe.py, objects.py, exp_honest.py, ctx_stlouis.pkl) and
KEEP/heldout/st-louis-mo/streets.geojson. FROZEN = along-street gap 2 m, absorb 3 m fixed, cap 10 m, sent with
send_anchored, clustered by the offline server rule (same code path as v3_probe/count_page_probe.py, which this
reproduces: 25 intersections, 22 arterial, 57 of 67 FROZEN clusters, 98 of 117 today clusters).

Card order: seeded shuffle (SEED below) of the intersections sorted by node key; card ids are a hash of the node.
"""
import argparse
import base64
import hashlib
import html
import json
import math
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = os.path.abspath(os.path.join(HERE, '..'))
TRACKER = os.path.join(KEEP, 'tracker_osm')
HELD = os.path.join(KEEP, 'heldout', 'st-louis-mo')

SEED = 20261209              # card order
RING_M = 25.0                # cluster-to-intersection radius (PLAN_v3 section 5)
HALF_M = 35.0                # aerial window half-width, as export_cluster_review.py
ZOOM = 20
PX = 640                     # aerial side, px (close to native z20 at this latitude: ~600 px for 70 m)
ARTERIAL = ('primary', 'secondary', 'tertiary', 'trunk')
TILE_URL = ('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/'
            'tile/{z}/{y}/{x}')  # same template as the labeler's scripts/split_figures.py
USER_AGENT = 'sidewalk-count-page/1.0'
KEY = os.path.join(HERE, 'cards_key.json')
AERIAL_DIR = os.path.join(HERE, 'aerial')
TILE_DIR = os.path.join(HERE, 'tiles')
PAGE = os.path.join(HERE, 'count_page_stlouis.html')
PAGE_ID = 'count_page_stlouis_6117_step4'


# --------------------------------------------------------------------------- geometry

def world_px(lat, lng, zoom=ZOOM):
    n = 2 ** zoom * 256
    return ((lng + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def metres_per_world_px(lat, zoom=ZOOM):
    return 156543.03392804097 * math.cos(math.radians(lat)) / 2 ** zoom


def window(lat, lng):
    """Integer world-px square of +-HALF_M around (lat, lng)."""
    cx, cy = world_px(lat, lng)
    h = HALF_M / metres_per_world_px(lat)
    return {'x0': int(math.floor(cx - h)), 'y0': int(math.floor(cy - h)),
            'x1': int(math.ceil(cx + h)), 'y1': int(math.ceil(cy + h))}


def to_img(lat, lng, win):
    x, y = world_px(lat, lng)
    return (round((x - win['x0']) / (win['x1'] - win['x0']) * PX, 1),
            round((y - win['y0']) / (win['y1'] - win['y0']) * PX, 1))


# --------------------------------------------------------------------------- cards

def build_cards():
    import numpy as np
    import pandas as pd
    from scipy.spatial import cKDTree
    sys.path.insert(0, TRACKER)
    import pipe as P
    import objects as O
    import rva_common as R
    from exp_honest import absorb_fixed
    c = P.c
    P.CITIES['stlouis'] = dict(results=os.path.join(HELD, 'results.jsonl'), gate=os.path.join(HELD, 'crosswalk_gate.json'),
                               pull=HELD, osm='pull')
    ctx = P.City('stlouis')
    gj = json.load(open(os.path.join(HELD, 'streets.geojson'), encoding='utf-8'))
    ends = defaultdict(list)
    for f in gj['features']:
        g = f.get('geometry')
        if not g or g['type'] != 'LineString':
            continue
        for lng, lat in (g['coordinates'][0][:2], g['coordinates'][-1][:2]):
            ends[(round(lat, 6), round(lng, 6))].append(f['properties'].get('way_type'))
    nodes = sorted((k, v) for k, v in ends.items() if len(v) >= 3)
    N = np.array([ctx.fr.xy(k[0], k[1]) for k, _ in nodes], float)
    G = ctx.G.copy().reset_index(drop=True)
    G['mx'], G['my'] = ctx.fr.xy(G.ps_lat.to_numpy(), G.ps_lng.to_numpy())
    ctx.G = G
    lab, edge, s, off = O.along_street(G, ctx.sidx, gap_m=2.0)
    obj = O.cap_extent(G, absorb_fixed(G, lab, edge, s, off, 3.0), s, 10.0)
    S, _drop = P.send_anchored(ctx, obj)
    S = S.reset_index(drop=True)

    def clusters(lat, lng, part):
        D = pd.DataFrame({'lat': np.asarray(lat), 'lng': np.asarray(lng), 'c': part})
        x, y = ctx.fr.xy(D.lat.to_numpy(), D.lng.to_numpy())
        D['x'], D['y'] = x, y
        g = D.groupby('c')
        return g[['x', 'y', 'lat', 'lng']].mean().assign(n=g.size())

    CF = clusters(S.plat, S.plng, np.asarray(c.run_partition(R.as_labels(S, 'plat', 'plng'))))
    CT = clusters(G.ps_lat, G.ps_lng, np.asarray(c.run_partition(R.as_labels(G, 'ps_lat', 'ps_lng'))))
    tree = cKDTree(N)
    dF, iF = tree.query(CF[['x', 'y']].to_numpy())
    dT, iT = tree.query(CT[['x', 'y']].to_numpy())
    # OSM 6/4 units (camera-filtered, as scored) assigned to their nearest intersection within RING_M;
    # compared with Jon's count afterwards only, never shown.
    um = np.array([np.mean(np.vstack([[(a + b) / 2, (e + f) / 2] for a, e, b, f in segs]), axis=0) for _k, segs in ctx.U6])
    dU, iU = tree.query(um)
    cards = []
    for i, (key, wts) in enumerate(nodes):
        fz = CF[(iF == i) & (dF <= RING_M)].sort_values(['lat', 'lng'])
        nt = int(((iT == i) & (dT <= RING_M)).sum())
        if len(fz) == 0 and nt == 0:
            continue
        cid = 'x' + hashlib.sha1(f'{key[0]:.6f},{key[1]:.6f}'.encode()).hexdigest()[:8]
        win = window(*key)
        cards.append({
            'card_id': cid, 'lat': key[0], 'lng': key[1],
            'way_types': sorted(str(w) for w in wts), 'arterial': any(w in ARTERIAL for w in wts),
            'n_frozen': int(len(fz)), 'n_today': nt,
            'frozen_clusters': [{'lat': round(float(r.lat), 7), 'lng': round(float(r.lng), 7), 'n_labels': int(r.n),
                                 'dist_m': round(float(math.hypot(r.x - N[i][0], r.y - N[i][1])), 2)}
                                for r in fz.itertuples()],
            'osm_units_within_ring': [ctx.U6[j][0] for j in np.where((iU == i) & (dU <= RING_M))[0]],
            'window_world_px': win, 'zoom': ZOOM, 'px': PX,
            'ring_px': round(RING_M / metres_per_world_px(key[0]) / (win['x1'] - win['x0']) * PX, 1),
        })
    random.Random(SEED).shuffle(cards)
    for k, cd in enumerate(cards):
        cd['order'] = k + 1
        cd['dots_px'] = [list(to_img(f['lat'], f['lng'], cd['window_world_px'])) for f in cd['frozen_clusters']]
    key = {
        'page_id': PAGE_ID, 'city': 'st-louis-mo', 'seed': SEED, 'ring_m': RING_M, 'half_m': HALF_M,
        'frozen_config': 'single gap2 +absorb3 fixed cap10 (heldout/FROZEN.md), send_anchored, offline server rule',
        'aerial': {'source': 'Esri World Imagery', 'url_template': TILE_URL, 'zoom': ZOOM, 'px': PX},
        'totals': {'cards': len(cards), 'arterial': sum(cd['arterial'] for cd in cards),
                   'frozen_clusters': int(len(CF)), 'frozen_clusters_on_cards': sum(cd['n_frozen'] for cd in cards),
                   'today_clusters': int(len(CT)), 'today_clusters_on_cards': sum(cd['n_today'] for cd in cards)},
        'cards': cards,
    }
    with open(KEY, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(key, fh, indent=1, sort_keys=True)
        fh.write('\n')
    print(f"cards_key.json: {key['totals']}  sha256 {sha256(KEY)[:16]}")


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


# --------------------------------------------------------------------------- aerials

def build_aerials(allow_network):
    from PIL import Image
    key = json.load(open(KEY, encoding='utf-8'))
    os.makedirs(AERIAL_DIR, exist_ok=True)
    need = []
    for cd in key['cards']:
        w = cd['window_world_px']
        for tx in range(w['x0'] // 256, (w['x1'] - 1) // 256 + 1):
            for ty in range(w['y0'] // 256, (w['y1'] - 1) // 256 + 1):
                p = os.path.join(TILE_DIR, f'{ZOOM}_{tx}_{ty}.jpg')
                if not os.path.exists(p):
                    need.append((tx, ty, p))
    need = sorted(set(need))
    if need and not allow_network:
        sys.exit(f'{len(need)} Esri tiles are not cached in {TILE_DIR}; re-run with --allow-network to fetch them '
                 f'(public Esri World Imagery, z{ZOOM}; ~{len(need) * 25 // 1024 + 1} MB).')
    if need:
        import requests
        os.makedirs(TILE_DIR, exist_ok=True)
        for tx, ty, p in need:
            r = requests.get(TILE_URL.format(z=ZOOM, x=tx, y=ty), timeout=30, headers={'User-Agent': USER_AGENT})
            r.raise_for_status()
            if not r.headers.get('Content-Type', '').startswith('image/'):
                raise RuntimeError(f'tile {tx},{ty}: not an image')
            open(p, 'wb').write(r.content)
        print(f'fetched {len(need)} tiles')
    for cd in key['cards']:
        w = cd['window_world_px']
        tx0, ty0, tx1, ty1 = w['x0'] // 256, w['y0'] // 256, (w['x1'] - 1) // 256, (w['y1'] - 1) // 256
        mosaic = Image.new('RGB', ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                with Image.open(os.path.join(TILE_DIR, f'{ZOOM}_{tx}_{ty}.jpg')) as t:
                    mosaic.paste(t.convert('RGB'), ((tx - tx0) * 256, (ty - ty0) * 256))
        crop = mosaic.crop((w['x0'] - tx0 * 256, w['y0'] - ty0 * 256, w['x1'] - tx0 * 256, w['y1'] - ty0 * 256))
        crop.resize((PX, PX), Image.LANCZOS).save(os.path.join(AERIAL_DIR, f"{cd['card_id']}.jpg"), 'JPEG', quality=88)
    print(f"aerials: {len(key['cards'])} in {AERIAL_DIR}")


# --------------------------------------------------------------------------- page

def build_page(placeholder):
    key = json.load(open(KEY, encoding='utf-8'))
    key_sha = sha256(KEY)
    missing = [cd['card_id'] for cd in key['cards'] if not os.path.exists(os.path.join(AERIAL_DIR, cd['card_id'] + '.jpg'))]
    if missing and not placeholder:
        sys.exit(f'{len(missing)} of {len(key["cards"])} aerials missing (run `aerials` first): {missing[:5]}...')
    cards = []
    for cd in sorted(key['cards'], key=lambda d: d['order']):
        p = os.path.join(AERIAL_DIR, cd['card_id'] + '.jpg')
        img = None if placeholder else 'data:image/jpeg;base64,' + base64.b64encode(open(p, 'rb').read()).decode()
        # Only what the page draws: no counts, no method, no OSM. Dots are revealed after step 1 is locked.
        cards.append({'id': cd['card_id'], 'img': img, 'ring': cd['ring_px'], 'dots': cd['dots_px']})
    data = {'page_id': PAGE_ID, 'key_sha256': key_sha, 'px': PX, 'placeholder': bool(placeholder), 'cards': cards}
    out = TEMPLATE.replace('__DATA__', json.dumps(data, separators=(',', ':'), sort_keys=True))
    out = out.replace('__BANNER__', '<div class="ph" role="alert">PLACEHOLDER BUILD: aerials not fetched. '
                      'NOT FOR RATING.</div>' if placeholder else '')
    out = out.replace('__TITLE__', html.escape('Crosswalk count, St. Louis (25 intersections)'))
    with open(PAGE, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(out)
    print(f'{PAGE}: {len(cards)} cards, {os.path.getsize(PAGE) / 1e6:.2f} MB, placeholder={placeholder}, '
          f'key {key_sha[:16]}')


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  body { font: 16px/1.4 system-ui, sans-serif; margin: 0; background: #1b1b1b; color: #eee; }
  main { display: flex; gap: 20px; padding: 14px; align-items: flex-start; }
  .ph { background: #b00020; color: #fff; padding: 8px 14px; font-weight: 700; }
  #stage { position: relative; width: min(86vh, 62vw); aspect-ratio: 1; background: #444; flex: none; }
  #stage img, #stage svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  #noimg { position: absolute; inset: 0; display: grid; place-items: center; color: #bbb; font-size: 22px; }
  #noimg[hidden] { display: none; }  /* display:grid above would otherwise override the hidden attribute */
  aside { max-width: 380px; }
  h1 { font-size: 18px; margin: 0 0 6px; }
  .q { font-size: 20px; font-weight: 600; margin: 14px 0 8px; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; }
  button { font: inherit; font-size: 18px; min-width: 54px; padding: 10px 12px; border-radius: 6px; border: 2px solid #888;
           background: #2c2c2c; color: #fff; cursor: pointer; }
  button:focus-visible { outline: 3px solid #ffd54f; outline-offset: 2px; }
  button.sel { background: #1565c0; border-color: #90caf9; }
  button:disabled { opacity: .35; cursor: default; }
  .done { color: #a5d6a7; }
  .muted { color: #aaa; font-size: 14px; }
  kbd { background: #333; border: 1px solid #666; border-radius: 3px; padding: 0 4px; font-size: 13px; }
  #prog { height: 6px; background: #333; margin-top: 10px; }
  #prog > div { height: 100%; background: #43a047; width: 0; }
  textarea { font: inherit; width: 100%; box-sizing: border-box; background: #2c2c2c; color: #fff; border: 2px solid #888;
             border-radius: 6px; padding: 8px; resize: vertical; }
  textarea:focus-visible { outline: 3px solid #ffd54f; outline-offset: 2px; }
</style>
</head>
<body>
__BANNER__
<main>
  <div id="stage" aria-label="Aerial view of the intersection, north up, with a 25 metre ring">
    <img id="img" alt="Aerial view, north up; the ring has a 25 m radius around the intersection">
    <div id="noimg" hidden>aerial not fetched</div>
    <svg id="ov" viewBox="0 0 640 640" aria-hidden="true"></svg>
  </div>
  <aside>
    <h1>Card <span id="pos"></span> of <span id="tot"></span> <span id="st" class="done"></span></h1>
    <div id="prog"><div></div></div>
    <div class="q" id="q1">How many marked crosswalks at this intersection?</div>
    <div class="row" id="b1" role="group" aria-labelledby="q1"></div>
    <div id="s2" hidden>
      <div class="q" id="q2">How many dots sit on no crosswalk?</div>
      <div class="row" id="b2" role="group" aria-labelledby="q2"></div>
    </div>
    <label class="q" for="cm" style="display:block">Comment (optional)</label>
    <textarea id="cm" rows="3" placeholder="Anything worth noting about this card"></textarea>
    <p class="muted">Keys: <kbd>0</kbd>-<kbd>5</kbd> (5 = 5+), <kbd>C</kbd> can't tell; then <kbd>0</kbd>-<kbd>3</kbd> (3 = 3+).
      <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> move, <kbd>Backspace</kbd> redo card (keeps the comment).
      <kbd>M</kbd> write a comment, <kbd>Esc</kbd> leave it. Saved in this browser as you go.</p>
    <div class="row">
      <button id="exp" type="button">Export verdicts (<kbd>E</kbd>)</button>
      <button id="nextun" type="button">Next unrated (<kbd>N</kbd>)</button>
    </div>
    <p class="muted" id="msg" aria-live="polite"></p>
    <nav class="row" aria-label="Card navigation" style="margin-top:14px">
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
const C2 = ['0', '1', '2', '3+'];
const $ = (id) => document.getElementById(id);
const save = () => localStorage.setItem(LS, JSON.stringify(V));
const complete = (v) => v && v.count !== undefined && (v.count === 'cant_tell' || v.no_crosswalk_dots !== undefined);
function first() { const k = D.cards.findIndex(c => !complete(V[c.id])); return k < 0 ? 0 : k; }
function mk(row, labels, onpick, sel, disabledFrom) {
  row.innerHTML = '';
  labels.forEach((t, k) => {
    const b = document.createElement('button'); b.type = 'button'; b.textContent = t;
    if (sel === k) b.classList.add('sel');
    if (disabledFrom !== undefined && k > disabledFrom) b.disabled = true;
    b.onclick = () => onpick(k); row.appendChild(b);
  });
}
function draw() {
  const c = D.cards[i], v = V[c.id] || {};
  $('pos').textContent = i + 1; $('tot').textContent = D.cards.length;
  $('st').textContent = complete(v) ? 'done' : '';
  const nd = D.cards.filter(x => complete(V[x.id])).length;
  $('prog').firstElementChild.style.width = (100 * nd / D.cards.length) + '%';
  if (c.img) { $('img').src = c.img; $('img').hidden = false; $('noimg').hidden = true; }
  else { $('img').hidden = true; $('noimg').hidden = false; }
  const locked = v.count !== undefined && v.count !== 'cant_tell';
  const ns = 'http://www.w3.org/2000/svg';
  let s = `<circle cx="320" cy="320" r="${c.ring}" fill="none" stroke="#ffeb3b" stroke-width="2.5" stroke-dasharray="10 6"/>` +
          `<path d="M314 320h12M320 314v12" stroke="#ffeb3b" stroke-width="2"/>`;
  if (locked) for (const [x, y] of c.dots)
    s += `<circle cx="${x}" cy="${y}" r="9" fill="#e91e63" fill-opacity=".55" stroke="#fff" stroke-width="2.5"/>`;
  $('ov').innerHTML = s;
  const sel1 = v.count === undefined ? undefined : (v.count === 'cant_tell' ? 6 : C1.indexOf(v.count));
  mk($('b1'), C1, pick1, sel1);
  $('s2').hidden = !locked;
  if (locked) mk($('b2'), C2, pick2, v.no_crosswalk_dots === undefined ? undefined : C2.indexOf(v.no_crosswalk_dots),
                 Math.min(3, c.dots.length));
  $('cm').value = v.comment || '';
  $('prev').disabled = i === 0; $('next').disabled = i === D.cards.length - 1;
  shownAt = Date.now();
}
function advance() { if (i < D.cards.length - 1) { i++; draw(); } else { draw(); $('msg').textContent = 'Last card. Export when all are done.'; } }
function pick1(k) {
  const c = D.cards[i]; const v = V[c.id] = V[c.id] || {};
  v.count = k === 6 ? 'cant_tell' : C1[k]; delete v.no_crosswalk_dots; v.t_count_ms = Date.now() - shownAt; v.at = new Date().toISOString();
  if (k !== 6 && c.dots.length === 0) v.no_crosswalk_dots = '0';
  save();
  if (complete(v)) advance(); else { draw(); }
}
function pick2(k) {
  const c = D.cards[i]; const v = V[c.id]; if (!v || v.count === undefined || v.count === 'cant_tell') return;
  if (k > c.dots.length) return;
  v.no_crosswalk_dots = C2[k]; v.t_dots_ms = Date.now() - shownAt; v.at = new Date().toISOString(); save(); advance();
}
function exportJSON() {
  const out = { page_id: D.page_id, key_sha256: D.key_sha256, placeholder: D.placeholder, exported_at: new Date().toISOString(),
                n_cards: D.cards.length, n_complete: D.cards.filter(c => complete(V[c.id])).length,
                verdicts: Object.fromEntries(D.cards.filter(c => V[c.id]).map(c => [c.id, V[c.id]])) };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], { type: 'application/json' }));
  a.download = 'count_verdicts_stlouis.json'; a.click();
  $('msg').textContent = `Exported ${out.n_complete} of ${out.n_cards} complete cards.`;
}
// Comments are stored on the card's verdict as `comment`; the scorer ignores them for the bar and lists them.
$('cm').addEventListener('input', () => {
  const c = D.cards[i], t = $('cm').value;
  if (t.trim()) { (V[c.id] = V[c.id] || {}).comment = t; }
  else if (V[c.id]) { delete V[c.id].comment; if (!Object.keys(V[c.id]).length) delete V[c.id]; }
  save();
});
$('cm').addEventListener('keydown', (e) => { if (e.key === 'Escape') { $('cm').blur(); e.preventDefault(); } });
$('exp').onclick = exportJSON;
$('prev').onclick = () => { if (i > 0) { i--; draw(); } };
$('next').onclick = () => { if (i < D.cards.length - 1) { i++; draw(); } };
$('nextun').onclick = () => { i = first(); draw(); };
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.tagName === 'TEXTAREA') return;  // typing a comment never rates or moves
  const c = D.cards[i], v = V[c.id] || {}, k = e.key.toLowerCase();
  const step2 = v.count !== undefined && v.count !== 'cant_tell' && v.no_crosswalk_dots === undefined;
  if (step2 && /^[0-3]$/.test(k)) { pick2(+k); e.preventDefault(); return; }
  if (!step2 && K1.includes(k)) { pick1(K1.indexOf(k)); e.preventDefault(); return; }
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
    sub.add_parser('cards')
    a = sub.add_parser('aerials')
    a.add_argument('--allow-network', action='store_true')
    p = sub.add_parser('page')
    p.add_argument('--placeholder', action='store_true', help='build without aerials (structure check; NOT FOR RATING)')
    args = ap.parse_args()
    if args.cmd == 'cards':
        build_cards()
    elif args.cmd == 'aerials':
        build_aerials(args.allow_network)
    else:
        build_page(args.placeholder)


if __name__ == '__main__':
    main()
