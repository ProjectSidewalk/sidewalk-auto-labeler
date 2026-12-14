"""A blind review sheet: is there a sidewalk on this side? Laurens dev views only (#220).

Context: on Laurens dev streets 18, 30 and 82 (plus 46 and 67), both sides count as "present"
(no expert NoSidewalk label), yet several Mapillary views score at or below the Seattle tau
(docs/nosidewalk-phase0/rig_check/). Either the segmenter misses there, or these sides have no
sidewalk and were not labelled. That second case is the "should a sidewalk be here" question.
This sheet lets Jon say which, in a few minutes.

The page shows, for each view, a crop of the Mapillary equirect looking at the labelled side, at
ground level. Order is shuffled. No score, truth or street id is shown until after export.
Controls: a seeded sample of dev present-face views from other streets, mixed in.

Usage:
    python scripts/nosidewalk_review_sheet.py fetch   # Graph API + crops -> review_sheet/img/ (gitignored)
    python scripts/nosidewalk_review_sheet.py page    # -> review_sheet/index.html (crops embedded; panoramas from pano/)

The page follows the other review sheets' conventions (corner_gallery_page.py): radio verdicts in a
fieldset, a note per card, review notes, browser storage, Export JSON. Image adjustments are Project
Sidewalk's own module, vendored unchanged in scripts/vendor/PanoImageAdjustments.js (SidewalkWebpage
develop 3d9d1c4), so Shadows / Brightness / Contrast behave exactly as in Explore and Validate. The
look-around viewer is Pannellum 2.5.7, the version SidewalkWebpage pins.

Needs MAPILLARY_ACCESS_TOKEN in the environment or in the main checkout's .env. The token is never printed.
"""
import base64
import csv
import hashlib
import html
import io
import json
import math
import os
import random
import sys
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/nosidewalk-phase0/review_sheet'
RIG = ROOT / 'docs/nosidewalk-phase0/rig_check/rig_check_views.csv'
VIEWS = ROOT / 'docs/data/nosidewalk_laurens/views_mly.csv'
FOCUS_STREETS = {'18', '30', '82', '46', '67'}
N_CONTROL = 14
SEED = 20261211
HALF_FOV_DEG = 50          # horizontal half-width of the crop
DIP_DEG = (-5, 45)         # rows from 5 deg above the horizon to 45 deg below (band is 9.5-40 deg)
RESULTS = Path('D:/Git/sidewalk-auto-labeler/runs/laurens/results.raw.jsonl')  # the Laurens run (main checkout)
UA = {'User-Agent': 'sidewalk-auto-labeler-review-sheet/1.0'}


def token():
    """MAPILLARY_ACCESS_TOKEN from the environment, else from the main checkout's .env."""
    t = os.environ.get('MAPILLARY_ACCESS_TOKEN')
    if t:
        return t
    for env in (ROOT / '.env', Path('D:/Git/sidewalk-auto-labeler/.env')):
        if env.exists():
            for line in env.read_text(encoding='utf-8').splitlines():
                if line.startswith('MAPILLARY_ACCESS_TOKEN='):
                    return line.split('=', 1)[1].strip().strip('"\'')
    sys.exit('MAPILLARY_ACCESS_TOKEN not set')


def selection():
    """Focus-street views (all) + a seeded control sample of other dev present-face views."""
    rows = list(csv.DictReader(open(RIG, encoding='utf-8')))
    focus = [r for r in rows if r['face_uid'].split(':')[1] in FOCUS_STREETS]
    rest = [r for r in rows if r['face_uid'].split(':')[1] not in FOCUS_STREETS]
    rng = random.Random(SEED)
    control = rng.sample(rest, min(N_CONTROL, len(rest)))
    for r in focus:
        r['group'] = 'focus'
    for r in control:
        r['group'] = 'control'
    sel = focus + control
    rng.shuffle(sel)
    for i, r in enumerate(sel, 1):
        r['card'] = i
    return sel


def crop(img, compass_deg, view_heading_deg):
    """Crop the equirect around view_heading at ground level. The centre column is the compass bearing."""
    w, h = img.size
    cx = (w / 2 + (view_heading_deg - compass_deg) / 360 * w) % w
    half = HALF_FOV_DEG / 360 * w
    wide = Image.new('RGB', (w * 2, h))
    wide.paste(img, (0, 0))
    wide.paste(img, (w, 0))
    left = cx - half if cx - half >= 0 else cx - half + w
    top = h / 2 + DIP_DEG[0] / 180 * h
    bottom = h / 2 + DIP_DEG[1] / 180 * h
    return wide.crop((int(left), int(top), int(left + 2 * half), int(bottom)))


def fetch():
    sel = selection()
    views = {r['view_id']: r for r in csv.DictReader(open(VIEWS, encoding='utf-8'))}
    (OUT / 'img').mkdir(parents=True, exist_ok=True)
    (OUT / 'pano').mkdir(parents=True, exist_ok=True)
    (OUT / '.gitignore').write_text('img/\npano/\nindex.html\n', encoding='utf-8')
    tok = token()
    for r in sel:
        v = views[r['view_id']]
        dst = OUT / 'img' / f"{r['view_id']}.jpg"
        pano_js = OUT / 'pano' / f"{v['pano_id']}.js"
        if dst.exists() and pano_js.exists():
            continue
        meta = requests.get(f"https://graph.mapillary.com/{v['pano_id']}",
                            params={'fields': 'thumb_2048_url', 'access_token': tok},
                            headers=UA, timeout=60)
        meta.raise_for_status()
        raw = requests.get(meta.json()['thumb_2048_url'], headers=UA, timeout=120).content
        img = Image.open(io.BytesIO(raw)).convert('RGB')
        # view_heading_deg is RELATIVE to the pano's centre column (nosidewalk_zeroshot.render_views),
        # i.e. face_bearing - pano_heading; pass compass 0 so it is used as an offset from the centre.
        crop(img, 0.0, float(v['view_heading_deg'])).save(dst, quality=88)
        # The look-around viewer loads the full equirect through a <script> tag: a page opened from
        # file:// cannot hand a file:// image to WebGL (tainted canvas), but a data: URI is same-origin.
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=90)
        pano_js.write_text('window.PANO = window.PANO || {}; window.PANO[%s] = "data:image/jpeg;base64,%s";\n'
                           % (json.dumps(v['pano_id']), base64.b64encode(buf.getvalue()).decode('ascii')),
                           encoding='ascii')
        print('ok', r['card'], r['view_id'])
    with open(OUT / 'selection.csv', 'w', encoding='utf-8', newline='') as f:
        cols = ['card', 'group', 'view_id', 'face_uid', 'pano_id', 'sequence', 'share', 'low']
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(sorted(sel, key=lambda r: int(r['card'])))


def b64(view_id):
    """The crop as base64, so the grid works with the pano/ folder absent."""
    return base64.b64encode((OUT / 'img' / f'{view_id}.jpg').read_bytes()).decode('ascii')


def placeholder_pose_panos(pano_ids):
    """Panos whose Mapillary computed_rotation is EXACTLY level: a placeholder from a failed
    reconstruction, not a measurement. Laurens 625051887284481 and 812899098230806 carry it and are
    tilted steeply in the image. 15 of the 762 Laurens study panos.

    Tested on the horizontal part of the camera's down axis, not on opensfm_pose's tilt_deg: that
    is acos(up), which cannot resolve below about 1.2e-6 deg, so float rounding pushed some
    exactly-level poses above a 1e-6 threshold (PR 224 review 1, B1)."""
    sys.path.insert(0, str(ROOT))
    import geo
    out = set()
    for line in open(RESULTS, encoding='utf-8'):
        p = json.loads(line)['pano']
        if p['panorama_id'] in pano_ids:
            rv = (p.get('source_metadata') or {}).get('computed_rotation')
            if rv and geo.mapillary_pose_status(rv) == geo.POSE_OK and math.hypot(*geo.rotation_matrix(rv)[1][:2]) < math.radians(1e-6):
                out.add(p['panorama_id'])
    return out


def page():
    """Write index.html from page_template.html: PS's own image adjustments, Pannellum look-around,
    per-card notes, hide-answered. Card data are embedded; panoramas load from pano/ on demand."""
    sel = list(csv.DictReader(open(OUT / 'selection.csv', encoding='utf-8')))
    views = {r['view_id']: r for r in csv.DictReader(open(VIEWS, encoding='utf-8'))}
    placeholder = placeholder_pose_panos({r['pano_id'] for r in sel})
    cards = []
    for r in sel:
        vh = float(views[r['view_id']]['view_heading_deg'])
        cards.append({'card': int(r['card']), 'pano_id': r['pano_id'],
                      'yaw': round((vh + 180) % 360 - 180, 2), 'crop': b64(r['view_id']),
                      'placeholder_pose': r['pano_id'] in placeholder})
    items = json.dumps([c['card'] for c in cards])
    adj = (ROOT / 'scripts/vendor/PanoImageAdjustments.js').read_text(encoding='utf-8')
    adj = adj.replace('export class PanoImageAdjustments', 'class PanoImageAdjustments')
    tpl = (ROOT / 'scripts/nosidewalk_review_sheet_page.html').read_text(encoding='utf-8')
    doc = (tpl.replace('/*__CARDS__*/[]', json.dumps(cards))
              .replace('__ITEMS_SHA__', hashlib.sha256(items.encode()).hexdigest()[:16])
              .replace('/*__PS_ADJUSTMENTS__*/', adj)
              .replace('__N__', str(len(cards))))
    (OUT / 'index.html').write_text(doc, encoding='utf-8', newline='\n')
    print(OUT / 'index.html')


if __name__ == '__main__':
    {'fetch': fetch, 'page': page}[sys.argv[1]]()
