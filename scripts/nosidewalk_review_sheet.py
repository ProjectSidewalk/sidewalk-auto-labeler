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
    python scripts/nosidewalk_review_sheet.py page    # -> review_sheet/index.html (self-contained; images embedded)

Needs MAPILLARY_ACCESS_TOKEN in the environment or in the main checkout's .env. The token is never printed.
"""
import csv
import html
import io
import json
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
    (OUT / '.gitignore').write_text('img/\n', encoding='utf-8')
    tok = token()
    for r in sel:
        dst = OUT / 'img' / f"{r['view_id']}.jpg"
        if dst.exists():
            continue
        v = views[r['view_id']]
        meta = requests.get(f"https://graph.mapillary.com/{v['pano_id']}",
                            params={'fields': 'thumb_2048_url', 'access_token': tok},
                            headers=UA, timeout=60)
        meta.raise_for_status()
        m = meta.json()
        img = Image.open(io.BytesIO(requests.get(m['thumb_2048_url'], headers=UA, timeout=120).content)).convert('RGB')
        # view_heading_deg is RELATIVE to the pano's centre column (nosidewalk_zeroshot.render_views),
        # i.e. face_bearing - pano_heading; pass compass 0 so it is used as an offset from the centre.
        crop(img, 0.0, float(v['view_heading_deg'])).save(dst, quality=88)
        print('ok', r['card'], r['view_id'])
    with open(OUT / 'selection.csv', 'w', encoding='utf-8', newline='') as f:
        cols = ['card', 'group', 'view_id', 'face_uid', 'pano_id', 'sequence', 'share', 'low']
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(sorted(sel, key=lambda r: int(r['card'])))


def b64(view_id):
    """The crop as base64, so the page is one self-contained file (it can be sent to a phone)."""
    import base64
    return base64.b64encode((OUT / 'img' / f'{view_id}.jpg').read_bytes()).decode('ascii')


def page():
    sel = list(csv.DictReader(open(OUT / 'selection.csv', encoding='utf-8')))
    cards = []
    for r in sel:
        c = r['card']
        cards.append(f'''<figure class="card" id="c{c}">
  <img src="data:image/jpeg;base64,{b64(r['view_id'])}" alt="Card {c}: street-level view of one side of a Laurens street, ground band">
  <figcaption>
    <span class="num">#{c}</span>
    <fieldset><legend class="sr">Card {c}: is there a sidewalk on this side?</legend>
      <label><input type="radio" name="v{c}" value="sidewalk"> sidewalk</label>
      <label><input type="radio" name="v{c}" value="partial"> partial</label>
      <label><input type="radio" name="v{c}" value="none"> none</label>
      <label><input type="radio" name="v{c}" value="cant_tell"> can't tell</label>
    </fieldset>
  </figcaption>
</figure>''')
    doc = f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Laurens: is there a sidewalk on this side? (blind sheet, #220)</title>
  <style>
    body {{ font: 15px/1.4 system-ui, sans-serif; margin: 1.5rem; color: #1a1a1a; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 1rem; }}
    .card {{ margin: 0; border: 1px solid #ccc; border-radius: 6px; padding: .5rem; }}
    .card img {{ width: 100%; display: block; }}
    .card.done {{ border-color: #2a7; background: #f3fbf6; }}
    fieldset {{ border: 0; padding: 0; margin: .4rem 0 0; display: flex; gap: .8rem; flex-wrap: wrap; }}
    .num {{ font-weight: 600; }}
    .sr {{ position: absolute; left: -9999px; }}
    button {{ font-size: 1rem; padding: .4rem 1rem; }}
  </style>
</head>
<body>
  <h1>Is there a sidewalk on this side of the street?</h1>
  <p>Each card shows the ground beside one side of a Laurens street, as seen from the camera. Pick one answer per card.
  "Partial" means a sidewalk covers only part of what you see. No scores or street names are shown. Answers save in this
  browser as you go. When done, press Export and save the JSON into <code>docs/nosidewalk-phase0/review_sheet/</code>.</p>
  <p><span id="count">0</span> of {len(sel)} answered. <button id="export" type="button">Export JSON</button></p>
  <div class="grid">
{chr(10).join(cards)}
  </div>
<script>
const KEY = 'ns220-review-sheet';
const saved = JSON.parse(localStorage.getItem(KEY) || '{{}}');
function refresh() {{
  let n = 0;
  document.querySelectorAll('.card').forEach(card => {{
    const c = card.id.slice(1);
    const on = card.querySelector('input:checked');
    card.classList.toggle('done', !!on);
    if (on) n++;
  }});
  document.getElementById('count').textContent = n;
}}
document.querySelectorAll('input[type=radio]').forEach(inp => {{
  const c = inp.name.slice(1);
  if (saved[c] === inp.value) inp.checked = true;
  inp.addEventListener('change', () => {{ saved[c] = inp.value; localStorage.setItem(KEY, JSON.stringify(saved)); refresh(); }});
}});
document.getElementById('export').addEventListener('click', () => {{
  const blob = new Blob([JSON.stringify({{exported_at: new Date().toISOString(), verdicts: saved}}, null, 1)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'review_sheet_verdicts.json'; a.click();
}});
refresh();
</script>
</body>
</html>
'''
    (OUT / 'index.html').write_text(doc, encoding='utf-8', newline='\n')
    print(OUT / 'index.html')


if __name__ == '__main__':
    {'fetch': fetch, 'page': page}[sys.argv[1]]()
