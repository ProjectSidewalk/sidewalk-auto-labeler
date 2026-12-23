"""Jon's 14-panorama export on the live page, then the offline files copied over it, network off, refresh."""
import shutil, glob
from lib import *
eng = sys.argv[1]; src = glob.glob(str(D.parent / 'exports/*131324Z.json'))[0]
T = D / f'offswap_{eng}'; shutil.rmtree(T, ignore_errors=True); shutil.copytree(D / 'prototype_before_offline_20261223', T)
with sync_playwright() as pw:
    b = launch(pw, eng); e = []; web = []
    c = b.new_context(viewport={'width': 1440, 'height': 900}, accept_downloads=True)
    c.on('request', lambda r: web.append(r.url) if r.url.startswith('http') else None)
    p = page(b, e, ctx=c, url=(T / 'index.html').as_uri())
    p.click('#b-count'); p.set_input_files('#f-import', src); time.sleep(.8); ready(p); p.keyboard.press('Escape')
    snap = lambda: {k: (v['done'], v['shapes'], v.get('draft')) for k, v in st(p)['panos'].items()}
    a = snap(); before = len(web)
    shutil.copytree(D / 'offline_next', T, dirs_exist_ok=True)
    c.set_offline(True); p.reload(); ready(p); z = snap()
    todo = [i for i in p.evaluate("SHAPEGT_SHEET.panos.map(q=>q.id)") if not z.get(i, (0,))[0]]
    for i in range(20): p.keyboard.press('d'); time.sleep(.2); ready(p)
    ok = {k: v for k, v in snap().items() if k in a} == a
    print(eng, 'PASS' if a == z and ok and len(web) == before and not e and len(todo) == 6 else 'FAIL', '| done', sum(v[0] for v in z.values()), 'shapes', sum(len(v[1]) for v in z.values()),
          '| left', len(todo), '| web requests before update', before, 'after', len(web) - before, '|', e)
    b.close()
shutil.rmtree(T)
