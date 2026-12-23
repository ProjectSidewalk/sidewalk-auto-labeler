"""Other shapes from config (?demo=1): open polyline, polygon with a choice, point; narrow window; reduced motion."""
import sys, time
from lib import *
eng = sys.argv[1]
with sync_playwright() as pw:
    b = launch(pw, eng); errs = []
    ctx = b.new_context(viewport={'width': 1100, 'height': 700}, reduced_motion='reduce', accept_downloads=True)
    p = page(b, errs, ctx=ctx, url=URL + '?demo=1')
    n = p.evaluate("document.querySelectorAll('#type-buttons button').length"); print('type buttons', n)
    look(p, -25, 0, 100)
    p.keyboard.press('k')
    for q in [(0.40, 0.60), (0.47, 0.62), (0.55, 0.60)]: click_xy(p, *q)
    s = scr(p, 0.60, 0.62); p.mouse.dblclick(s[0], s[1]); time.sleep(.2)
    g = shapes(p); print('polyline', g[0]['type'], len(g[0]['vertices']), p.is_visible('#menu'))
    p.keyboard.press('s')
    for q in [(0.45, 0.66), (0.50, 0.66), (0.50, 0.70)]: click_xy(p, *q)
    click_xy(p, 0.45, 0.66); time.sleep(.2); p.click('#menu .pill >> text=medium')
    p.keyboard.press('p'); click_xy(p, 0.58, 0.56); time.sleep(.2)
    g = shapes(p); print('shapes', [(x['type'], len(x['vertices']), x['values']) for x in g])
    ex = p.evaluate("shapegt.export()"); e = ex['panos'][cur(p)]
    print('export polygons', len(e['polygons']), 'other', [(x['label_type'], x['geometry']) for x in e['other_shapes']])
    p.keyboard.press('Escape'); p.screenshot(path=str(SHOTS / f'_demo_{eng}.png'))
    p.click('#ov-toggle'); time.sleep(.1); print('reduced motion: overview transition', p.evaluate("getComputedStyle(document.getElementById('ov')).transitionDuration"))
    print(eng, 'errors', errs); b.close()
