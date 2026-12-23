"""Image adjustments, network off, on a copy holding Jon's 14 panoramas when the new code arrives."""
import shutil, glob, io
from lib import *
from PIL import Image, ImageStat
eng = sys.argv[1]; src = glob.glob(str(D.parent / 'exports/*131324Z.json'))[0]; R = []
def ok(n, c, x=''): R.append(bool(c)); print('PASS' if c else 'FAIL', n, x)
T = D / f'adjtest_{eng}'; shutil.rmtree(T, ignore_errors=True); shutil.copytree(D / 'prototype', T)
with sync_playwright() as pw:
    b = launch(pw, eng); e = []; c = b.new_context(viewport={'width': 1440, 'height': 900}, accept_downloads=True); c.set_offline(True)
    p = page(b, e, ctx=c, url=(T / 'index.html').as_uri())
    p.click('#b-count'); p.set_input_files('#f-import', src); time.sleep(.8); ready(p); p.keyboard.press('Escape')
    snap = lambda: {k: (v['done'], v['shapes'], v.get('draft')) for k, v in st(p)['panos'].items()}
    a = snap(); shutil.copytree(D / 'offline_next', T, dirs_exist_ok=True); p.reload(); ready(p)
    ok('14 panoramas survive the update', snap() == a and sum(v[0] for v in a.values()) == 14)
    p.click('#b-count'); p.click('#pano-grid button >> nth=1'); ready(p); p.keyboard.press('Escape')
    def shot(x=None): return Image.open(io.BytesIO(p.screenshot(path=x))).convert('RGB')
    mean = lambda im, box: ImageStat.Stat(im.crop(box)).mean
    V, O = (420, 250, 1000, 700), (30, 750, 330, 880)
    i0 = shot(); v0 = view(p); overlay = "document.getElementById('overlay').toDataURL()"; o0 = p.evaluate(overlay)
    p.keyboard.press('i'); ok('I opens it, focus on Shadows', p.is_visible('#adjust') and p.evaluate("document.activeElement.id") == 'adj-shadows')
    for _ in range(5): p.keyboard.press('ArrowRight')
    ok('arrows move the slider, not the view', p.input_value('#adj-shadows') == '5' and view(p) == v0, p.input_value('#adj-shadows'))
    p.locator('#adj-shadows').fill('100'); time.sleep(.3); i1 = shot(str(D / f'shots/9_adjust_{eng}.png'))
    ok('shadows brighten view and overview', mean(i1, V)[1] > mean(i0, V)[1] + 15 and mean(i1, O)[1] > mean(i0, O)[1] + 15, [round(mean(i, q)[1]) for q in (V, O) for i in (i0, i1)])
    ok('outlines untouched', p.evaluate(overlay) == o0)
    p.locator('#adj-shadows').fill('0'); p.locator('#adj-brightness').fill('60'); time.sleep(.2); ok('brightness 60 darkens', mean(shot(), V)[1] < mean(i0, V)[1] - 15)
    p.locator('#adj-brightness').fill('100'); p.locator('#adj-contrast').fill('150'); time.sleep(.2); im = shot(); ok('contrast changes it', ImageStat.Stat(im.crop(V)).stddev[1] > ImageStat.Stat(i0.crop(V)).stddev[1] * 1.15)
    ok('button says adjusted', 'adjusted' in p.inner_text('#b-image'))
    p.keyboard.press('Escape'); ok('Esc closes it', not p.is_visible('#adjust'))
    p.click('#b-image'); n = len(shapes(p)); p.keyboard.press('w'); p.mouse.click(500, 480); time.sleep(.35); p.mouse.click(640, 480); time.sleep(.35); p.mouse.click(600, 560); time.sleep(.35); p.keyboard.press('Enter'); time.sleep(.2)
    ok('drawing works with it open', len(shapes(p)) == n + 1); p.keyboard.press('Escape'); p.keyboard.press('z'); p.keyboard.press('Escape')
    p.keyboard.press('d'); ready(p); ok('stays on for the next panorama', 'contrast(1.5)' in p.evaluate("document.getElementById('viewer').style.filter"))
    p.reload(); ready(p); ok('and after a refresh', 'contrast(1.5)' in p.evaluate("document.getElementById('viewer').style.filter"))
    if not p.is_visible('#adjust'): p.keyboard.press('i')
    p.click('#b-adjust-reset'); ok('reset clears it', p.evaluate("document.getElementById('viewer').style.filter") == '' and p.inner_text('#b-image') == 'Image')
    ok('no page errors', not e, e[:3]); b.close()
shutil.rmtree(T); print(eng, sum(R), 'of', len(R))
