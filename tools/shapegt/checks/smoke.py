import sys, time
from lib import *
eng = sys.argv[1]
with sync_playwright() as pw:
    b = launch(pw, eng); errs = []
    p = page(b, errs)
    p.screenshot(path=str(SHOTS / f'_smoke_{eng}.png'))
    p.evaluate("document.getElementById('ov-toggle').click()"); time.sleep(.5)
    p.screenshot(path=str(SHOTS / f'_smoke_ov_{eng}.png'))
    print(eng, 'errors', errs, 'view', view(p))
    b.close()
