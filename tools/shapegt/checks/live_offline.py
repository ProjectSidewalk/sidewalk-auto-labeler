from lib import *
eng = sys.argv[1]
with sync_playwright() as pw:
    b = launch(pw, eng); e = []; web = []; c = b.new_context(viewport={'width': 1440, 'height': 900}); c.set_offline(True)
    c.on('request', lambda r: web.append(r.url) if r.url.startswith('http') else None)
    p = page(b, e, ctx=c); ids = p.evaluate("SHAPEGT_SHEET.panos.map(q=>q.id)"); n = 1
    for i in ids[1:]: p.keyboard.press('d'); p.wait_for_function("i => shapegtReady === i", arg=i, timeout=30000); n += 1
    print(eng, 'PASS' if n == 20 and not e and not web else 'FAIL', n, len(web), e); b.close()
