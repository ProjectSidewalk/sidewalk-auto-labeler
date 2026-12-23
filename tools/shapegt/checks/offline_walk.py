"""One 9-city page with the network off: every photo opens, draw + export + refresh. Prints no photo ids."""
from lib import *
eng, folder = sys.argv[1:3]
with sync_playwright() as pw:
    b = launch(pw, eng); e = []; web = []; ms = []
    c = b.new_context(viewport={'width': 1440, 'height': 900}, accept_downloads=True); c.set_offline(True)
    c.on('request', lambda r: web.append(r.url) if r.url.startswith('http') else None)
    p = page(b, e, ctx=c, url=(D / folder / 'index.html').as_uri())
    ids = p.evaluate("SHAPEGT_SHEET.panos.map(q=>q.id)"); seen = [cur(p)]
    blank = []; cover = p.inner_text('#b-count'); draw(p, [(0.45, 0.62), (0.55, 0.62), (0.55, 0.68), (0.45, 0.68)])
    p.keyboard.press('Escape')
    for n, i in enumerate(ids[1:], 2):
        t = time.time(); p.keyboard.press('d'); p.wait_for_function("i => window.shapegtReady === i", arg=i, timeout=60000); ms.append(int(1000 * (time.time() - t))); seen.append(i)
        time.sleep(.15)
        g = p.evaluate("""() => { const c=document.querySelector('#viewer canvas'), o=document.createElement('canvas'); o.width=64;o.height=40;
          return new Promise(r=>{ shapegtViewer.setYaw(shapegtViewer.getYaw()+1,false); requestAnimationFrame(()=>requestAnimationFrame(()=>{ shapegtViewer.getRenderer().render(shapegtViewer.getPitch()*Math.PI/180, shapegtViewer.getYaw()*Math.PI/180, shapegtViewer.getHfov()*Math.PI/180, {});
          const x=o.getContext('2d'); x.drawImage(c,0,0,64,40); const d=x.getImageData(0,0,64,40).data; const v=[]; for(let k=0;k<d.length;k+=4) v.push(d[k]+d[k+1]+d[k+2]); r(Math.max(...v)-Math.min(...v)); })); }); }""")
        if g < 60: blank.append(n)
    with p.expect_download() as dl: p.click('#b-export')
    x = json.load(open(dl.value.path())); saved = st(p)['panos'][ids[0]]['shapes']
    p.reload(); ready(p); same = st(p)['panos'][ids[0]]['shapes'] == saved and len(saved) == 1
    ok = seen == ids and not e and not web and not blank and same and x['n_panos'] == 48
    print(eng, folder, 'PASS' if ok else 'FAIL', '| opened', len(seen), '| load ms median', sorted(ms)[len(ms) // 2], 'max', max(ms), '| blank', blank, '| kept after refresh', same, '| web', len(web), '|', cover, x['sheet'], e[:3])
    b.close()
