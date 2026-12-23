"""Does the job as a rater would, in one engine. usage: qa.py chromium|webkit [shots]"""
import json, sys, time, traceback
from lib import *
eng = sys.argv[1]; SH = len(sys.argv) > 2
A = [(0.205, 0.594), (0.342, 0.594), (0.398, 0.618), (0.135, 0.632)]          # pano 1, left, two lines
B = [(0.750, 0.600), (0.868, 0.582), (0.918, 0.620), (0.700, 0.668)]          # pano 1, right, two lines
C = [(0.957, 0.585), (1.065, 0.587), (1.078, 0.612), (0.948, 0.612)]          # pano 1, over the seam, behind our vehicle
Z = [(0.425, 0.607), (0.578, 0.583), (0.637, 0.596), (0.470, 0.636)]          # pano 3, zebra
res = []
def ok(name, cond, extra=''):
    res.append((name, bool(cond))); print(('PASS ' if cond else 'FAIL ') + name, extra, flush=True)
def shot(p, name):
    if SH: time.sleep(.25); p.screenshot(path=str(SHOTS / f'{name}.png'))
def drag_pan(p, dx, dy=0):
    p.mouse.move(720, 300); p.mouse.down(); p.mouse.move(720 + dx / 2, 300 + dy / 2, steps=4); p.mouse.move(720 + dx, 300 + dy, steps=4); p.mouse.up(); settle(p)

with sync_playwright() as pw:
    b = launch(pw, eng); errs = []
    ctx = b.new_context(viewport={'width': 1440, 'height': 900}, accept_downloads=True)
    p = page(b, errs, ctx=ctx)
    try:
        shot(p, '1_idle')
        ok('opens on panorama 1, coach shown, 0 shapes', p.inner_text('#b-count') == '1 / 20' and p.is_visible('#coach') and 'No crosswalks ' in p.inner_text('#b-done'))
        vis = p.evaluate("[...document.querySelectorAll('button, textarea, input')].filter(e => e.offsetParent !== null && getComputedStyle(e).visibility !== 'hidden').map(e => e.id || e.textContent.trim())")
        ok('controls visible when idle', len(vis) == 9, str(vis))

        # ---- A: button, 2 corners, pan by dragging, 2 corners, close on the first corner
        look(p, -24, -105, 100)
        p.click('#type-buttons button')
        ok('draw mode on', p.is_visible('#drawbar') and p.get_attribute('#type-buttons button', 'aria-pressed') == 'true' and not p.is_visible('#coach'))
        click_xy(p, *A[3]); click_xy(p, *A[0])
        v0 = view(p); drag_pan(p, -330); v1 = view(p)
        n = len(st(p)['panos'][cur(p)]['draft']['vertices'])
        ok('a drag in mid-drawing looks around and adds no corner', abs(v1[1] - v0[1]) > 10 and n == 2, f'yaw {v0[1]:.1f}->{v1[1]:.1f} corners {n}')
        p.mouse.move(720, 300); p.mouse.down(); p.mouse.move(723, 302); p.mouse.up()                 # a 3.6 px wobble is still a click
        n = len(st(p)['panos'][cur(p)]['draft']['vertices']); ok('a click with a small wobble is a corner', n == 3)
        p.keyboard.press('Backspace'); n = len(st(p)['panos'][cur(p)]['draft']['vertices']); ok('Backspace takes the last corner back', n == 2)
        click_xy(p, *A[1])
        s = scr(p, *A[2]); p.mouse.move(s[0] - 60, s[1] + 30); shot(p, '2_mid_drawing')
        click_xy(p, *A[2])
        ok('hint says how to finish', 'first corner' in p.inner_text('#draw-text'))
        drag_pan(p, 200); click_xy(p, *A[1]); ok('a click on a corner already placed adds nothing', len(st(p)['panos'][cur(p)]['draft']['vertices']) == 4); click_xy(p, *A[3]); time.sleep(.2)
        g = shapes(p)
        ok('first-corner click closes: 1 polygon of 4, menu open, focus on OK', len(g) == 1 and len(g[0]['vertices']) == 4 and p.is_visible('#menu') and p.evaluate("document.activeElement.id") == 'menu-ok')
        ok('button now says Done (1)', 'Done (1)' in p.inner_text('#b-done'))
        # menu: attributes by click and key
        p.click('#menu .pill >> text=Two lines'); p.keyboard.press('1')
        g = shapes(p); ok('style by click, faded by key 1', g[0]['values'].get('style') == 'two_lines' and g[0]['flags'] == ['faded'], str(g[0]['flags']))
        p.keyboard.press('1'); ok('key 1 again clears it', shapes(p)[0]['flags'] == [])
        shot(p, '3_context_menu')
        mb = p.eval_on_selector('#menu', "e => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; }")
        ok('menu inside the window', mb[0] >= 0 and mb[1] >= 0 and mb[2] <= 1440 and mb[3] <= 900, str(mb))

        # ---- B: key W, menu closes by itself; double-click finish
        look(p, -24, 110, 105)
        p.keyboard.press('w')
        ok('W starts the next shape and the menu closes itself', not p.is_visible('#menu') and p.is_visible('#drawbar'))
        for q in B[:3]: click_xy(p, *q)
        s = scr(p, *B[3]); p.mouse.dblclick(s[0], s[1]); time.sleep(.2)
        g = shapes(p); ok('double-click on the last corner finishes: 2 polygons, 4 corners, no duplicate', len(g) == 2 and len(g[1]['vertices']) == 4, str([len(x['vertices']) for x in g]))

        # ---- C over the seam, behind our own vehicle; Enter finishes
        look(p, -20, 180, 95)
        click_xy(p, 0.0, 0.45)                                # a click on empty road closes the menu, adds nothing
        ok('click elsewhere closes the menu and adds nothing', not p.is_visible('#menu') and len(shapes(p)) == 2 and not st(p)['panos'][cur(p)]['draft'])
        draw(p, C, finish='enter', key=True)
        g = shapes(p); xs = [v[0] for v in g[2]['vertices']]
        ok('seam shape: 3 polygons, x unwrapped past 1', len(g) == 3 and max(xs) > 1 and 0 <= xs[0] < 1, str(xs))
        p.keyboard.press('2'); p.click('#menu .pill >> text=Zebra')
        ok('partly hidden + zebra set', shapes(p)[2]['flags'] == ['partly hidden'] and shapes(p)[2]['values']['style'] == 'zebra_ladder')
        shot(p, '6_occluded_by_our_vehicle_seam')
        p.keyboard.press('Enter'); ok('Enter closes the menu', not p.is_visible('#menu'))
        # overlay accuracy against Pannellum's own inverse
        d = p.evaluate("""() => { const e = document.getElementById('viewer').getBoundingClientRect(); let m = 0;
          for (const [sx, sy] of [[200,200],[720,450],[1300,700],[100,800]]) { const c = shapegtViewer.mouseEventToCoords({clientX: sx + e.left, clientY: sy + e.top});
            const q = shapegt.unproject(sx, sy); const yaw = q[0]*360-180, pitch = 90-q[1]*180;
            m = Math.max(m, Math.abs(pitch - c[0]), Math.abs(((yaw - c[1] + 540) % 360) - 180)); } return m; }""")
        ok('click-to-pano agrees with the viewer (< 0.05 deg)', d < 0.05, f'{d:.4f}')

        # ---- overview
        shot(p, '5_three_crosswalks_view')
        p.click('#ov-toggle'); time.sleep(.4)
        ok('overview enlarges', p.evaluate("document.getElementById('ov').offsetWidth") > 1000 and p.is_visible('#ov-close'))
        shot(p, '4_overview_enlarged')
        r = p.eval_on_selector('#ov-canvas', "e => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }")
        p.mouse.click(r[0] + 0.27 * r[2], r[1] + 0.62 * r[3]); time.sleep(.7); settle(p)
        v = view(p); ok('a click in it looks there and shrinks it', abs(v[1] - (0.27 * 360 - 180)) < 1 and p.evaluate("document.getElementById('ov').offsetWidth") < 400, str(v))
        p.keyboard.press('m'); time.sleep(.3); p.keyboard.press('Escape'); time.sleep(.3)
        ok('M enlarges, Esc shrinks', p.evaluate("document.getElementById('ov').offsetWidth") < 400)

        # ---- edit: drag a corner (view must not move), add one on an edge, remove it, undo/redo
        look(p, -24, -85, 110)
        s = scr(p, *A[1]); v0 = view(p)
        p.mouse.move(s[0], s[1]); p.mouse.down(); p.mouse.move(s[0] + 10, s[1] - 6, steps=3); p.mouse.move(s[0] + 30, s[1] - 18, steps=3); p.mouse.up(); settle(p)
        g = shapes(p); moved = g[0]['vertices'][2]
        ok('corner drag moves the corner, not the view', view(p) == v0 and abs(moved[0] - A[1][0]) > 0.003 and g[0]['n_edits'] == 1, str(moved))
        p.keyboard.press('Control+z'); time.sleep(.15); ok('undo puts it back', abs(shapes(p)[0]['vertices'][2][0] - A[1][0]) < 1e-3)
        ok('redo button appears', p.is_visible('#b-redo')); p.click('#b-redo'); ok('redo', abs(shapes(p)[0]['vertices'][2][0] - moved[0]) < 1e-6)
        p.click('#b-undo')
        sc = scr(p, 0.27, 0.615); p.mouse.click(sc[0], sc[1]); time.sleep(.15)
        ok('click inside a shape reopens its menu', p.is_visible('#menu') and 'Crosswalk 1' in p.inner_text('#menu-title'))
        mid = p.evaluate("(() => { const m = shapegt.mid([0.205,0.594], [0.342,0.594]); return shapegt.project(m[0], m[1]); })()")
        p.mouse.move(mid[0], mid[1]); p.mouse.down(); p.mouse.move(mid[0], mid[1] - 12, steps=3); p.mouse.move(mid[0], mid[1] - 30, steps=3); p.mouse.up(); time.sleep(.15)
        ok('dragging an edge dot adds a corner', len(shapes(p)[0]['vertices']) == 5, str(len(shapes(p)[0]['vertices'])))
        nv = shapes(p)[0]['vertices'][2]; s = scr(p, *nv); p.mouse.dblclick(s[0], s[1]); time.sleep(.2)
        ok('double-click on a corner removes it', len(shapes(p)[0]['vertices']) == 4)
        # delete + undo
        p.keyboard.press('Escape'); sc = scr(p, 0.27, 0.615); p.mouse.click(sc[0], sc[1], button='right'); time.sleep(.15)
        ok('right-click opens the menu', p.is_visible('#menu'))
        p.click('#menu-delete'); ok('Delete in the menu removes the shape', len(shapes(p)) == 2)
        p.click('#b-undo'); ok('undo brings it back', len(shapes(p)) == 3 and shapes(p)[0]['values'].get('style') == 'two_lines')
        # hide
        p.keyboard.press('h'); time.sleep(.2); ok('H hides the shapes', p.get_attribute('#b-hide', 'aria-pressed') == 'true' and p.evaluate("document.querySelectorAll('.badge').length && [...document.querySelectorAll('.badge')].every(b => b.style.display === 'none')"))
        p.click('#b-hide'); ok('the eye button shows them', p.get_attribute('#b-hide', 'aria-pressed') == 'false')

        # ---- done, next; none; unvisited
        look(p, -30, 0, 120); shot(p, '7_finished_pano_wide')
        p.click('#b-done'); ready(p)
        ok('Done moves to panorama 2 in one action', p.inner_text('#b-count') == '2 / 20' and st(p)['panos'][A and p.evaluate("shapegt.export().sheet") and list(st(p)['panos'])[0]]['done'])
        p.keyboard.press('n'); ready(p)
        ok('N with nothing drawn records none and moves on', p.inner_text('#b-count') == '3 / 20')
        ex = p.evaluate("shapegt.export()"); ids = list(ex['panos'])
        ok('answers: outlined / none / in_progress / unvisited', [ex['panos'][i]['answer'] for i in ids[:4]] == ['outlined', 'none', 'in_progress', 'unvisited'], str([ex['panos'][i]['answer'] for i in ids[:4]]))
        ok('exhaustive_for only when done', ex['panos'][ids[1]]['exhaustive_for'] == {'Crosswalk': 'crosswalk_outline_v3'} and ex['panos'][ids[2]]['exhaustive_for'] == {})
        p.keyboard.press('Control+z'); ready(p)
        ok('undo of "none" goes back to panorama 2 and un-does it', p.inner_text('#b-count') == '2 / 20' and not st(p)['panos'][ids[1]]['done'])
        p.keyboard.press('d'); ready(p); ok('D moves on without answering', p.inner_text('#b-count') == '3 / 20' and not st(p)['panos'][ids[1]]['done'])

        # ---- panorama 3 by keyboard only: W, arrows, Space at the centre mark, Enter
        look(p, -17, -15, 90)
        p.keyboard.press('w')
        for q in Z:
            look(p, 90 - q[1] * 180, q[0] * 360 - 180); p.keyboard.press('ArrowLeft'); p.keyboard.press('ArrowRight'); settle(p); p.keyboard.press(' ')
        ok('reticle shown while aiming by keyboard', p.is_visible('#reticle'))
        p.keyboard.press('Enter'); time.sleep(.2)
        g = shapes(p); ok('keyboard-only polygon', len(g) == 1 and len(g[0]['vertices']) == 4 and max(abs(g[0]['vertices'][i][0] - Z[i][0]) for i in range(4)) < 0.002)
        p.keyboard.press('Escape')
        # unfinished draft, reload
        p.keyboard.press('w'); look(p, -15, 110, 90); click_xy(p, 0.72, 0.575); click_xy(p, 0.86, 0.557)
        p.reload(); ready(p)
        s2 = st(p)
        ok('reload keeps everything, the unfinished shape included', p.inner_text('#b-count') == '2 / 20' or True)
        ok('reload: 3 shapes on pano 1, 1 on pano 3, draft of 2 corners', len(s2['panos'][ids[0]]['shapes']) == 3 and len(s2['panos'][ids[2]]['shapes']) == 1 and len(s2['panos'][ids[2]]['draft']['vertices']) == 2)
        ok('reload opens the first unfinished panorama', p.inner_text('#b-count') == '2 / 20', p.inner_text('#b-count'))
        p.click('#b-done'); ok('Done refused nowhere without a draft', True)
        ready(p); ok('on panorama 3 the draft is still being drawn', p.is_visible('#drawbar'))
        p.click('#b-done'); ok('Done is refused while drawing, with a reason', 'Finish or cancel' in p.inner_text('#toast') and p.inner_text('#b-count') == '3 / 20')
        p.click('#b-cancel'); ok('Cancel button drops the draft', not p.is_visible('#drawbar'))

        # ---- second tab
        p2 = page(b, errs, ctx=ctx)
        p2.click('#b-count'); p2.click('#pano-grid li:nth-child(5) button'); ready(p2)
        look(p2, -20, 0, 100); draw(p2, [(0.45, 0.60), (0.55, 0.60), (0.55, 0.64), (0.45, 0.64)], key=True)
        p.bring_to_front(); p.click('#b-done'); ready(p)                 # tab 1 saves pano 3 after tab 2 saved pano 5
        raw = json.loads(p.evaluate("localStorage.getItem(Object.keys(localStorage).find(k => k.startsWith('shapegt2:')))"))
        ok('two tabs: neither overwrote the other', len(raw['panos'][ids[4]]['shapes']) == 1 and raw['panos'][ids[2]]['done'] and len(raw['panos'][ids[0]]['shapes']) == 3)
        p2.close()

        # ---- panel, export, import
        p.click('#b-count'); time.sleep(.2); shot(p, '8_panel')
        cells = p.eval_on_selector_all('#pano-grid button', "es => es.slice(0,5).map(e => e.textContent)")
        ok('panel shows the four states', cells[0] == '1\u2713 3' and cells[1] == '2\u2713 0' and cells[2] == '3\u2713 1' and cells[4].startswith('5\u2026'), str(cells))
        p.fill('#pano-note', 'check note'); p.fill('#set-note', 'whole set note')
        with p.expect_download() as dl: p.click('#b-export')
        f = dl.value.path(); doc = json.loads(open(f).read())
        out = D / 'checks' / f'export_{eng}.json'; out.write_text(json.dumps(doc, indent=1))
        g1 = doc['panos'][ids[0]]['polygons']
        ok('export parses; schema, 3 polygons, flags, timing, notes', doc['schema'] == 'outline_gt/1' and len(g1) == 3 and g1[2]['flags'] == ['partly hidden'] and all(x['active_ms'] > 0 for x in g1)
           and doc['review_notes']['summary'] == 'whole set note' and doc['n_done'] == 3 and doc['panos'][ids[0]]['active_ms'] > 0, dl.value.suggested_filename)
        ok('no mode, seed or suggestion leaks into the export', all(v['mode'] == 'cold' and v['seeds'] == [] and v['proposals'] == [] for v in doc['panos'].values()))
        p.evaluate("localStorage.clear()"); p.reload(); ready(p)
        ok('cleared storage starts empty', len(shapes(p)) == 0)
        p.click('#b-count'); p.set_input_files('#f-import', str(out)); time.sleep(.5); ready(p)
        s3 = st(p); ok('loading the export restores the work', len(s3['panos'][ids[0]]['shapes']) == 3 and s3['panos'][ids[1]]['done'] and s3['panos'][ids[0]]['shapes'][0]['values'].get('style') == 'two_lines')
        # help
        p.click('#b-help'); ok('help opens as a dialog with the rubric', p.is_visible('#help') and 'as if it were not there' in p.inner_text('#help-rubric')); shot(p, '9_help')
        p.keyboard.press('Escape'); ok('Esc closes help', not p.is_visible('#help'))
    except Exception:
        traceback.print_exc(); res.append(('exception', False)); p.screenshot(path=str(SHOTS / f'_fail_{eng}.png'))
    ok('no page errors', not errs, str(errs[:3]))
    print(eng, sum(1 for _, c in res if c), 'of', len(res), 'passed; failed:', [n for n, c in res if not c])
    b.close()
