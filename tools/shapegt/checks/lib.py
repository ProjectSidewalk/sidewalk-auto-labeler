"""Helpers for the browser checks of the design v2 prototype. PLAYWRIGHT_BROWSERS_PATH is set by run.sh."""
import json, os, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright
D = Path(__file__).resolve().parent.parent
URL = (D / os.environ.get('SHAPEGT_PAGE', 'prototype') / 'index.html').as_uri()
SHOTS = D / 'shots'

def launch(pw, eng):
    return getattr(pw, eng).launch(**({'args': ['--use-gl=angle', '--use-angle=metal', '--ignore-gpu-blocklist']} if eng == 'chromium' else {}))

def page(b, errs, w=1440, h=900, ctx=None, url=URL):
    c = ctx or b.new_context(viewport={'width': w, 'height': h}, device_scale_factor=1, accept_downloads=True)
    p = c.new_page()
    p.on('pageerror', lambda e: errs.append(str(e)))
    p.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
    p.goto(url); ready(p)
    return p

def ready(p):
    p.wait_for_function("window.shapegtReady && window.shapegtViewer", timeout=60000); settle(p)

def view(p): return p.evaluate("(() => { const v = shapegt.view(); return [v.pitch, v.yaw, v.hfov]; })()")

def settle(p):
    a = None
    for _ in range(80):
        v = view(p)
        if a == v: break
        a = v; time.sleep(.08)
    time.sleep(.12)

def look(p, pitch, yaw, hfov=None):
    p.evaluate("([a,b,c]) => { shapegtViewer.setPitch(a,false); shapegtViewer.setYaw(b,false); if (c) shapegtViewer.setHfov(c,false); }", [pitch, yaw, hfov]); settle(p)

def scr(p, x, y):
    """Screen position of pano point (x, y), or None."""
    return p.evaluate("([x,y]) => shapegt.project(x,y)", [x, y])

def click_xy(p, x, y):
    s = scr(p, x, y); assert s, (x, y)
    p.mouse.click(s[0], s[1]); time.sleep(.05)

def draw(p, pts, finish='first', key=False):
    """Draw a polygon through pano points; finish: 'first' | 'dbl' | 'enter' | None."""
    (p.keyboard.press('w') if key else p.click('#type-buttons button'))
    for q in pts: click_xy(p, *q)
    if finish == 'first': click_xy(p, *pts[0])
    elif finish == 'dbl':
        s = scr(p, *pts[-1]); p.mouse.click(s[0], s[1])
    elif finish == 'enter': p.keyboard.press('Enter')
    time.sleep(.1)

def st(p): return p.evaluate("shapegt.state()")
def cur(p): return p.evaluate("shapegtReady")
def shapes(p): return st(p)['panos'][cur(p)]['shapes']
