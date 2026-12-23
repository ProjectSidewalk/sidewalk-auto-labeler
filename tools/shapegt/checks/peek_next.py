from lib import *
with sync_playwright() as pw:
    b=launch(pw,'webkit'); e=[]; p=page(b,e,w=1280,h=760); p.screenshot(path=sys.argv[1]+'/next_idle.png')
    with p.expect_download() as d: p.click('#b-export')
    j=json.load(open(d.value.path())); print('one-click export', d.value.suggested_filename, j['question_id'], j['n_done'], e)
    time.sleep(.3); p.screenshot(path=sys.argv[1]+'/next_export.png'); b.close()
