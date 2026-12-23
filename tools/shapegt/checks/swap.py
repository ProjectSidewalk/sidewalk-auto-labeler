import shutil, glob
from lib import *
eng=sys.argv[1]; src=sorted(glob.glob(str(D.parent/'exports/*011617Z.json')))[0]
import os
T=D/f'swaptest_{eng}'; shutil.rmtree(T,ignore_errors=True); shutil.copytree(D/'prototype',T)
with sync_playwright() as pw:
    b=launch(pw,eng); e=[]; p=page(b,e,url=(T/'index.html').as_uri())
    p.click('#b-count'); p.set_input_files('#f-import',src); time.sleep(.8); ready(p)
    snap=lambda: {k:(v['done'],[(s['vertices'],s['flags'],s['values'],s.get('note')) for s in v['shapes']]) for k,v in st(p)['panos'].items() if v['shapes']}
    # leave an unfinished shape open too, as if the page were refreshed mid-drawing
    p.keyboard.press('Escape'); p.click('#b-next') ; ready(p); p.keyboard.press('w'); p.mouse.click(600,450); time.sleep(.4); p.mouse.click(700,450); time.sleep(.5)
    a=snap(); c0=p.inner_text('#b-count')
    for f in (D/'prototype_next').iterdir():
        if f.is_file(): shutil.copy(f,T/f.name)
    p.reload(); ready(p); z=snap()
    print(eng,'same shapes after swap + refresh:',a==z,'| panos',len(z),'shapes',sum(len(v[1]) for v in z.values()),'|',c0,'->',p.inner_text('#b-count'),'| draft kept',any(v.get('draft') for v in st(p)['panos'].values()),'| export button',p.is_visible('#b-export'),e)
    b.close()
shutil.rmtree(T)
