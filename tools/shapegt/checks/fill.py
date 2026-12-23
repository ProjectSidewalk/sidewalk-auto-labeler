from lib import *
with sync_playwright() as pw:
    b=launch(pw,sys.argv[1]); e=[]; p=page(b,e,w=1280,h=760); look(p,-24,-105,100)
    alpha="() => { const c=document.getElementById('overlay'), r=devicePixelRatio||1; return c.getContext('2d').getImageData(Math.round(%d*r),Math.round(%d*r),1,1).data[3]; }"
    p.keyboard.press('w')
    for q in [(420,380),(820,380),(960,470),(330,470)]: p.mouse.click(*q); time.sleep(.45)
    p.mouse.click(420,380); time.sleep(.4); p.mouse.move(1100,200); time.sleep(.2)
    a=alpha%(480,440)
    o=p.evaluate(a); m=p.is_visible('#menu'); p.screenshot(path=f'{sys.argv[2]}/fill_{sys.argv[1]}.png')
    p.keyboard.press('Enter'); time.sleep(.3); c=p.evaluate(a)
    print(sys.argv[1],'menu open',m,'fill alpha while open',o,'after closing',c,'PASS' if m and o==0 and c>0 else 'FAIL',e); b.close()
