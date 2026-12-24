"""Same-pattern search in the four AI-labelled cities: exact, near and cross-pano duplicates, plus same-pano labels from different sends."""
import gzip,csv,io,collections,math,datetime as dt
import numpy as np
from scipy.spatial import cKDTree
CC=collections.Counter
for city in('vancouver','richmond','laurens','juneau'):
    R=list(csv.DictReader(io.StringIO(gzip.open(city+'_ai.gz','rt').read()))); t=lambda r:dt.datetime.fromisoformat(r['time_created'].replace('Z','+00:00')).timestamp()
    for r in R: r['t']=t(r); r['u']=float(r['pano_x'])/float(r['pano_width'])*1024; r['v']=float(r['pano_y'])/float(r['pano_height'])*512
    days=CC((r['label_type'],r['time_created'][:10]) for r in R)
    print('=====',city,len(R),dict(days))
    P=collections.defaultdict(list)
    for r in R: P[r['pano_id'],r['label_type']].append(r)
    multi=[g for g in P.values() if len(g)>1 and max(x['t'] for x in g)-min(x['t'] for x in g)>60]
    print('panos',len(P),'with >1 creation time >60 s apart',len(multi),'labels',sum(map(len,multi)))
    h=CC(); hx=CC()
    for g in P.values():
        for i,a in enumerate(g):
            for b in g[i+1:]:
                du=abs(a['u']-b['u']); du=min(du,1024-du); d=max(du,abs(a['v']-b['v'])); far=abs(a['t']-b['t'])>60
                k='0' if d<.05 else '<4' if d<4 else '<9.5' if d<9.5 else '<15' if d<15 else '<25' if d<25 else '25+'
                h[k]+=1; hx[k]+=far
    print('same-pano pairs by spacing (cells)',dict(h),'of them sent >60 s apart',dict(hx))
    la=np.array([float(r['latitude'] or 0) for r in R]); lo=np.array([float(r['longitude'] or 0) for r in R]); k=math.cos(math.radians(np.median(la)))
    T=cKDTree(np.c_[la,lo*k]*111195); pr=T.query_pairs(1.0,output_type='ndarray'); c=CC(); ex=[]; pp=set()
    for i,j in pr:
        a,b=R[i],R[j]
        if a['pano_id']==b['pano_id'] or a['label_type']!=b['label_type']: continue
        c['within 1 m, other pano']+=1
        d=math.hypot(la[i]-la[j],(lo[i]-lo[j])*k)*111195; du=abs(a['u']-b['u']); du=min(du,1024-du); hd=abs((float(a['camera_heading'] or 0)-float(b['camera_heading'] or 0)+180)%360-180)
        if d<.05: c['within 5 cm']+=1
        if a['ai_label.confidence']==b['ai_label.confidence']: c['same confidence']+=1
        if du<9.5 and abs(a['v']-b['v'])<9.5 and hd<2:
            c['same pixel cell+heading+place']+=1; sm=a['image_capture_date']==b['image_capture_date']; c['..and same capture month']+=sm; pp.add(tuple(sorted((a['pano_id'],b['pano_id'])))) if sm else 0
            if len(ex)<4 and sm: ex.append((city+':'+a['label_id'],city+':'+b['label_id'],a['pano_id'],b['pano_id'],a['pano_source'],a['image_capture_date'],a['ai_label.confidence'][:7],b['ai_label.confidence'][:7],round(d,2)))
    print(dict(c),'pano pairs',len(pp)); [print('   ',e) for e in ex]
