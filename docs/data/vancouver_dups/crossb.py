import gzip,csv,io,collections,math,json,os,glob
import numpy as np
from scipy.spatial import cKDTree
CC=collections.Counter; ROOT=os.path.expanduser('~/Git/sidewalk-auto-labeler/runs/')
for city,names in(('richmond',['richmond']),('laurens',['laurens']),('juneau',['juneau','juneau-ak','juneau-crosswalk'])):
    PD={}
    for n in names:
        for f in glob.glob(ROOT+n+'/results*.jsonl'):
            for l in open(f):
                p=json.loads(l)['pano']; PD.setdefault(p['panorama_id'],p)
    R=list(csv.DictReader(io.StringIO(gzip.open(city+'_ai.gz','rt').read()))); live=collections.defaultdict(list)
    for r in R: live[r['pano_id']].append(r)
    if not PD: print(city,'no local run'); continue
    p0=next(iter(PD.values())); print('=====',city,'panos in run',len(PD),'live panos',len(live),'found',sum(k in PD for k in live)); 
    if city=='richmond': print({k:(str(v)[:60]) for k,v in p0.items()}, str(p0.get('source_metadata'))[:600])
    ids=[k for k in PD if k in live]; la=np.array([PD[k]['lat'] if 'lat' in PD[k] else PD[k]['latitude'] for k in ids],float); lo=np.array([PD[k]['lng'] if 'lng' in PD[k] else PD[k]['longitude'] for k in ids],float); k=math.cos(math.radians(np.median(la)))
    T=cKDTree(np.c_[la,lo*k]*111195); pr=T.query_pairs(1.5,output_type='ndarray'); c=CC(); lab=0; ex=[]; dts=[]
    for i,j in pr:
        a,b=PD[ids[i]],PD[ids[j]]; sa,sb=a.get('source_metadata')or{},b.get('source_metadata')or{}
        hd=abs(((a.get('camera_heading')or 0)-(b.get('camera_heading')or 0)+180)%360-180)
        ta,tb=sa.get('captured_at'),sb.get('captured_at'); same=sa.get('sequence')==sb.get('sequence')
        dt=abs(ta-tb)/1000 if isinstance(ta,(int,float)) and isinstance(tb,(int,float)) else None
        m=sum(1 for x in live[ids[i]] for y in live[ids[j]] if min(abs(float(x['pano_x'])/float(x['pano_width'])-float(y['pano_x'])/float(y['pano_width'])),1-abs(float(x['pano_x'])/float(x['pano_width'])-float(y['pano_x'])/float(y['pano_width'])))*1024<9.5 and abs(float(x['pano_y'])/float(x['pano_height'])-float(y['pano_y'])/float(y['pano_height']))*512<9.5)
        key=('same seq' if same else 'other seq','dt none' if dt is None else 'dt=0' if dt==0 else 'dt<2s' if dt<2 else 'dt<60s' if dt<60 else 'dt<1h' if dt<3600 else 'dt>1h','heading<3' if hd<3 else 'heading>=3'); c[key]+=1
        c['labels on same cell',key[0],key[1]]+=m
        if m and len(ex)<5: ex.append((ids[i],ids[j],dt,round(hd,1),m,same))
    print('live pano pairs with cameras <1.5 m apart',len(pr)); [print('  ',x) for x in sorted(c.items(),key=str)]; print(ex)
