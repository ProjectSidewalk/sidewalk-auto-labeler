import gzip,csv,io,collections,math,json,os,glob
import numpy as np
from scipy.spatial import cKDTree
CC=collections.Counter; ROOT=os.path.expanduser('~/Git/sidewalk-auto-labeler/runs/')
for city,names in(('richmond',['richmond']),('laurens',['laurens']),('juneau',['juneau','juneau_expansion','juneau_crosswalk','juneau_expansion_crosswalk'])):
    PD={}
    for n in names:
        for f in sorted(glob.glob(ROOT+n+'/results*.jsonl')):
            for l in open(f):
                p=json.loads(l)['pano']; PD.setdefault(p['panorama_id'],p)
    R=list(csv.DictReader(io.StringIO(gzip.open(city+'_ai.gz','rt').read()))); L=collections.defaultdict(list)
    for r in R: L[r['pano_id']].append(r)
    ids=[k for k in L if k in PD]; print('==',city,'live',len(L),'found',len(ids))
    ca=lambda k:PD[k]['source_metadata'].get('captured_at'); raw=lambda k:tuple(PD[k]['source_metadata']['geometry']['coordinates']); 
    t=collections.defaultdict(list); g=collections.defaultdict(list)
    for k in ids: t[ca(k)].append(k); g[tuple(round(x,7) for x in raw(k))].append(k)
    print('same captured_at ms, >1 live pano:',[v for v in t.values() if len(v)>1][:5],sum(len(v)>1 for v in t.values()),'| same raw GPS fix:',sum(len(v)>1 for v in g.values()),[ (v,[ca(k) for k in v],[PD[k]['sequence_id'] for k in v]) for v in g.values() if len(v)>1][:4])
    la=np.array([raw(k)[1] for k in ids]); lo=np.array([raw(k)[0] for k in ids]); kk=math.cos(math.radians(np.median(la))); pr=cKDTree(np.c_[la,lo*kk]*111195).query_pairs(1.5,output_type='ndarray')
    off=collections.defaultdict(list)
    for i,j in pr:
        a,b=ids[i],ids[j]
        if PD[a]['sequence_id']!=PD[b]['sequence_id']:
            if a_:=ca(a)>ca(b): a,b=b,a
            off[PD[a]['sequence_id'],PD[b]['sequence_id']].append(((ca(b)-ca(a))/1000,math.dist(raw(a),raw(b))*1e5))
    for k,v in sorted(off.items(),key=lambda x:-len(x[1]))[:8]:
        d=[x[0] for x in v]; print('  seqs',k,'pairs',len(v),'offset s min/med/max %.1f %.1f %.1f'%(min(d),np.median(d),max(d)),'| dist sample',[round(x[1],2) for x in v[:4]])
