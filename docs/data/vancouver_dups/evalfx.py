"""What the 1,357 extras do to docs/ps-clustering-eval.md's Vancouver numbers (ps @ 7.5 m, server positions), inventory split included."""
import json,gzip,csv,io,collections,math,urllib.request,urllib.parse,os,time
import numpy as np
from scipy.spatial import cKDTree
src=open('analyze.py').read(); exec(src.split("# recluster: server rule")[0].replace("print(","(lambda *a,**k:None)(")); body="def clus(L):"+src.split("def clus(L):")[1].split("base=clus")[0]
exec(body.replace("if r['correct']=='false' or (r['correct']=='' and r['high_quality_user'].lower()!='true') : continue","pass"))
rem={x[1] for x in X}
if not os.path.exists('inventory.json.gz'):
    U='https://services.arcgis.com/oNvpY90qsPDizwkN/arcgis/rest/services/COV_TransCurbRamp/FeatureServer/0/query?'; F=[];o=0
    while True:
        q=dict(where="STATUS IN ('Available')",geometry='-122.774563,45.577389,-122.46456,45.698004',geometryType='esriGeometryEnvelope',inSR=4326,outSR=4326,outFields='OBJECTID,STATUS',f='geojson',resultOffset=o,resultRecordCount=1000,orderByFields='OBJECTID')
        fs=json.loads(urllib.request.urlopen(urllib.request.Request(U+urllib.parse.urlencode(q),headers={'User-Agent':'sidewalk-auto-labeler vancouver_dups (+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)'}),timeout=90).read())['features']
        F+=fs; o+=len(fs)
        if len(fs)<1000: break
        time.sleep(.5)
    json.dump(F,gzip.open('inventory.json.gz','wt'))
F=json.load(gzip.open('inventory.json.gz')); 
def pt(f):
    g=f['geometry']
    if not g: return None
    c=g['coordinates']
    while isinstance(c[0],list): c=c[0] if isinstance(c[0][0],list) else [float(np.mean([p[0] for p in c])),float(np.mean([p[1] for p in c]))]
    return c[:2]
INV=np.array([p for p in map(pt,F) if p]); k=math.cos(math.radians(45.64)); XY=lambda q:np.c_[q[:,0]*k,q[:,1]]*111195
IT=cKDTree(XY(INV)); print('inventory points',len(INV),F[0]['geometry']['type'])
P={r['label_id']:(float(r['longitude']),float(r['latitude'])) for r in R if r['latitude']}
pool=None
def ev(name,m):
    global pool
    g=collections.defaultdict(list)
    for l,c in m.items(): g[c].append(P[l])
    q=XY(np.array([np.mean(v,axis=0) for v in g.values()])); T=cKDTree(q)
    near=[np.mean([len(x)>1 for x in T.query_ball_point(q,r)]) for r in(5,7.5,12.5)]
    d,i=IT.query(q); cnt=np.bincount(i[d<=5],minlength=len(INV)); cov=(cnt>=1).sum(); sp=(cnt>=2).sum()
    s=collections.Counter(len(v) for v in g.values())
    print(name,'clusters',len(g),'labels',len(m),'/1000 %.1f'%(1000*len(g)/len(m)),'near5/7.5/12.5 %.3f %.3f %.3f'%tuple(near),'inventory covered %d split %d = %.3f'%(cov,sp,sp/cov)); return cnt
A=ev('ps@7.5 all labels',clus(R)); B=ev('ps@7.5 extras removed',clus([r for r in R if r['label_id'] not in rem]))
lv={}
for f in CL:
    for l in f['properties']['labels']: lv[str(l['label_id'])]=f['properties']['label_cluster_id']
ev('deployed today',{a:b for a,b in lv.items() if a in P}); ev('deployed, extras dropped, clusters otherwise as is',{a:b for a,b in lv.items() if a in P and a not in rem})
print('ramps split only because of extras',int(((A>=2)&(B<2)).sum()),'ramps lost',int(((A>=1)&(B<1)).sum()))
# expected live change: the server only re-clusters regions whose membership changed
base=clus([r for r in R]); regs={r['region_id'] for r in R if r['label_id'] in rem}; exec(body)
HUs=HU; d=clus([r for r in R+HUs if r['label_id'] not in rem]); rr={r['label_id']:r['region_id'] for r in R+HUs}
now=sum(str(f['properties']['region_id']) in regs for f in CL); print('live clusters in the',len(regs),'regions now',now,'after re-cluster',len({c for l,c in d.items() if rr[l] in regs}),'labels there',sum(r['region_id'] in regs for r in R),'extras',len(rem))
for g in regs: print(g,next(r['region_name'] for r in R if r['region_id']==g),'labels',sum(r['region_id']==g for r in R),'extras',sum(r['region_id']==g and r['label_id'] in rem for r in R),'clusters now',sum(str(f['properties']['region_id'])==g for f in CL),'after',len({c for l,c in d.items() if rr[l]==g}))
# provenance gate
un={r['label_id'] for r in csv.DictReader(open(os.path.expanduser('~/Git/sidewalk-auto-labeler/runs/vancouver/provenance_gate/unmatched.csv')))}; al={r['label_id'] for g in D for r in g}
print('gate: unmatched',len(un),'extras unmatched',len(un&rem),'dups unmatched',len(un&al),'arm S share %.4f -> %.4f (if all joinable)'%(1-len(un)/64006,1-(len(un)-len(un&rem))/(64006-1357)))
# cluster review
for l in open(os.path.expanduser('~/Git/RampNet/benchmark/vancouver/cluster_review/corners.jsonl')):
    import re
    L=set(re.findall(r'\b\d{5}\b',' '.join(re.findall(r'"label_ids?":\s*\[?([\d, ]+)',l)))); h=L&al
    if h:
        o=json.loads(l); print('cluster review unit',o.get('unit_id') or o.get('unit') or list(o)[:6],'dup labels',len(h),'both copies',sum(a['label_id'] in h and b['label_id'] in h for a,b in D),'labels',len(L),{k:(len(v) if hasattr(v,'__len__') else v) for k,v in o.items()})
