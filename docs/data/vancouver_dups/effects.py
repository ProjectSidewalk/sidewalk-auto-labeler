"""Cluster check against the live table, order noise, access-score exposure."""
import json,gzip,csv,io,collections,math,random
import numpy as np, re
src=open('analyze.py').read(); exec(src.split("# recluster: server rule")[0].replace("print(","(lambda *a,**k:None)(")); exec("def clus(L):"+src.split("def clus(L):")[1].split("base=clus")[0].replace("l.sort(key=lambda r:int(r['label_id']))","l.sort(key=lambda r:ORD(r))"))
rem={x[1] for x in X}; ORD=lambda r:int(r['label_id'])
base=clus(R+HU)
def sets(m):
    d=collections.defaultdict(set)
    for k,c in m.items(): d[c].add(k)
    return {frozenset(s) for s in d.values()}
live={frozenset(str(l['label_id']) for l in f['properties']['labels']) for f in CL}
b=sets(base); print('live clusters reproduced exactly',len(live&b),'of',len(live),'| live labels',sum(map(len,live)),'mine',len(base))
diffs=[]
for s in range(5):
    rnd=random.Random(s); o={r['label_id']:rnd.random() for r in R+HU}; ORD=lambda r:o[r['label_id']]
    a1=clus(R+HU); a2=clus([r for r in R+HU if r['label_id'] not in rem]); diffs.append((len(set(a1.values())),len(set(a2.values())),len(set(a1.values()))-len(set(a2.values()))))
print('random order: before, after, diff',diffs)
# control: remove 1357 random non-duplicate labels
dupids={r['label_id'] for g in D for r in g}; pool=[r['label_id'] for r in R if r['label_id'] not in dupids and r['correct']!='false']
ORD=lambda r:int(r['label_id'])
for s in range(3):
    x=set(random.Random(s).sample(pool,1357)); print('control, random 1357 removed: clusters',len(set(base.values()))-len(set(clus([r for r in R+HU if r['label_id'] not in x]).values())))
ded=clus([r for r in R+HU if r['label_id'] not in rem])
# copies' live clusters
ctr={f['properties']['label_cluster_id']:f['geometry']['coordinates'] for f in CL}
def hv(a,b): 
    k=math.pi/180; return 111195*math.hypot(a[1]-b[1],(a[0]-b[0])*math.cos(a[1]*k))
d=sorted(hv(ctr[mem[a['label_id']][0]],ctr[mem[b['label_id']][0]]) for a,b in D if mem[a['label_id']] and mem[b['label_id']])
print('distance between the two copies\' live clusters m: median %.1f p90 %.1f max %.1f; pairs %d'%(d[len(d)//2],d[int(.9*len(d))],d[-1],len(d)))
rcs=collections.defaultdict(set)
for a,b_ in D:
    for r in(a,b_):
        for c in mem[r['label_id']]: rcs[c].add(r['label_id'])
only=[c for c in rcs if set(str(l) for f in [0] for l in ())]
sz=lambda c:size[c]; print('live clusters touched',len(rcs),'holding only labels to be removed',sum(all(True for _ in [0]) and len(rcs[c]&rem)==size[c] for c in rcs))
# access score exposure
I=json.load(gzip.open('v_as_inter.gz'))['features']; S=json.load(gzip.open('v_as_streets.gz'))['features']; RG=json.load(gzip.open('v_as_regions.gz'))['features']
sc=[f for f in I if f['properties']['score'] is not None]; print('intersections',len(I),'scored',len(sc),'streets',len(S),'scored',sum(f['properties']['score'] is not None for f in S),'regions',len(RG),'scored',sum(f['properties']['score'] is not None for f in RG))
P={r['label_id']:(float(r['longitude']),float(r['latitude'])) for r in R+HU if r['latitude']}
cid={f['properties']['label_cluster_id']:(f['properties']['intersection_id'],f['properties']['street_edge_id']) for f in CL}
xy=np.array([f['geometry']['coordinates'] for f in I]); ids=[f['properties']['intersection_id'] for f in I]
from scipy.spatial import cKDTree
k=math.cos(math.radians(45.64)); T=cKDTree(np.c_[xy[:,0]*k,xy[:,1]]*111195)
def by(m):
    g=collections.defaultdict(list)
    for l,c in m.items(): g[c].append(P[l])
    q=np.array([np.mean(v,axis=0) for v in g.values()]); dd,ii=T.query(np.c_[q[:,0]*k,q[:,1]]*111195)
    return collections.Counter(ids[i] for d_,i in zip(dd,ii) if d_<=25)
A,B2=by(base),by(ded); ch={i:A[i]-B2[i] for i in set(A)|set(B2) if A[i]!=B2[i]}
print('intersections whose ramp-cluster count changes',len(ch),'net',sum(ch.values()),collections.Counter(ch.values()))
sig=lambda t:1/(1+math.exp(-t)); f=lambda n:sig(.375*n)
hyp=[f(A[i])-f(B2[i]) for i in ch]; print('would-be score drop where changed, ramps only: mean %.3f max %.3f; mean over all intersections %.5f'%(np.mean(hyp),max(hyp),sum(hyp)/len(I)))
sci={f['properties']['intersection_id'] for f in sc}; print('scored intersections affected',[(i,ch[i]) for i in ch if i in sci])
touch={cid[mem[l][0]] for l in rem if mem[l]}; print('scored intersections holding a cluster with a removed copy',sorted({t[0] for t in touch}&sci-{None}))
sst={f['properties']['street_edge_id'] for f in S if f['properties']['score'] is not None}; print('audited streets with removed copies not at an intersection',[t for t in touch if t[0] is None and t[1] in sst])
print('regions with removed labels',collections.Counter(r['region_name'] for r in R if r['label_id'] in rem).most_common(6))
