"""Vancouver, WA double-sent AI labels: pair table, keep rule, and what removing the extras changes. Offline; reads the *.gz pulls."""
import gzip,csv,io,json,collections,math,datetime as dt,sys
import numpy as np
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform
C='vancouver-wa'; CC=collections.Counter
def rd(n): return list(csv.DictReader(io.StringIO(gzip.open(n+'.gz','rt').read())))
R=rd('vancouver_ai'); HU=[r for r in rd('v_human_all') if r['label_type']=='CurbRamp']
assert len({r['label_id'] for r in R})==len(R)
G=collections.defaultdict(list)
for r in R: G[r['pano_id'],r['pano_x'],r['pano_y']].append(r)
D=[sorted(g,key=lambda r:int(r['label_id'])) for g in G.values() if len(g)>1]
assert len(D)==1357 and all(len(g)==2 for g in D)
V=collections.defaultdict(list)
for v in rd('vancouver_votes'): V[v['label_id']].append(v)
def votes(r): return V.get(r['label_id'],[])
nv=lambda r:len(votes(r)); dec=lambda r:sum(v['validation_result'] in('Agree','Disagree') for v in votes(r))
cm=lambda r:len(json.loads(r['comments'] or '[]'))
aiv=sum(v['validator_type']=='AI' for g in D for r in g for v in votes(r)); print('AI votes on pairs',aiv)
used=set(json.load(open('used_ids.json'))) if len(sys.argv)>1 else set()
CL=json.load(gzip.open('vancouver_clusters.gz'))['features']; mem=collections.defaultdict(list); size={}
for f in CL:
    p=f['properties']; size[p['label_cluster_id']]=p['cluster_size']
    for l in p['labels']: mem[str(l['label_id'])].append(p['label_cluster_id'])
print('pairs with votes on: none/one/both',CC(sum(nv(r)>0 for r in g) for g in D),'votes on the pairs',sum(nv(r) for g in D for r in g))
print('with comments',CC(sum(cm(r)>0 for r in g) for g in D))
def verdict(r):
    c=CC(v['validation_result'] for v in votes(r)); a,b=c['Agree'],c['Disagree']; return 'none' if not nv(r) else 'true' if a>b else 'false' if b>a else 'unsure/tie'
print('verdict pairs',CC(tuple(sorted(map(verdict,g))) for g in D))
both=[g for g in D if all(nv(r) for r in g)]
for g in both: print(' both:',[C+':'+r['label_id'] for r in g],[[v['validation_result'] for v in votes(r)] for r in g])
rows=[]; why=CC()
for a,b in D:
    k=lambda r:(dec(r),nv(r),cm(r),r['label_id'] in used)
    if k(a)!=k(b):
        keep,rem=(a,b) if k(a)>k(b) else (b,a)
        w='decided votes' if dec(a)!=dec(b) else 'any vote' if nv(a)!=nv(b) else 'comment' if cm(a)!=cm(b) else 'used in our data'
    else: keep,rem,w=a,b,'earlier copy'
    why[w]+=1
    rows.append(dict(city=C,keep_label_id=keep['label_id'],remove_label_id=rem['label_id'],pano_id=a['pano_id'],pano_x=a['pano_x'],pano_y=a['pano_y'],reason=w,keep_votes=nv(keep),remove_votes=nv(rem),keep_verdict=verdict(keep),remove_verdict=verdict(rem),remove_comments=cm(rem),needs_human=int(nv(rem)>0),keep_is_earlier=int(keep is a),keep_cluster=';'.join(map(str,mem[keep['label_id']])),remove_cluster=';'.join(map(str,mem[rem['label_id']])),remove_cluster_size=max([size[c] for c in mem[rem['label_id']]] or [0])))
print('rule',why,'earlier kept',sum(r['keep_is_earlier'] for r in rows))
K={(C,r['keep_label_id']) for r in rows}; X={(C,r['remove_label_id']) for r in rows}; assert len(K)==len(X)==1357 and not K&X and K|X=={(C,r['label_id']) for g in D for r in g}
with open('vancouver-wa_pairs.csv','w',newline='') as f:
    w=csv.DictWriter(f,rows[0].keys()); w.writeheader(); w.writerows(sorted(rows,key=lambda r:int(r['keep_label_id'])))
print('votes that would leave with removed copies',sum(r['remove_votes'] for r in rows),'comments',sum(r['remove_comments'] for r in rows))
print('cluster: same',sum(bool(set(r['keep_cluster'].split(';'))&set(r['remove_cluster'].split(';'))-{''}) for r in rows),'keep in none',sum(not r['keep_cluster'] for r in rows),'rem in none',sum(not r['remove_cluster'] for r in rows),'rem in >1',sum(';' in r['remove_cluster'] for r in rows))
print('removed copy cluster size',sorted(CC(r['remove_cluster_size'] for r in rows).items()))
# recluster: server rule
def clus(L):
    out={}
    by=collections.defaultdict(list)
    for r in L:
        if r['correct']=='false' or (r['correct']=='' and r['high_quality_user'].lower()!='true') : continue
        if r['latitude']: by[r['region_id']].append(r)
    n=0; sizes=[]
    for reg,l in by.items():
        l.sort(key=lambda r:int(r['label_id']))
        la=np.radians([float(r['latitude']) for r in l]); lo=np.radians([float(r['longitude']) for r in l])
        if len(l)==1: lab=[1]
        else:
            M=2*6371008.8*np.arcsin(np.sqrt(np.clip(np.sin((la[:,None]-la)/2)**2+np.cos(la)[:,None]*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2,0,1)))
            p=np.unique([r['user_id']+r['pano_id'] for r in l],return_inverse=True)[1]; M[p[:,None]==p]=1.7e308; np.fill_diagonal(M,0)
            lab=fcluster(linkage(squareform(M,checks=False),'complete'),7.5,'distance')
        for r,c in zip(l,lab): out[r['label_id']]=(reg,c)
    return out
base=clus(R+HU); rem={x[1] for x in X}; ded=clus([r for r in R+HU if r['label_id'] not in rem])
sb,sd=CC(base.values()),CC(ded.values()); print('live clusters',len(CL),'recomputed',len(sb),'after removal',len(sd),'diff',len(sb)-len(sd),'%.2f%%'%(100*(len(sb)-len(sd))/len(sb)))
print('labels in clusters',len(base),len(ded),'mean size %.3f -> %.3f'%(np.mean(list(sb.values())),np.mean(list(sd.values()))),'singletons',sum(v==1 for v in sb.values()),sum(v==1 for v in sd.values()))
json.dump({'base':{k:f'{a}:{b}' for k,(a,b) in base.items()},'ded':{k:f'{a}:{b}' for k,(a,b) in ded.items()}},open('recluster.json','w'))
for name,L in(('before',R),('after',[r for r in R if r['label_id'] not in rem])):
    c=CC(r['correct'] for r in L); h=c['true']+c['false']; print(name,len(L),dict(c),'precision %.4f'%(c['true']/h),'share judged %.4f'%(h/len(L)))
