import json,sys,os,time,hashlib,gzip,urllib.request
UA={'User-Agent':'sidewalk-auto-labeler vancouver_dups (+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)'}
def get(u): return urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=280).read()
cs=json.loads(get('https://sidewalk-richmond.cs.washington.edu/v3/api/cities?utm_source=team')); cs=cs.get('cities',cs)
U={c['city_id']:c['url'] for c in cs}
J=[('vancouver_ai','vancouver-wa','rawLabels?labelSource=ai&filetype=csv'),('vancouver_votes','vancouver-wa','validations?labelType=CurbRamp&filetype=csv'),
('vancouver_clusters','vancouver-wa','labelClusters?labelType=CurbRamp&includeRawLabels=true&filetype=geojson'),('vancouver_human','vancouver-wa','rawLabels?labelSource=human&labelType=CurbRamp&filetype=csv'),
('richmond_ai','richmond-va','rawLabels?labelSource=ai&filetype=csv'),('laurens_ai','laurens-ia','rawLabels?labelSource=ai&filetype=csv'),('juneau_ai','juneau-ak','rawLabels?labelSource=ai&filetype=csv')]
for n,c,q in J:
    if os.path.exists(n+'.gz'): continue
    try:
        b=get(f'{U[c]}/v3/api/{q}&utm_source=team'); gzip.open(n+'.gz','wb').write(b); print(n,len(b),hashlib.sha256(b).hexdigest()[:16],b[:300] if 'cluster' in n else '',flush=True)
    except Exception as e: print(n,'ERR',e,getattr(e,'read',lambda:b'')()[:200],flush=True)
    time.sleep(2)
