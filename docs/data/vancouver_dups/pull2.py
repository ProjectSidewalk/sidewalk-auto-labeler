import gzip,time,hashlib,urllib.request
UA={'User-Agent':'sidewalk-auto-labeler vancouver_dups (+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)'}
B='https://sidewalk-vancouver.cs.washington.edu/v3/api/'
for n,q in [('edits','labelEdits?filetype=csv'),('as_inter','accessScoreIntersections?filetype=geojson'),('as_streets','accessScoreStreets?filetype=geojson'),('as_regions','accessScoreRegions?filetype=geojson'),
 ('stats','overallStats?x=1'),('cards','labelCards?labelType=CurbRamp'),('clusters_all','labelClusters?filetype=geojson'),('human_all','rawLabels?labelSource=human&filetype=csv'),('dataset','dataset?x=1'),('as_config','accessScoreConfig?x=1')]:
    try:
        b=urllib.request.urlopen(urllib.request.Request(B+q+'&utm_source=team',headers=UA),timeout=170).read()
        gzip.open('v_'+n+'.gz','wb').write(b); print('==',n,len(b),hashlib.sha256(b).hexdigest()[:16],b[:900 if n not in('stats','dataset') else 2500].decode(errors='replace'),flush=True)
    except Exception as e: print('==',n,'ERR',e,getattr(e,'read',lambda:b'')()[:300],flush=True)
    time.sleep(1)
