"""Which duplicate labels are inside our own data files (Mac copies)."""
import csv,glob,os,json,collections,re,sys
csv.field_size_limit(10**9)
P=list(csv.DictReader(open('vancouver-wa_pairs.csv'))); tw={}
for r in P: tw[r['keep_label_id']]=r['remove_label_id']; tw[r['remove_label_id']]=r['keep_label_id']
pan={r['pano_id'] for r in P}
H=os.path.expanduser('~/Data/'); seen={}
for d in glob.glob(H+'*'):
    for f in glob.glob(d+'/**/*.csv',recursive=True) if os.path.isdir(d) else []:
        ids={};n=0
        try:
            for r in csv.DictReader(open(f,errors='replace')):
                u=r.get('label_uid') or r.get('uid') or ''
                c,l=(u.split(':')+[''])[:2] if ':' in u else (r.get('city') or '',r.get('label_id') or '')
                if c.startswith('vancouver'):
                    n+=1; ids[l]=(r.get('split') or r.get('round3_split') or r.get('tier') or '',r.get('label_class') or r.get('true') or '')
        except Exception as e: print('ERR',f,e); continue
        if not n: continue
        du={l for l in ids if l in tw}; both={l for l in du if tw[l] in ids}
        key=(n,len(du),len(both),tuple(sorted(collections.Counter(ids[l] for l in du).items())))
        seen.setdefault(key,[]).append(f.replace(H,''))
        if both: print('BOTH',f.replace(H,''),[(l,tw[l],ids[l],ids[tw[l]]) for l in sorted(both)][:6])
for k,v in sorted(seen.items(),reverse=True): print(k,len(v),v[:3])
