from pathlib import Path
from collections import defaultdict
import csv,numpy as np
out=Path(__file__).resolve().parent
root=out.parent
panels=defaultdict(dict)
for f in ['safety480/combined','expand05/combined','../followup_v1/search_expand_v1/combined']:
    for r in csv.DictReader((root/f/'pairs.csv').open()):
        if not r['key'].startswith('771_'):continue
        k=(r['key'],r['map_hash'],r['case_seed'])
        panels[r['arm']][k]=r
ref=panels['B2-common']
assert len(ref)==200
for a,p in panels.items():
    assert p.keys()==ref.keys()
    print(a,len(p),*(sum(int(r[j]) for r in p.values()) for j in ['first','double','p_clean_double','p_veto_case','p_vetoes','cycles']))
def paired(a,b,p,q,m):
    assert p.keys()==q.keys()
    maps=defaultdict(list)
    for k in p:
        maps[k[1]].append(int(p[k][m])-int(q[k][m]))
    assert len(maps)==20 and len(set(len(r) for r in maps.values()))==1
    x=np.array([np.mean(maps[k]) for k in sorted(maps)])
    s=np.random.default_rng(87031).integers(20,size=(50000,20))
    return dict(a=a,b=b,n=len(p),metric=m,delta_pp=round(x.mean()*100,2),lo=round(np.percentile(x[s].mean(1)*100,2.5),2),hi=round(np.percentile(x[s].mean(1)*100,97.5),2))
data=defaultdict(dict)
for f in ['safety480','expand05']:
    for r in csv.DictReader((root/f/'pairs.csv').open()):
        data[r['arm']][r['key'],r['map_hash'],r['case_seed']]=r
rows=[]
for a,b,table in [('B2','B2-common',panels),('S9','safe05',data),('S9','B2',data),('safe05','B2',data)]:
    for m in ['double','p_clean_double','p_veto_case']:
        r=paired(a,b,table[a],table[b],m)
        print(r)
        rows.append(r)
with (out/'paired.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
import json
from collections import Counter
hashes=set()
sourceA=root.parent/'followup_v1/P1/P1-local-disc-common-v1/B2-common'
sourceB=root.parent/'B2_600_v2/episodes'
totals=Counter()
for key,m,seed in ref:
    a,b=[json.loads((p/key/'run.json').read_bytes())['summary'] for p in [sourceA,sourceB]]
    assert a['checkpoint_sha256']==b['checkpoint_sha256'] and a['seed']==b['seed']==771
    hashes.add(a['checkpoint_sha256'])
    assert a['map_hash']==b['map_hash']==m and str(a['case_seed'])==str(b['case_seed'])==seed
    assert a['radius']==b['radius']==.3 and all(s['link']['packets']==10*s['cycles'] for s in [a,b])
    totals[(len(a['events']),len(b['events']))]+=1
print(hashes,totals)
