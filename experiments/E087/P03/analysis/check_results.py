"""Cross-check E87-P3 published counts and diagnose paired changes without rerunning policies."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[1]
out=root/'analysis'
def read(p): return json.loads(p.read_bytes())
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def get(p):
    d=read(p)
    s=d['summary']
    assert s['radius']==.3 and s['seed']==771 and s['link']['packets']==s['cycles']*10
    assert s['min_static_gap']>=s['buffer'] and s['min_centre_distance']>=.6
    assert len(d['logs'])==s['cycles'] and (s['cycles']==80 or len(s['events'])==2)
    assert (p.parent/'motion.npz').stat().st_size
    veto=sum(s['vetoes'].get(i,0) for i in ['P0','P1'])
    captures=len(s['events'])
    return dict(arm=s['arm'][:2],case=s['case'],map_hash=s['map_hash'],case_seed=s['case_seed'],sha=s['checkpoint_sha256'],first=int(captures>0),double=int(captures==2),clean=int(captures==2 and not veto),veto=veto,cycles=s['cycles'],time_s=s['events'][-1]['time'] if captures==2 else 80,policy_pct=100*sum(s['choices'][i].get('policy',0) for i in ['P0','P1'])/(2*s['cycles']))
external=[]
panel=None
for step in [10000,30000,100000]:
    folder=root/'validation'/str(step)
    assert read(folder/'progress.json')['done']==300
    for a,m in sorted(read(folder/'scores.json').items()):
        arm,seed,idx=a.split('_')
        digest=hashlib.sha256((root/arm/seed/('policy_'+idx+'.pt')).read_bytes()).hexdigest()
        with ThreadPoolExecutor(6) as pool:
            rows=list(pool.map(get,sorted((folder/'P1-local-disc-common-v1'/a).glob('*/run.json'))))
        assert len(rows)==50 and all(r['arm']==arm and r['sha']==digest for r in rows)
        pairs={(r['case'],r['map_hash'],r['case_seed']) for r in rows}
        if panel is None: panel=pairs
        assert pairs==panel and len(pairs)==50
        assert {k:sum(r[k] for r in rows) for k in m}==m
        external.extend(dict(budget=step,**r) for r in rows)
        if arm=='A5' or step==100000:
            print(step,arm,m,'veto games',sum(r['veto']>0 for r in rows),'policy',round(np.mean([r['policy_pct'] for r in rows]),1),'time',round(np.mean([r['time_s'] for r in rows]),2),'by map', [sum(r['double'] for r in rows[i:i+10]) for i in range(0,50,10)])
save('external.csv',external)
data=defaultdict(dict)
for group in ('safety480','expand05'):
    for r in csv.DictReader((root/group/'pairs.csv').open()):
        a,k=r['arm'],r['key']
        if k in data[a]: assert data[a][k]==r
        data[a][k]=r
assert len(data['B2'])==480 and all(d.keys()==data['B2'].keys() for d in data.values())
assert not ({x[1] for x in panel}&{r['map_hash'] for r in data['B2'].values()})
def check(job):
    a,k=job
    path=(root.parent/'B2_600_v2'/'episodes' if a=='B2' else root/'runs'/a)/k/'run.json'
    d=read(path)
    s=d['summary']
    r=data[a][k]
    assert s['map_hash']==r['map_hash'] and int(r['case_seed'])==s['case_seed']
    assert int(r['double'])==int(len(s['events'])==2)
    capt={f"E{e['evader']}":e['time'] for e in s['events']}
    n=Counter(dict(vetos=0,static=0,teammate=0,evader=0,captured_car=0,pre=0,post=0))
    for t in d['logs']:
        for i in t['vetoed']:
            if i not in ('P0','P1'):continue
            z=t['conflicts'][i]
            n['vetos']+=1
            n['static']+=int('static' in z)
            n['teammate']+=int(any(x in z for x in ('P0','P1')))
            n['evader']+=int(any(x in z for x in ('E0','E1')))
            n['captured_car']+=int(any(j in z and capt[j]<=t['cycle'] for j in capt))
            n['post' if capt and min(capt.values())<=t['cycle'] else 'pre']+=1
    assert n['vetos']==int(r['p_vetoes'])
    return dict(arm=a,key=k,**n)
with ThreadPoolExecutor(6) as pool:
    records=list(pool.map(check,[(a,k) for a,d in data.items() for k in sorted(d)]))
save('veto_sources.csv',records)
for a,d in data.items():
    print(a,{k:sum(r[k] for r in records if r['arm']==a) for k in list(records[0])[2:]})
    early=[r for r in d.values() if int(r['first']) and float(r['first_s'])<=30]
    print('first capped time',np.mean([float(r['first_s']) for r in d.values()]), 'early', len(early),sum(int(r['double']) for r in early),'first both by30',
    Counter((int(data['B2'][k]['double']),int(r['double'])) for k,r in d.items() if max(float(data['B2'][k]['first_s']),float(r['first_s']))<=30))
    print('among B2 clean wins, lost',sum(int(data['B2'][k]['p_clean_double']) and not int(r['double']) for k,r in d.items()),'veto games',sum(int(r['p_veto_case']) for r in d.values()),'post single only',sum(int(r['first'])-int(r['double']) for r in d.values()))
