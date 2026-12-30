"""Find the first change in the executed 100 Hz pursuer trajectories and match historical teachers."""
import json,csv,numpy as np
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
out=Path(__file__).resolve().parent
root=out.parent
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
d={r['case']:r for r in csv.DictReader((out/'external.csv').open()) if r['arm']=='A5' and int(r['budget'])==100000}
ref=[]
for i in range(50):
    with np.load(root.parent/'rebuild_5hz_v1'/'data'/f'{i:05}.npz') as f:
        t=json.loads(str(f['meta']))
    r=d[t['case']]
    assert r['map_hash']==t['map_hash'] and int(r['case_seed'])==t['case_seed']
    assert t['radius']==.3 and t['requested_cycles']==80 and t['seed']==771 and t['link']['packets']==t['cycles']*10
    v=sum(t['vetoes'].get(a,0) for a in ('P0','P1'))
    ref.append(dict(case=t['case'],teacher_first=int(bool(t['events'])),teacher=int(len(t['events'])==2),teacher_clean=int(len(t['events'])==2 and not v),teacher_veto=v,A5=int(r['double']),A5_clean=int(r['clean'])))
save('teacher_A5.csv',ref)
print('set8 vs A5',Counter((r['teacher'],r['A5']) for r in ref),sum(r['teacher_clean'] for r in ref))
def diff(k):
    b=root.parent/'B2_600_v2'/'episodes'/k
    s=root/'runs'/'S9'/k
    x,y=[json.loads((p/'run.json').read_bytes()) for p in (b,s)]
    u,v=[r['summary'] for r in (x,y)]
    assert u['checkpoint_sha256']==v['checkpoint_sha256'] and u['case_seed']==v['case_seed']
    n,m=len(u['events']),len(v['events'])
    r=dict(key=k,outcome='loss' if n==2 and m!=2 else 'gain' if n!=2 and m==2 else 'both' if n==2 else 'neither',B2_caps=n,S9_caps=m,B2_veto=sum(u['vetoes'].get(p,0) for p in ('P0','P1')),S9_veto=sum(v['vetoes'].get(p,0) for p in ('P0','P1')),cycle='',before_first='',car='',B2_choice='',S9_choice='',B2_veto_now='',S9_veto_now='',S9_static='',S9_vehicles='',same_request='')
    with np.load(b/'motion.npz') as f,np.load(s/'motion.npz') as g:
        l=100*min(u['cycles'],v['cycles'])+1
        a=f['history'][:l,2:,0];z=g['history'][:l,2:,0]
        tick,car=np.nonzero(np.max(np.abs(a-z),axis=-1)>1e-9)
    if len(tick):
        i=int((tick[0]-1)//100)
        p=f'P{car[0]}'
        h,j=x['logs'][i],y['logs'][i]
        a,z=h['local'][p],j['local'][p]
        r.update(cycle=i,car=p,before_first=int(not u['events'] or i<u['events'][0]['time']),B2_choice=a['choice'],S9_choice=z['choice'],B2_veto_now=int(p in h['vetoed']),S9_veto_now=int(p in j['vetoed']),S9_static=z['rejected']['static'],S9_vehicles=z['rejected']['vehicles'],same_request=int(np.allclose(a['requested'],z['requested'],rtol=0,atol=1e-9)))
    return r
keys=sorted({r['key'] for r in csv.DictReader((root/'safety480/pairs.csv').open())})
with ThreadPoolExecutor(8) as pool:
    records=list(pool.map(diff,keys))
save('B2_S9.csv',records)
for a in ('gain','loss','both','neither'):
    rows=[r for r in records if r['outcome']==a]
    print(a,len(rows),'before first',Counter(r['before_first'] for r in rows),'same request',Counter(r['same_request'] for r in rows),'B2 veto now',Counter(r['B2_veto_now'] for r in rows),'S9 caps',Counter(r['S9_caps'] for r in rows),'no S9 veto',sum(not r['S9_veto'] for r in rows),'choices',Counter((r['B2_choice'],r['S9_choice']) for r in rows).most_common(5))
