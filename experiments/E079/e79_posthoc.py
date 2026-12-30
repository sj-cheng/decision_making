"""Exploratory paired audit of E79. No changes to simulation or model outputs."""
from pathlib import Path
import sys
import json
from itertools import combinations
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from experiment_paths import output as experiment_output

root = experiment_output("E079")
def read(p):return json.loads(p.read_text())
def audit(path):
    with np.load(path) as f:
        groups=f['groups']
        win=int(f['double'])
        j=f['j']
    out=[]
    for t,i,*ids in groups.tolist():
        y=[win]
        for k in range(1,8):
            r=read(path.parent.parent/'branches'/path.stem/f'{t}_{k}.json')
            assert r['t']==t and r['k']==k and r['actions'][i]==ids[k//2] and r['actions'][1-i]==ids[4+k%2]
            y.append(int(r['captures']==2))
        assert j[2*t+i]==ids[0] and j[2*t+1-i]==ids[4]
        out.append(y)
    return out
def results(path):
    rows=[read(path/(c['case']+'.json')) for c in cs]
    assert all(r['case']==c['case'] and r['layout']==c['layout'] and r['arm']+'_p'+str(r['period'])==path.name for c,r in zip(cs,rows))
    return np.array([[r['captures']==2,r['first'],r['collisions']] for r in rows])
cs=read(root/'test/cases.json')
with ThreadPoolExecutor(12) as pool:
    for split in ['train','valid']:
        y=np.array(sum(pool.map(audit,sorted((root/split/'menus').glob('*.npz'))),[])).reshape(-1,4,2)
        z=y.sum(2)
        diff=y.max((1,2))!=y.min((1,2))
        flip=((y[:,:,0]>y[:,:,1]).any(1)&(y[:,:,0]<y[:,:,1]).any(1))
        orig=y[:,0,0]
        print(split,len(y),'mixed',diff.sum(),'strict flip',flip.sum(),'same average all four', (z.max(1)==z.min(1)).sum(),'mixed but tied',((z.max(1)==z.min(1))&diff).sum(),'rescuable',((orig==0)&diff).sum(),'by self',((orig==0)&(y[:,:,0].max(1)>0)).sum(),'only both',((orig==0)&diff&(y[:,:,0].max(1)==0)&(y[:,0,:].max(1)==0)).sum())
    dirs=sorted((root/'results').glob('*'))
    data={p.name:r for p,r in zip(dirs,pool.map(results,dirs))}
print('arms',len(data),'collisions',sum(v[:,2].sum() for v in data.values()))
layouts=np.array([c['layout'] for c in cs])
def ci(d):
    maps=np.array([d[layouts==i].mean() for i in range(20)])
    return np.round(np.quantile(np.random.default_rng(79).choice(maps,(20000,20)).mean(1),[.025,.975])*100,2)
def avg(tag):return np.mean([data[f'{tag}_{s}_p2'][:,0] for s in (771,772,773)],0)
b=data['set8_p2'][:,0]
zero=data['set8_p0'][:,0]
for k in ('residual','set','gru','temporal','terminal','pair','iql','conservative','tracks','next'):
    a=avg('archive_'+k)
    e=avg('expanded_'+k)
    print(k,round(a.mean()*100,2),round(e.mean()*100,2),ci(e-a),ci(e-b))
for k in ('il','local','team'):
    m=avg(k)
    print(k,m.mean(),ci(m-b),ci(m-zero),ci(m-avg('il')))
for p in (1,2,4):
    r=data[f'set8_p{p}']
    pick=(data['set8_p0'][:,1]<=40)&(r[:,1]<=40)
    print(p,ci(zero-r[:,0]),pick.sum(),zero[pick].sum(),r[pick,0].sum())
print('best PPO vs zero',ci(data['team_772_p2'][:,0]-zero))
