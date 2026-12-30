"""Compare demonstration outcomes on Titan. Run in rebuild_5hz_v1, with archived menus available."""
import json, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np

def compare(i):
    c=cases[i]
    case=Path('../../..')/c['path']
    assert hashlib.sha256(case.read_bytes()).hexdigest()==c['sha']
    with np.load(case.parent.parent/'menus'/(c['case']+'.npz')) as f:
        before=int(int(f['captures'])==2) if 'captures' in f else int(bool(f['double']))
    with np.load(f'data/{i:05d}.npz') as f:
        s=json.loads(str(f['meta']))
    assert s['case']==c['case'] and s['index']==i and s['map_hash']==c['map_hash']
    assert s['run']==stamp and s['link']['packets']==s['cycles']*10
    n=len(s['events'])
    changed=sum(s['cycles']-s['choices'][j].get('policy',0) for j in ['P0','P1'])
    v=sum(s['vetoes'].get(j,0) for j in ['P0','P1'])
    return before,n==2,n>=1,not v and n==2,n==1 and s['events'][0]['time']<=30,s['cycles'],changed,v

if __name__=='__main__':
    cases=json.loads(Path('schedule.json').read_text())
    stamp=hashlib.sha256(Path('teacher.json').read_bytes()).hexdigest()
    assert len(cases)==50050
    with ProcessPoolExecutor(12) as pool:
        arr=np.array(list(pool.map(compare,range(len(cases)),chunksize=100)),dtype=int)
    out={}
    for k in [0,5000,20000,50000]:
        a=arr[50:50+k] if k else arr[:50]
        vals=dict(zip(('point_win','disc_win','disc_first','disc_clean','disc_early_miss','cycles','replace','veto'),a.sum(0).tolist()))
        vals.update(n=len(a),gain=int((a[:,1]>a[:,0]).sum()),lost=int((a[:,1]<a[:,0]).sum()))
        out[str(k) if k else 'valid']=vals
    print(json.dumps(out,indent=2))
