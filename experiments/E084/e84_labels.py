"""Recover all paired outcomes from archived training/validation branches on primary."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e84_data import *
from e81_models import OLD
def labels(split):
    with np.load(OLD/f'B_{split}.npz') as f:
        orig=f['y']
    rows=[]
    for c in cases(split):
        with np.load(m.OUT/split/'menus'/(c['case']+'.npz')) as f:
            won=bool(f['double']);length=len(f['h'])//2
            for t,i,*js in f['groups']:
                vals=[[int(won and length<=int(t)+dt) for dt in (10,20,40,80)]]
                for k in range(1,8):
                    q=e.read(m.branch_path(c,split,t,k))
                    assert q['actions'][i]==js[k//2] and q['actions'][1-i]==js[4+k%2]
                    vals.append([int(q['captures']==2 and q['double']<=int(t)+dt) for dt in (10,20,40,80)])
                rows.append(vals)
    y=np.array(rows,dtype='f').reshape(-1,4,2,4)
    np.testing.assert_array_equal(y[:,:,:,-1],orig)
    if split=='train':
        for p in (PREV/'branches').glob('*_0.json'):
            i=int(p.stem.split('_')[0])
            for k in range(8):
                q=e.read(p.with_name(f'{i}_{k}.json'))
                y[i,k//2,k%2]+=[int(q['captures']==2 and q['double']<=q['t']+dt) for dt in (10,20,40,80)]
            y[i]/=2
    archive(OUT/'labels'/f'{split}.npz',y=y,original=orig)
    print(split,y.shape)
if __name__=='__main__':
    for split in ('valid','train'):labels(split)
