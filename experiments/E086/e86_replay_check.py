"""Reproduce a completed E86 rollout into memory. No writes to experiment folders."""
import time,sys,torch,numpy as np
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e86_partial as ep
import e86_rl as rl
from e86_accel import enable
def run(seed,mode,arm,which):
    torch.set_num_threads(1)
    if arm=='last2':
        net,_=ep.r.teacher(seed)
        net.to(ep.D)
        actor=ep.deepcopy(ep.tail(net)).eval()
        w=ep.r.load(ep.OUT/str(seed)/'latest.pt')
        actor.load_state_dict(w['actor'])
        k=w['k']+1
        cases=ep.r.training_cases()[(k-1)*24:k*24]
        path=lambda c:ep.OUT/str(seed)/(c['case']+'.npz')
        def play(c):return ep.collect(net,actor,seed,k,c,80)
    else:
        k=max(int(p.stem) for p in rl.folder(arm,seed).glob('*.pt'))+1
        cases=[rl.cases('train')[i] for i in np.random.default_rng(86000+k-1).choice(250,32,replace=False)]
        path=lambda c:rl.path(arm,seed,k,c)
        got={}
        rl.archive=lambda p,**args:got.update(args)
        def play(c):
            rl.play((arm,seed,k,c))
            return got
    rows=[]
    for c in cases:
        if path(c).is_file():
            with np.load(path(c)) as f:rows.append((c,dict(f)))
    rows.sort(key=lambda r:len(r[1]['ret']))
    c,ref=rows[which]
    print(arm,seed,mode,'batch',k,c['case'],len(ref['ret']),time.ctime())
    with enable(mode):
        t=time.time()
        z=play(c)
        if arm!='last2' and not np.array_equal(z['a'],ref['a']):
            print('replay with warm policy cache')
            z=play(c)
        for key in ref:np.testing.assert_array_equal(ref[key],z[key])
        print('exact archived rollout',time.time()-t,time.ctime())
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
