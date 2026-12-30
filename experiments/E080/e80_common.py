"""E80. Reuse E79 maps, splits, geometry and opponent. No writes to E79."""
import os
from pathlib import Path
import numpy as np
import torch
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e79_comm as m
from e79_comm import e,a,SEEDS
from experiment_paths import output as experiment_output

OUT = experiment_output("E080", historical=True)
OUT.mkdir(parents=True,exist_ok=True)
D_KINDS=('control','gate','attention','temporal','dual','drop','predict')
B_KINDS=('add','joint','transformer','cross','graph','contribution')
C_KINDS=('mlp','gru','temporal','mixture','attention')

from e80_gpu import select as device

def check_splits():
    seen=set()
    for split,count in [('train',250),('valid',50),('test',200)]:
        cs=m.cases(split)
        keys={c['map_hash'] for c in cs}
        assert not keys & seen and len(keys)*10==count and len(cs)==count
        assert len(set(c['case'] for c in cs))==count
        seen.update(keys)
        for c in cs:
            assert e.b.map_key(e.read(Path(c['path']))['map'])==c['map_hash']
    return len(seen)


def menus(split):
    assert split in ('train','valid')
    for c in m.cases(split):
        with np.load(m.OUT/split/'menus'/(c['case']+'.npz')) as f:
            h,x,n,j=(f[k] for k in ('h','x','n','j'))
            assert len(h)%2==0 and np.isfinite(h).all() and np.isfinite(x).all()
            assert (j<n).all() and ((j>=0)==(n>0)).all()
            # Verify the source of the position in the received packet.
            for t in range(1,len(h)//2):
                r=2*t
                sent=r-2*(1 if t%2 else 2)
                xy=h[r:r+2,-1,256:258]+h[r:r+2,-1,258:260]
                if not np.allclose(xy,h[sent:sent+2,-1,256:258][::-1],atol=2e-6):
                    raise ValueError((split,c['case'],t,'peer position'))
            yield c,h,x,n,j,f['groups'],int(f['double'])


def step(net,opt,loss):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
    opt.step()


def publish(group,kind,seed,net,info):
    p=OUT/group
    p.mkdir(exist_ok=True)
    tag=f'{kind}_{seed}'
    e.chunks.atomic(net.state_dict(),p/(tag+'.pt'))
    e.save(p/(tag+'.json'),info)
    print(group,tag,info,flush=True)
