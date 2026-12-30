"""Check E code paths against frozen logs. No optimizer updates, new episodes or checkpoints."""
import argparse
from unittest.mock import patch
from pathlib import Path
import sys

_CRUISE = Path(__file__).resolve().parents[2] / "code" / "legacy_runs"
sys.path.insert(0, str(_CRUISE))

from e80_e import SEEDS,torch,actor,fit,methods,policy,samples,ckpt,old,device


def check(dev='cpu'):
    torch.set_num_threads(1)
    s=SEEDS[0]
    assert set(methods(1))=={4,5,6,9,10,11,12}
    assert set(methods(7))==set(range(7,13))
    assert all(len(old.starts(i))==48 for i in range(1,25))
    for i in (2,3,7,8):
        assert ckpt(i,s,6).exists()
    for i in (4,5,6,7,8,9,10,11,12):
        # Exercise backward on the selected backend without changing checkpoints.
        arrays=samples(4,s,1,limit=2)
        if i in (6,10):
            mock=policy(i).eval()
            h,x,n,j,lp,ret,teacher=[torch.from_numpy(z) for z in arrays]
            with torch.no_grad():
                valid=torch.where((n>1)&(j>=0))[0]
                z=mock(h[valid],x[valid,:8],torch.arange(8)[None]<n[valid,None])
                lp[valid]=torch.distributions.Categorical(logits=z).log_prob(j[valid]).to(lp.dtype)
            with patch('e80_e.actor',return_value=mock):fit(i,s,1,arrays,dev,True)
        elif i in (7,8):
            net=actor(i,s,6)
            h,x,n,j,lp,ret,teacher=[torch.from_numpy(z) for z in arrays]
            with torch.no_grad():
                valid=torch.where((n>1)&(j>=0))[0]
                z=net(h[valid],x[valid,:8],torch.arange(8)[None]<n[valid,None])
                lp[valid]=torch.distributions.Categorical(logits=z).log_prob(j[valid]).to(lp.dtype)
            fit(i,s,7,arrays,dev,True)
        else:fit(i,s,1,arrays,dev,True)
        print('checked',i,dev,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',action='store_true')
    args=parser.parse_args()
    if args.gpu and device()!='cuda':
        parser.error('GPU check requires an available CUDA device')
    check('cuda' if args.gpu else 'cpu')
