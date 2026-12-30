"""Rerun all old and new weights on identical 5 Hz validation states. No training."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code" / "legacy_runs"))

from e87_r_eval import actor,OUT,PLAN,SEEDS,source
from e87_r_fit import part
import numpy as np
import torch
import json

@torch.inference_mode()
def main():
    x=part('valid')
    idx=torch.where(x[:,433]>=4)[0]
    t=x[idx,432].long()
    lag=torch.arange(3,-1,-1)
    h=x[idx[:,None]-2*lag*(t[:,None]>=lag),:432]
    y=(x[idx+8,256:258]-x[idx,256:258])*10
    assert (h[:,-1,-1]==0).all() and len(torch.where(x[:,432]==0)[0])==100
    known=h[:,-1,276]==1
    result={}
    for a in ('oldA4','oldA7','oldB1',*PLAN):
        rows=[]
        for s in SEEDS:
            net,_=actor(a,s)
            ck=torch.load(source(a,s),map_location='cpu',weights_only=True)
            pred=torch.cat([net(b) for b in h.split(512)])
            loss=float(torch.nn.functional.smooth_l1_loss(pred,y))
            if a in PLAN:
                np.testing.assert_allclose(loss,ck['val'],atol=.00001)
            d=(pred-y).norm(dim=-1)
            rows.append(dict(seed=s,it=ck['it'],loss=loss,error=float(d.mean()),pre=float(d[~known].mean()),
                post=float(d[known].mean()),norm=float(pred.norm(dim=-1).mean())))
        metrics={k:float(np.mean([r[k] for r in rows])) for k in ['loss','error','pre','post','norm']}
        print(a,metrics,flush=True)
        result[a]=dict(metrics,details=rows)
    (OUT/'analysis/prediction.json').write_text(json.dumps(dict(n=len(idx),actual_norm=float(y.norm(dim=-1).mean()),arms=result),indent=2))
if __name__=='__main__':
    main()
