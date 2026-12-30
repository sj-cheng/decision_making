"""Offline only. Preserve candidate features and replay labels, perturb only peer_age."""
import sys
import json
import hashlib
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from inspect_results import ROOT, OUT
sys.path.insert(0, str(ROOT/'snapshot/code/e56'))
from e87_p4_value import load_ranker, FEATURE_NAMES, _compare


@torch.inference_mode()
def probe():
    folder=ROOT.parents[2]/'parallel5/value/fit'
    dataset=ROOT/'inputs/dataset.npz'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert FEATURE_NAMES[30:32]==('peer_present','peer_age')
    with np.load(dataset) as data:
        x,y,valid,maps=[data[k] for k in ('x','y','valid','maps')]
    assert np.all(x[:,:,31][valid]==np.float32(.2)*x[:,:,30][valid])
    print('dataset states',len(x),'valid',valid.sum(),'packet',int(x[valid][:,30].sum()))
    rows=[]
    for seed in (771,772,773):
        path=folder/str(seed)
        metadata=json.loads((path/'metrics.json').read_text())
        proof=json.loads((path/'done.json').read_text())
        f=path/'model.pt'
        assert sha(f)==proof['model_sha256'] and proof['dataset_sha256']==sha(dataset)
        assert sha(path/'metrics.json')==proof['metrics_sha256']
        if seed==771:assert sha(f)==sha(ROOT/'inputs/V2.pt')
        net=load_ranker(f) if seed==771 else load_other(f,seed)
        held=np.isin(maps,metadata['validation']['maps']) & (valid.sum(1)>=2)
        pred=net(torch.tensor(x[held])).numpy()
        summary=_compare(x[held],y[held],valid[held],pred)['V1']
        for k,v in summary.items():assert abs(v-metadata['comparison']['V1'][k])<1e-6
        use=held & np.all((x[:,:,30]==1)|~valid,axis=1)
        subset=x[use].copy()
        ok=valid[use]
        value=y[use]
        best=np.where(ok,value,-np.inf).max(1)
        step=np.arange(len(best))
        for age in (.2,.1,.4,.6,1.0):
            batch=subset.copy()
            batch[:,:,31][ok]=age
            scores=net(torch.tensor(batch)).numpy()
            leaders=(scores==np.where(ok,scores,-np.inf).max(1,keepdims=True)) & ok
            chosen=np.where(leaders,batch[:,:,0],np.inf).argmin(1)
            if age==.2:base=chosen
            z=(age-float(net.mean[31]))/float(net.std[31])
            rows.append(dict(seed=seed,seconds=age,z_raw=z,z_clipped=np.clip(z,-6,6),
                             states=len(best),maps=len(set(maps[use])),changed=int((base!=chosen).sum()),
                             changed_frac=float((base!=chosen).mean()),
                             regret=float((best-value[step,chosen]).mean()),
                             top1=float((best-value[step,chosen]<=1e-6).mean()),
                             goal_progress=float(batch[step,chosen,16].mean()),
                             step_length=float(np.linalg.norm(batch[step,chosen,6:8],axis=-1).mean())))
    results=pd.DataFrame(rows)
    results.to_csv(OUT/'age_probe.csv',index=False)
    print(results.round(4).to_string(index=False))


def load_other(f,seed):
    from unittest.mock import patch
    import e87_p4_value as model
    with patch.object(model,'SEED',seed):
        return model.load_ranker(f)


if __name__=='__main__':
    probe()
