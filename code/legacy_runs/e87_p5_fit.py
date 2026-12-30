"""Keep a fixed map split across the preview, full-data replicas and prior seeds."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
import e87_p4_value as value
from e87_r_maps import OUT,read,sha,write
ROOT=OUT.parent/'parallel5/value'

def fit(stage,seed):
    base=ROOT if stage=='full' else ROOT/'preview'
    data=base/'dataset.npz'
    meta=read(base/'ready.json')
    assert meta['sha']==sha(data) and meta['stage']==stage and meta['fit_code']==sha(Path(__file__))
    assert seed in (771,772,773) and stage in ('preview','full') and torch.cuda.is_available()
    assert meta['states']==(20000 if stage=='full' else 2000)
    schedule=read(OUT/'schedule.json')
    assert sha(OUT/'schedule.json')==meta['schedule']
    layouts=np.unique([c['map_hash'] for c in schedule[50:]])
    assert len(layouts)==5000
    # Identical validation maps for all fits. Source worlds and holdout identities stay on the host.
    held=np.random.default_rng(875099).permutation(layouts)[:1000]
    def partition(maps):
        assert np.isin(maps,layouts).all() and len(maps)==meta['states']
        valid=np.isin(maps,held)
        return ~valid,valid
    dst=base/'fit'/str(seed)
    with patch.object(value,'SEED',seed),patch.dict(value.CONFIG,seed=seed),patch.object(value,'_partition',partition):
        proof=value.fit(data,dst,'cuda')
        value.load_ranker(dst/'model.pt')
        write(dst/'protocol.json',dict(stage=stage,seed=seed,split_seed=875099,fit_code=sha(Path(__file__)),
                         dataset=meta['sha'],source_manifest=meta['manifest'],device=torch.cuda.get_device_name()))
    print(stage,seed,proof,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fit(sys.argv[1],int(sys.argv[2]))
