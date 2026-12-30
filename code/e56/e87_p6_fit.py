"""Fit one P6 replica on TITAN, using the same simulation-map split as P5."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import e87_p4_value as value
from e87_r_maps import OUT as TRAIN,read,sha,write

ROOT=TRAIN.parent/'parallel6'
SEEDS=(771,772,773)
SPLIT=875099
VARIANTS=('V3','V3short','V3team','V3mask')
def arms(mode):
    assert mode in ('fixed','dynamic')
    return [v+('fix' if mode=='fixed' else '') for v in VARIANTS]
def dataset(arm,stage):
    return ROOT/'inputs'/stage/arm
def output(arm,stage,seed):
    dest=ROOT if stage=='full' else ROOT/stage
    return dest/'models'/arm/str(seed)
def fit(arm,stage,seed):
    base=dataset(arm,stage)
    data=base/'dataset.npz'
    meta=read(base/'ready.json')
    assert arm in arms(meta['mode']) and meta['arm']==arm
    assert meta['stage']==stage and meta['sha']==sha(data)
    assert stage in ('preview','full') and meta['states']==(20000 if stage=='full' else 2000)
    assert meta['fit_code']==sha(Path(__file__)) and meta['split']==SPLIT
    assert seed in SEEDS and torch.cuda.is_available()
    assert sha(TRAIN/'schedule.json')==meta['schedule']
    layouts=np.unique([c['map_hash'] for c in read(TRAIN/'schedule.json')[50:]])
    assert len(layouts)==5000
    held=np.random.default_rng(SPLIT).permutation(layouts)[:1000]
    def partition(maps):
        assert np.isin(maps,layouts).all() and len(maps)==meta['states']
        valid=np.isin(maps,held)
        return ~valid,valid
    dst=output(arm,stage,seed)
    config=dict(seed=seed,arm=arm,stage=stage,split=SPLIT,pipeline=meta['pipeline'],source=meta['source'])
    with patch.object(value,'SEED',seed),patch.dict(value.CONFIG,**config),patch.object(value,'_partition',partition):
        proof=value.fit(data,dst,'cuda')
        value.load_ranker(dst/'model.pt')
        assert read(dst/'metrics.json')['config']==value.CONFIG
        write(dst/'protocol.json',dict(**config,dataset=meta['sha'],fit_code=meta['fit_code'],
              ready=sha(base/'ready.json'),device=torch.cuda.get_device_name(),model=sha(dst/'model.pt')))
    print(stage,arm,seed,proof,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fit(sys.argv[1],sys.argv[2],int(sys.argv[3]))
