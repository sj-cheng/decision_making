"""Preflight the CUDA trainer via disposable P5 fixtures. No P6 models released."""
import tempfile,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import e87_p6_fit as f
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
seed=int(sys.argv[1])
arm='V3maskfix'
fixture=f.ROOT.parent/'parallel5/value/preview/dataset.npz'
with tempfile.TemporaryDirectory(dir='/dev/shm') as t,patch.object(f,'ROOT',Path(t)),patch.dict(f.value.CONFIG,epochs=2):
    base=f.dataset(arm,'preview')
    base.mkdir(parents=True)
    with np.load(fixture) as data:
        x=data['x']
        x[...,30:39]=0
        x[...,40]=0
        np.savez(base/'dataset.npz',x=x,y=data['y'],valid=data['valid'],maps=data['maps'])
    f.write(base/'ready.json',dict(stage='preview',mode='fixed',arm=arm,source=f.sha(fixture),split=f.SPLIT,
        fit_code=f.sha(Path(f.__file__)),pipeline='test-only',states=2000,schedule=f.sha(f.TRAIN/'schedule.json'),
        sha=f.sha(base/'dataset.npz')))
    f.fit(arm,'preview',seed)
    dst=f.output(arm,'preview',seed)
    assert f.read(dst/'protocol.json')['model']==f.sha(dst/'model.pt')
    print('P6 CUDA smoke OK',seed,torch.cuda.get_device_name())
