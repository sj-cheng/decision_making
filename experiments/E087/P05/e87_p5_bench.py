import tempfile,os,time,sys
import numpy as np
from pathlib import Path

# Older modules still read their source lists relative to the runtime directory.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

import e87_p4_train as p4
import e87_p3_paircpu as pair
from e87_p4_train import r,torch
from concurrent.futures import ProcessPoolExecutor,as_completed
root=p4.ROOT.parent/'parallel5/boost'
def config(seed,mode):
    r.Policy=lambda a,n,s,e:p4.policy('A5F',n,s,e)
    r.SEED=seed
    r.ARM='A5'
    r.fast=pair.parallel if mode=='pair' else p4.speed.fast
    r.ACTOR=r.networks('A5')[0].eval()
def test(task):
    seed,j,mode=task
    config(seed,mode)
    folder=root/str(seed)
    ck=folder/'policy_00098.pt'
    meta=r.read(folder/'ready/00098.json')
    filename=f'00098_{j:02}.npz'
    start=time.monotonic()
    with np.load(folder/'data'/filename) as ref,tempfile.TemporaryDirectory(dir='/dev/shm') as d:
        idx=int(ref['idx'])
        r.WORK=Path(d)
        (r.WORK/'data').mkdir()
        (r.WORK/ck.name).symlink_to(ck)
        length,_=r.sample((98,j,idx,worlds[idx],meta['epsilon'],meta['hash']))
        with np.load(r.WORK/'data'/filename) as out:
            diff=[k for k in ref if not np.array_equal(ref[k],out[k])]
    return task,length,round(time.monotonic()-start,3),diff
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    worlds=r.read(r.PREV/'schedule.json')
    with ProcessPoolExecutor(24,mp_context=pair.ctx) as pool:
        tasks=[(s,j,m) for s in (772,773) for j in range(6) for m in ('pair','base')]
        for f in as_completed([pool.submit(test,t) for t in tasks]):print(f.result(),flush=True)
