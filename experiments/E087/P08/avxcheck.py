import baselines as b
import numpy as np,torch,sys,time,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from e87_r_maps import read,sha,write
ROOT=Path(__file__).resolve().parents[1]
BODY=ROOT.parents[2]
def setup(sub):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    b.ROOT=ROOT
    b.BODY=BODY
    b.DATA=ROOT/'inputs'
    b.MODELS=ROOT/sub
    b.teacher.BASE=BODY.parents[1]
    b.teacher.OUT=b.MODELS
    worlds=read(b.DATA/'schedule.json')
    orders={s:np.random.default_rng(s).permutation(np.arange(50,len(worlds))).tolist() for s in b.SEEDS}
    for m in ('A1C','A2C'):
        spec=read(ROOT/'titan/models'/m/'manifest.json')
        assert spec['runtime_sha']==sha(Path(b.__file__)) and spec['sources']==b.p4.sources(m) and spec['schedule']==sha(b.DATA/'schedule.json')
        b.NETS[m[:2]]=b.r.networks(m[:2])[0].eval()
    return worlds,orders

def run(job):
    m,s,k,j,idx,w,h=job
    ref=ROOT/'titan/models'/m/m[:2]/str(s)
    b.sample(job)
    f=f'data/{k:05}_{j:02}.npz'
    with np.load(ref/f) as x,np.load(b.path(m,s)/f) as y:
        same={key:np.array_equal(x[key],y[key]) for key in x.files}
        diffs={key:float(np.max(np.abs(x[key]-y[key]))) if x[key].shape==y[key].shape else None for key in ('x','r')}
        return dict(method=m,seed=s,batch=k,slot=j,case=w['case'],same=same,diffs=diffs)
if __name__=='__main__':
    worlds,orders=setup('check_avx2')
    jobs=[]
    for m in ('A1C','A2C'):
        for s in b.SEEDS:
            ref=ROOT/'titan/models'/m/m[:2]/str(s)
            dst=b.path(m,s)
            for q in ('data','diagnostics'):(dst/q).mkdir(parents=True,exist_ok=True)
            k=int(next((ROOT/'check_train'/m/m[:2]/str(s)).glob('policy_*.pt')).stem[-5:])
            p=ref/f'policy_{k:05}.pt'
            shutil.copy2(p,dst/p.name)
            for j in (0,1,2,3):
                idx=orders[s][k*12+j]
                jobs.append((m,s,k,j,idx,worlds[idx],sha(p)))
    print(time.ctime(),'start',len(jobs))
    with ProcessPoolExecutor(24) as pool:
        rows=[]
        for row in pool.map(run,jobs):
            print(row)
            rows.append(row)
    write(ROOT/'meta/avxcheck.json',rows)
