"""Training rows in case order. Each pair of rows is one simulator second."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e85_offline import files, cases, verify, OUT as PREV, m,e,torch,np,nn,F,SEEDS,load,step,IS_TITAN
from concurrent.futures import ProcessPoolExecutor
import os,time
from experiment_paths import output as experiment_output

OUT = experiment_output("E086", historical=True)
OUT.mkdir(exist_ok=True,parents=True)

def readrow(path):
    with np.load(path,allow_pickle=False) as f:
        h=f['h'][:,-1].copy()
        assert h.shape[1]==432 and np.all(h[:,277]==np.arange(len(h))%2)
        t=np.arange(len(h))//2
        assert np.allclose(h[:,275]*80,t,atol=.0001)
        opp=np.full((len(h),8),np.nan,'f')
        if 'enemy' in f:
            state=f['enemy'][:,:8]
            np.testing.assert_allclose(h[:,256:258]*10,state[:,4:].reshape(-1,2),atol=.00003)
            opp[:]=state.repeat(2,0)
        win=float(f['captures']==2) if 'captures' in f else float(f['double'])
        return np.column_stack((h,t,t[-1]-t,opp,np.full(len(h),win))).astype('f')

def cache(tag,paths,pool):
    path=OUT/(tag+'.bin')
    if path.with_suffix('.json').exists():return
    n=0
    with path.with_suffix('.tmp').open('wb') as stream:
        for i,x in enumerate(pool.map(readrow,paths,chunksize=16),1):
            assert x.shape[1]==443 and np.isfinite(x[:,:434]).all()
            x.tofile(stream);n+=len(x)
            if i%2000==0:print(time.ctime(),tag,i,n)
    path.with_suffix('.tmp').replace(path)
    print(time.ctime(),tag,len(paths),n)
    e.save(path.with_suffix('.json'),dict(rows=n,games=len(paths)))
if __name__=='__main__':
    verify()
    assert IS_TITAN
    train=files(50000)
    with ProcessPoolExecutor(14) as pool:
        cache('valid',[m.OUT/'valid/menus'/(c['case']+'.npz') for c in cases('valid')],pool)
        for a,b in [(0,5000),(5000,20000),(20000,50000)]:
            cache(str(b),train[a:b],pool)
