"""Stream replay-verified, fixed-order fragments into the original four-second data layout."""
import hashlib,json,time,os,sys
from pathlib import Path
import numpy as np

_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

from e87_r_maps import OUT,read,write,sha

CACHE=OUT/'cache'
PARTS=[('valid',0,50),('5000',50,5050),('20000',5050,20050),('50000',20050,50050)]
def episode(i,c,run):
    with np.load(OUT/'data'/f'{i:05}.npz',allow_pickle=False) as a:
        x=a['x']
        s=json.loads(str(a['meta']))
    assert (s['run'],s['protocol'],s['index'],s['case'],s['case_seed'],s['map_hash'])==(
        run,'E87-R-set8-disc-5Hz-v1',i,c['case'],c['seed'],c['map_hash'])
    n=s['cycles']
    assert x.shape==(2*n,432) and (n==80 or len(s['events'])==2)
    assert s['link']['packets']==10*n and s['link']['bytes_sent']==710*n
    assert hashlib.sha256(x.tobytes()).hexdigest()==s['features']
    assert np.all(x[:,277]==np.arange(len(x))%2) and np.isfinite(x).all()
    t=np.arange(len(x))//2
    assert np.allclose(x[:,275]*80,t,atol=.0001)
    return np.column_stack([x,t,n-1-t]).astype('f')

def run():
    CACHE.mkdir(exist_ok=True)
    cases=read(OUT/'schedule.json')
    run=sha(OUT/'teacher.json')
    for key,start,end in PARTS:
        done=CACHE/(key+'.json')
        if done.exists():
            meta=read(done)
            assert meta['run']==run and meta['games']==end-start
            continue
        tmp=CACHE/(key+'.tmp')
        h=hashlib.sha256()
        n=0
        with tmp.open('wb') as f:
            for i in range(start,end):
                while not (OUT/'data'/f'{i:05}.npz').exists():
                    write(OUT/'status/cache.json',dict(stage=key,next_index=i,ready_train=max(0,i-50),time=time.time()))
                    time.sleep(10)
                a=episode(i,cases[i],run)
                n+=len(a)
                h.update(a)
                a.tofile(f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(CACHE/(key+'.bin'))
        write(done,dict(rows=n,games=end-start,run=run,sha=h.hexdigest()))
        print(time.ctime(),key,n,h.hexdigest())
    write(OUT/'status/cache.json',dict(complete=True,ready_train=50000,time=time.time()))

if __name__=='__main__': run()
