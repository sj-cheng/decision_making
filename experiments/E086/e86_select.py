"""Fixed-rate selection from validation maps only. No access to test outcomes."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_eval import *
from e86_comm import simulate, PERIOD
from concurrent.futures import as_completed

@torch.inference_mode()
def trial(job):
    tag,s,c=job
    path=OUT/'calibrate'/tag/f"{s}_{c['case']}.json"
    if path.is_file():return e.read(path)
    torch.manual_seed(c['seed']+s*1000)
    ps={i:agent(tag,s,c) for i in (0,1)}
    tr,diag=simulate(c,ps,tag,80)
    r=dict(case=c['case'],s=s,tag=tag,**diag,**e.base.geometry.outcome(tr))
    path.parent.mkdir(exist_ok=True,parents=True)
    e.save(path,r)
    return r

def select(pool):
    arms=['C2','C3','C4','C5','C6']
    jobs=[(g,s,c) for c in cases('valid') for s in SEEDS for g in arms]
    assert len(jobs)==750
    wins=Counter({g:0 for g in arms})
    for i,f in enumerate(as_completed([pool.submit(trial,j) for j in jobs]),1):
        z=f.result();wins[z['tag']]+=int(z['captures']==2)
        if i%25==0:print(time.ctime(),i,len(jobs),dict(wins))
    best=max(arms,key=lambda g:(wins[g],PERIOD[g]))
    e.save(OUT/'link.json',dict(split='valid',games=150,wins=dict(wins),best=best,stride=PERIOD[best]))

if __name__=='__main__':
    verify()
    w=len(os.sched_getaffinity(0))
    with ProcessPoolExecutor(w) as pool:
        import fcntl
        with (OUT/'validation.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (OUT/'link.json').exists():select(pool)
        if 'validate' in sys.argv:sys.exit(0)
        run(pool,['C8','C9','C10','C11','C12','C13','C14','C15','I1','I2','H2'],w)
