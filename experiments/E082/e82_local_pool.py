"""Additional primary pools share cases using exclusive per-episode locks."""
import json, fcntl, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e82_assist import ev, root, name, inputs

def claim(t):
    g,s,c,n=t
    key=name(g,s,c)
    if (root/key).exists():return 0
    with (root/'claims'/key.replace('/','_')).open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 0
        if (root/key).exists():return 0
        assert ev.episode(t)==g
        return 1

def main(label):
    assert not ev.IS_TITAN and label in ('A','BCDE','JKL')
    ev.torch.set_num_threads(1)
    rows=ev.cases('test')
    plan=json.loads((root/'assist.json').read_text())
    for k,v in inputs(rows).items():assert plan[k]==v
    peer=set(plan['peer'])
    (root/'claims').mkdir(exist_ok=True)
    n=len(os.sched_getaffinity(0))
    print('pool',label,n,flush=True)
    with ProcessPoolExecutor(n) as pool:
        # Until the two pre-existing queues drain, only claim their untouched tails.
        for phase in ('tail','all'):
            if phase=='all' and not (root/'original-drained.json').exists():break
            jobs=[(g,s,c,80) for i,c in reversed(list(enumerate(rows))) if c['case'] not in peer
                  for s in ev.SEEDS for g in 'JKL' if phase=='all' or i >= (110 if g in 'JK' else 40)
                  if not (root/name(g,s,c)).exists()]
            print(phase,len(jobs),flush=True)
            count=0
            for f in as_completed([pool.submit(claim,t) for t in jobs]):
                if f.result():
                    count+=1
                    if count%10==0:print(label,count,flush=True)
            print('finished',phase,count,flush=True)
if __name__=='__main__':
    with (root/('boost-'+sys.argv[1]+'.lock')).open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1])
