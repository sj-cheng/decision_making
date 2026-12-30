"""Run only E9-12 evaluation, using a shared immutable case allocation."""
import fcntl, hashlib, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E080"))

import e80_e as E

root=E.ROOT
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inputs(cs):
    return dict(weights={p.name:digest(p) for i in range(9,13) for s in E.SEEDS
                         for p in [E.ckpt(i,s,24)]},
                cases={c['case']:[c['layout'],c['seed'],c['map_hash']] for c in cs})

def run():
    E.torch.set_num_threads(1)
    cs=E.m.cases('test')
    plan=root/'split24.json'
    assert len(cs)==200 and (E.OUT/'ABCD.json').exists()
    if sys.argv[1]=='plan':
        assert not E.IS_TITAN
        if not plan.exists():
            # Across 20 maps, assign three or four of ten starts to Titan.
            peer=[c['case'] for j,c in enumerate(cs) if (j+1)*68//200>j*68//200]
            assert len(set(peer))==68
            E.e.save(plan,dict(peer=peer,**inputs(cs)))
        return
    spec=E.e.read(plan)
    assert all(spec[k]==v for k,v in inputs(cs).items())
    assert E.IS_TITAN==(sys.argv[1]=='peer')
    peer=set(spec['peer'])
    assert len(peer)==68 and peer<=set(spec['cases'])
    jobs=[(i,s,c) for c in cs if (c['case'] in peer)==E.IS_TITAN
          for i in range(9,13) for s in E.SEEDS]
    paths=[E.eval_folder(i,s)/(c['case']+'.json') for i,s,c in jobs]
    E.OWNED=frozenset(range(9,13))
    n=min(56 if E.IS_TITAN else 96,len(os.sched_getaffinity(0)))
    print('workers',n,'assigned',len(jobs),flush=True)
    with ProcessPoolExecutor(n) as pool:
        E.batch(pool,E.evaluate,[j for j,p in zip(jobs,paths) if not p.exists()],'split24')
    for (i,s,c),p in zip(jobs,paths):
        r=E.e.read(p)
        assert (r['case'],r['layout'],r['arm'],r['host'])==(c['case'],c['layout'],p.parent.name,'secondary' if E.IS_TITAN else 'primary')
    if E.IS_TITAN:
        E.e.save(root/'peerSplit24.json',{str(p.relative_to(root)):digest(p) for p in paths})
    else:
        E.e.save(root/'leader24.json',dict(owned=sorted(E.LEADER),split=len(jobs)))
        while not (root/'verifiedSplit24.json').exists():time.sleep(5)
        E.finalize()

if __name__=='__main__':
    with (E.OUT/'stage_E.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (E.OUT/'cpu.lock').open('a') as cpu:
            fcntl.flock(cpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
