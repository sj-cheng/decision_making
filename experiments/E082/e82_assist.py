"""E82 JKL additional queues. Same cases, weights and episode function as e82_eval."""
import hashlib, json, os, sys, fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e82_eval as ev

root=ev.OUT
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def inputs(rows):
    return dict(weights={str(p.relative_to(root)):sha(p) for g in 'JL' for s in ev.SEEDS for p in [root/g/f'{s}.pt']},
                test={c['case']:[c['seed'],c['layout'],c['map_hash'],sha(c['path'])] for c in rows})

def name(g,s,c):
    return f"{g}/results/{g}_{s}/{c['case']}.json"

def run(role):
    ev.torch.set_num_threads(1)
    assert ev.IS_TITAN==(role=='titan')
    rows=ev.cases('test')
    assert len(rows)==len({c['case'] for c in rows})==200
    assert not {c['map_hash'] for c in rows}&{c['map_hash'] for k in ('train','valid') for c in ev.m.cases(k)}
    spec=root/'assist.json'
    if role=='plan':
        peer=[c['case'] for j,c in enumerate(rows) if j>=110 and j%5 in (1,3,4)]
        assert len(peer)==54 and not spec.exists()
        assert not any((root/name(g,s,c)).exists() for c in rows if c['case'] in peer for g in 'JKL' for s in ev.SEEDS)
        ev.e.save(spec,dict(peer=peer,**inputs(rows)))
        return
    plan=json.loads(spec.read_text())
    for k,v in inputs(rows).items():
        assert v==plan[k],k
    peer=set(plan['peer'])
    assert len(peer)==54 and peer<=set(plan['test'])
    assert role=='titan'
    ev.OWN='JKL'
    locks=[]
    for g in ev.OWN:
        f=(root/g/'eval.lock').open('a')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(f)
    sample=ev.m.cases('valid')[0]
    sample['path']=str(ev.m.OUT/'valid/worlds'/(sample['case']+'.json'))
    with ev.np.load(ev.m.OUT/'valid/menus'/(sample['case']+'.npz')) as f:
        h=ev.torch.from_numpy(f['h'][:24,-1].reshape(12,2,-1).transpose(1,0,2))
    for s in ev.SEEDS: ev.causal(ev.load('L',s),h)
    n=len(os.sched_getaffinity(0))
    print('workers',n,role,flush=True)
    with ProcessPoolExecutor(n) as pool:
        for r in pool.map(ev.episode,[(g,s,sample,5) for g in 'JKL' for s in ev.SEEDS]):
            print('preflight',r,flush=True)
        tasks=[(g,s,c,80) for c in rows if (c['case'] in peer)==ev.IS_TITAN for s in ev.SEEDS for g in 'JKL']
        pending=[t for t in tasks if not (root/name(*t[:3])).exists()]
        print('queue',len(pending),'assigned',len(tasks),flush=True)
        for j,f in enumerate(as_completed([pool.submit(ev.episode,t) for t in pending]),1):
            f.result()
            if j%10==0: print(role,j,flush=True)
    hashes={}
    for g,s,c,_ in tasks:
        key=name(g,s,c)
        p=root/key
        r=json.loads(p.read_text())
        assert (r['case'],r['layout'],r['arm'],r['host'])==(c['case'],c['layout'],f'{g}_{s}','secondary' if ev.IS_TITAN else 'primary')
        hashes[key]=sha(p)
    ev.e.save(root/(role+'-verified.json'),hashes)
    print('done',len(hashes),flush=True)

if __name__=='__main__':
    with (root/(sys.argv[1]+'-assist.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1])
