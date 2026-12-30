"""E85. Only new training worlds on Titan, only verified paired replay on primary."""
from e84_data import archive, cases, verify, e, m, torch, np, IS_TITAN, OUT as OLD, SEEDS
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os, sys, time, fcntl

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E083"))

import e84_data as old

from experiment_paths import output as experiment_output

OUT = experiment_output("E085", historical=True)
(OUT/'logs').mkdir(parents=True,exist_ok=True)
def lock(tag):
    fd=(OUT/(tag+'.lock')).open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fd

def progress(pool,fn,jobs,name):
    print(time.ctime(),name,'pending',len(jobs),flush=True)
    for i,f in enumerate(as_completed([pool.submit(fn,j) for j in jobs]),1):
        f.result()
        if i%10==0 or i==len(jobs):print(time.ctime(),name,i,len(jobs),flush=True)

def teacher(job):
    root,c,trial=job
    # One case per worker. Redirect only the E84 collector's destination.
    before=old.OUT
    try:
        old.OUT=root
        old.episode(c,trial)
    finally:
        old.OUT=before

def collect(pool):
    assert IS_TITAN
    seen={x['map_hash'] for split in ('train','valid','test') for x in cases(split)}
    prior=old.extra()
    assert len(prior)==4750 and not any(c['map_hash'] in seen for c in prior)
    seen.update(c['map_hash'] for c in prior)
    for n,count in [(10000,500),(20000,1000),(50000,3000)]:
        root=OUT/str(n)
        while not (root/'extra/cases.json').is_file(): time.sleep(15)
        rows=e.b.cases(root/'extra',850000+n,count,'e85u%d_'%n,seen,starts_per_layout=10)
        hashes={c['map_hash'] for c in rows}
        assert len(rows)==count*10==len({c['case'] for c in rows}) and len(hashes)==count and not hashes&seen
        seen.update(hashes)
        if (root/'ready.json').exists():continue
        pool.submit(teacher,(root,rows[0],True)).result()
        print('teacher preflight OK',n)
        dest=root/'extra/menus'
        progress(pool,teacher,[(root,c,False) for c in rows if not (dest/(c['case']+'.npz')).exists()],str(n))
        assert {f.stem for f in dest.glob('*.npz')}=={c['case'] for c in rows}
        e.save(root/'ready.json',dict(total=n,added=len(rows)))

def replay(arg):
    import e83_branch as b
    job,k=arg
    r,c,t,_,_,a=job
    seed=860000+k*10000
    dest=OUT/f'repeat{k}'
    b.branch(job,dest=dest,seed=seed,strict_prefix=True)
    q=e.read(dest/f'{r}_{a}.json')
    assert (q['index'],q['case'],q['k'],q['t'],q['seed'],q['prefix_checked'])==(r,c['case'],a,t,seed+r,True)

def branches(pool):
    import e83_branch as b
    assert not IS_TITAN
    jobs=b.schedule()
    keys={f'{j[0]}_{j[-1]}.json' for j in jobs}
    assert len(keys)==len(jobs)==1024
    assert all({p.name for p in (OLD/f'repeat{i}').glob('*_*.json')}==keys for i in [0,1])
    trial=next(j for j in jobs if j[0]==402 and j[-1]==1)
    pool.submit(replay,(trial,0)).result()
    print('verified replay OK')
    for k in range(12):
        dest=OUT/f'repeat{k}'
        if (dest/'done.json').exists():continue
        progress(pool,replay,[(j,k) for j in jobs],f'repeat{k}')
        assert {p.name for p in dest.glob('*_*.json')}==keys
        e.save(dest/'done.json',dict(n=len(jobs),runs=k+5))
if __name__=='__main__':
    verify()
    tag='A' if IS_TITAN else 'D'
    assert sys.argv[1]==tag
    with lock('data'+tag),ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        (collect if IS_TITAN else branches)(pool)
