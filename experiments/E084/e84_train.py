"""PPO queues. Checkpoints reuse once per threshold and are never trained on test episodes."""
from pathlib import Path
from e84_ppo import *
from itertools import zip_longest
MILESTONES=(40000,120000,300000,600000,1000000)
def stages(g):return MILESTONES if g=='A' else MILESTONES[:2]
def targets(g,s):
    folder=OUT/g/str(s)
    folder.mkdir(exist_ok=True,parents=True)
    k=max((int(p.stem) for p in folder.glob('*.pt') if p.stem.isdigit()),default=0)
    total=load(checkpoint(g,s,k))['total'] if k else 0
    for threshold in stages(g):
        if total<threshold:break
        saved=folder/f'at{threshold}.pt'
        if not saved.exists():os.link(checkpoint(g,s,k),saved)
    if k:
        # Keep two recent checkpoints plus permanent milestone links.
        for prev in folder.glob('*.pt'):
            if prev.stem.isdigit() and int(prev.stem)<k-1:prev.unlink()
        for batchdir in folder.glob('batch*'):
            if batchdir.is_dir() and int(batchdir.name[5:])<=k:
                for f in batchdir.glob('*.npz'):f.unlink()
                batchdir.rmdir()
    if total<stages(g)[-1]:return (g,s,k+1)

def train(groups,pool=None):
    verify()
    assert len(set(groups))==len(groups)
    assert all(g in (('G1','G2','G3') if IS_TITAN else ('A','C1','C2','C3','C4','D1','D2','D3','D4')) for g in groups)
    with contextlib.ExitStack() as stack:
        for g in groups:stack.enter_context(lock(g))
        if pool is None:pool=stack.enter_context(ProcessPoolExecutor(len(os.sched_getaffinity(0))))
        pre={g:pool.submit(rollout,(g,771,1,batch(g,771,1)[0]),True) for g in groups}
        for g,f in pre.items():
            update(g,771,1,'cpu',f.result())
            print('preflight passed',g)
        while True:
            lanes=[j for g in groups for s in SEEDS if (j:=targets(g,s))]
            if not lanes:break
            jobs=[[(g,s,k,c) for c in batch(g,s,k)] for g,s,k in lanes]
            queue=[j for block in zip(*jobs) for j in block if not sample_path(*j).exists()]
            print('new batch',lanes,len(queue))
            for i,f in enumerate(as_completed([pool.submit(rollout,j) for j in queue]),1):
                f.result()
                if i%8==0 or i==len(queue):print(time.ctime(),'rollouts',i,len(queue))
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve().with_name("e84_ppo.py")),'update',*[f'{g}:{s}:{k}' for g,s,k in lanes]],check=True)
        print('training complete',groups)
def limited_a():
    # The parent holds A.lock and waits for us. Its normal resume path skips
    # these atomic samples and performs the update exactly once.
    assert not IS_TITAN and os.sched_getaffinity(0)=={94,95}
    lanes=[j for s in SEEDS if (j:=targets('A',s))]
    jobs=[[(g,s,k,c) for c in batch(g,s,k)] for g,s,k in lanes]
    queue=[j for block in zip(*jobs) for j in block if not sample_path(*j).exists()]
    print(time.ctime(),'A dedicated CPUs 94-95',lanes,len(queue))
    with ProcessPoolExecutor(2) as pool:
        for i,f in enumerate(as_completed([pool.submit(rollout,j) for j in queue]),1):
            f.result()
            if i%8==0:print(time.ctime(),'A dedicated rollouts',i,len(queue))

if __name__=='__main__':
    if sys.argv[1:]==['--limited-A']:limited_a()
    else:train(sys.argv[1:])
