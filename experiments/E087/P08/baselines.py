"""P08 extension of the P04 A1C/A2C on-policy training protocol on TITAN."""
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import multiprocessing as mp
import os,sys,shutil,time,traceback
from unittest.mock import patch
import numpy as np
import torch
import e87_p4_train as p4
import e87_r_teacher as teacher
from e87_r_maps import read,sha,write

ROOT=Path(__file__).resolve().parents[4]
BODY=ROOT.parents[2]
DATA=ROOT/'inputs'
GOAL=100000
SEEDS=(771,772,773)
r,fit=p4.r,p4.fit
MODELS=ROOT/'models'
NETS={}
N=12


def path(name,seed):
    return MODELS/name/name[:2]/str(seed)


def verify(name):
    assert name in ('A1C','A2C')
    proof=read(ROOT/'meta'/f'{name}-probe.json')
    assert proof['probe']==sha(Path(__file__).with_name('probe.py')) and proof['max_logp_error']<.003
    checks=[proof]
    if not proof['passed']:
        # Keep every outcome, including failures. Require confirmation from two independent runs.
        checks=[read(ROOT/'meta'/f'{name}-probe-{s}.json') for s in SEEDS]
        assert all(x['probe']==sha(Path(__file__).with_name('probe_curve.py')) and x['seed']==s for x,s in zip(checks,SEEDS))
        assert sum(x['passed'] for x in checks)>=2,checks
    assert r.ARMS[name[:2]]==N
    plan=read(DATA/'parent.json')
    for file,digest in plan['files'].items():
        if file.startswith(('snapshot/code/','snapshot/third_party/')) or file in ('inputs/schedule.json','inputs/'+name+'.pt'):
            assert sha(ROOT/file)==digest,file
    manifest=dict(name=name,seeds=SEEDS,target=GOAL,batch=N,protocol='local-disc-common-5Hz',
                  sources=p4.sources(name),runtime_sha=sha(Path(__file__)),probe=checks,
                  schedule=sha(DATA/'schedule.json'),old_sha=sha(DATA/(name+'.pt')),
                  stages=[30000,60000,100000],resume_seed=771,run_id=ROOT.name)
    return manifest


def init(name,seed,worlds,order):
    dst=path(name,seed)
    for sub in ('ready','data','diagnostics'):
        (dst/sub).mkdir(exist_ok=True,parents=True)
    if seed==771 and not (dst/'origin.json').exists():
        prev=BODY/'parallel4/train'/name/name[:2]/'771'
        resume=torch.load(prev/'resume.pt',map_location='cpu',weights_only=True)
        previous=read(prev.parent.parent/'manifest.json')
        assert previous['schedule']==sha(DATA/'schedule.json') and previous['seed']==771
        assert resume['steps']==30720 and resume['batch']==32
        assert sha(prev/'policy_00032.pt')==sha(DATA/(name+'.pt'))
        ck=torch.load(DATA/(name+'.pt'),map_location='cpu',weights_only=True)
        assert all(torch.equal(v,resume['actor'][k]) for k,v in ck['actor'].items())
        assert not (dst/'fit.json').exists()
        for b in range(33):
            f=f'policy_{b:05}.pt'
            shutil.copy2(prev/f,dst/f)
            if b==32:break
            x=read(prev/'ready'/f'{b:05}.json')
            assert x['hash']==sha(dst/f) and x['batch']==b
            for j in range(N):
                with np.load(prev/'data'/f'{b:05}_{j:02}.npz') as h:
                    k=order[b*N+j]
                    assert h['hash'].item()==x['hash'] and int(h['idx'])==k and h['case'].item()==worlds[k]['case']
            write(dst/'ready'/f'{b:05}.json',x)
        shutil.copy2(prev/'resume.pt',dst/'resume.pt')
        write(dst/'origin.json',dict(steps=30720,batches=32,resume=sha(prev/'resume.pt'),source=str(prev),checkpoint=sha(dst/'policy_00032.pt')))
    elif seed!=771 and not (dst/'policy_00000.pt').exists():
        torch.manual_seed(seed)
        actor=r.networks(name[:2])[0].eval()
        r.save(dst/'policy_00000.pt',dict(actor=actor.state_dict(),seed=seed,arm=name[:2]))
        write(dst/'origin.json',dict(steps=0,batches=0,seed=seed,checkpoint=sha(dst/'policy_00000.pt')))


def measure(logs,history):
    h=history[::100,:,0]
    counter=Counter()
    for t,row in enumerate(logs):
        for i in (0,1):
            info=row['local'][f'P{i}']
            seen=info['camera']
            counter['choices']+=1
            counter['direct_executor']+=int(info['choice']=='policy')
            if not seen:continue
            counter['visible']+=1
            delta=h[t,seen]-h[t,i+2]
            u=delta[np.argmin(np.linalg.norm(delta,axis=1))]
            u=u/max(1.e-9,np.linalg.norm(u))
            counter['approach_m']+=float((h[t+1,i+2]-h[t,i+2])@u)
    return dict(counter)


def sample(job):
    name,seed,b,j,idx,world,digest=job
    work=path(name,seed)
    metrics=work/'diagnostics'/f'{b:05}_{j:02}.json'
    r.ARM,r.SEED,r.WORK,r.ACTOR=name[:2],seed,work,NETS[name[:2]]
    instances=[]
    def factory(arm,actor,local_seed,epsilon):
        pol=p4.policy(name,actor,local_seed,epsilon)
        instances.append(pol)
        return pol
    play=r.sim.play
    def logged(*args,**kwargs):
        s,logs,arrays=play(*args,**kwargs)
        counts=sum((Counter(pol.counts) for pol in instances),Counter())
        assert sum(counts[k] for k in ('direct','mapped','fallback'))==2*s['cycles']
        write(metrics,dict(case=world['case'],hash=digest,seed=seed,cycles=s['cycles'],captures=len(s['events']),
                           mapping=counts,**measure(logs,arrays['history'])))
        return s,logs,arrays
    with patch.object(r,'Policy',factory),patch.object(r,'fast',p4.speed.fast),patch.object(r.sim,'play',logged):
        steps,wins=r.sample((b,j,idx,world,1.,digest))
    assert read(metrics)['hash']==digest
    return steps,wins


def collect(names):
    worlds=read(DATA/'schedule.json')
    assert len(worlds)==50050
    assert not {c['map_hash'] for c in read(DATA/'panel.json')} & {c['map_hash'] for c in worlds}
    teacher.BASE=BODY.parents[1]
    teacher.OUT=ROOT/'inputs'
    orders={s:np.random.default_rng(s).permutation(np.arange(50,len(worlds))).tolist() for s in SEEDS}
    lanes={}
    for name in names:
        spec=verify(name)
        manifest=MODELS/name/'manifest.json'
        manifest.parent.mkdir(exist_ok=True,parents=True)
        if manifest.exists():
            assert read(manifest)==dict(spec,seeds=list(SEEDS))
        else:write(manifest,spec)
        for seed in SEEDS:
            init(name,seed,worlds,orders[seed])
            lanes[name,seed]=dict(batch=0,steps=0,wins=0,phase='waiting')
        NETS[name[:2]]=r.networks(name[:2])[0].eval()
    print('initialization complete',names,flush=True)
    jobs=deque()
    live={}
    retries=Counter()
    last=0.
    workers=min(56,len(os.sched_getaffinity(0)))
    progress=ROOT/'meta'/('collection-'+'-'.join(names)+'.json')
    def report():
        status={f'{k[0]}_{k[1]}':v for k,v in lanes.items()}
        write(progress,dict(time=time.time(),live=len(live),workers=workers,goal=GOAL,lanes=status,retries=sum(retries.values())))
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        while any(v['phase']!='complete' for v in lanes.values()):
            for (name,seed),state in lanes.items():
                if state['phase']!='waiting':continue
                dst=path(name,seed)
                b=state['batch']
                while (dst/'ready'/f'{b:05}.json').exists():
                    ready=read(dst/'ready'/f'{b:05}.json')
                    assert ready['hash']==sha(dst/f'policy_{b:05}.pt')
                    b+=1
                    state.update(batch=b,steps=ready['steps'],wins=ready['wins'])
                if state['steps']>=GOAL:
                    state['phase']='complete'
                    continue
                w=dst/f'policy_{b:05}.pt'
                if not w.exists(): continue
                digest=sha(w)
                state.update(phase='collecting',partial=0,partial_steps=0,partial_wins=0,policy=digest)
                for j in range(N):
                    idx=orders[seed][b*N+j]
                    jobs.append((name,seed,b,j,idx,worlds[idx],digest))
            while jobs and len(live)<workers:
                job=jobs.popleft()
                live[pool.submit(sample,job)]=job
            if time.time()-last>=4:
                report()
                last=time.time()
            if not live:
                time.sleep(1)
                continue
            done,_=wait(live,timeout=1.,return_when=FIRST_COMPLETED)
            for f in done:
                job=live.pop(f)
                name,seed,b,j,idx,world,digest=job
                state=lanes[name,seed]
                assert state['batch']==b
                try:
                    t,w=f.result()
                except Exception:
                    traceback.print_exc()
                    retries[name,seed,b,j]+=1
                    if retries[name,seed,b,j]>1:
                        state['phase']='error'
                        report()
                        raise
                    jobs.append(job)
                    continue
                state['partial']+=1
                state['partial_steps']+=t
                state['partial_wins']+=int(w==2)
                if state['partial']==N:
                    ready=dict(batch=b,n=N,steps=state['steps']+state['partial_steps'],
                               wins=state['wins']+state['partial_wins'],hash=digest,epsilon=1.)
                    write(path(name,seed)/'ready'/f'{b:05}.json',ready)
                    state.update(batch=b+1,steps=ready['steps'],wins=ready['wins'],partial=0,partial_steps=0,partial_wins=0,phase='waiting')
                    print(time.ctime(),name,seed,ready,flush=True)
    report()


if __name__=='__main__':
    assert __debug__ and os.environ['P08_HOST']=='titan'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    role,*args=sys.argv[1:]
    if role=='collect':collect(args)
    else:
        assert role=='fit'
        name,seed=args[0],int(args[1])
        assert seed in SEEDS
        dst=path(name,seed)
        spec=verify(name)
        fit.ROOT=MODELS/name
        while not (dst/'origin.json').exists():time.sleep(2)
        assert read(MODELS/name/'manifest.json')==dict(spec,seeds=list(SEEDS))
        fit.fit(name[:2],seed,GOAL)
