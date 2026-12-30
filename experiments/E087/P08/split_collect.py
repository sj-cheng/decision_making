"""TITAN remains sole publisher. Each remote slot has a local fallback."""
import baselines as base
from baselines import *
import json
QUEUE=ROOT/'handoff'
TICKETS=QUEUE/'tickets'
INBOX=QUEUE/'returned'
RECEIPTS=QUEUE/'accepted'

def route(job):
    name,seed,b,j,idx,world,digest=job
    dst=path(name,seed)
    leaf=f'{b:05}_{j:02}'
    data=dst/'data'/(leaf+'.npz')
    diag=dst/'diagnostics'/(leaf+'.json')
    if data.exists() or j<4:
        return sample(job)
    key=f'{name}_{seed}_{leaf}'
    ticket=TICKETS/(key+'.json')
    reply=INBOX/(key+'.npz')
    info=INBOX/(key+'.json')
    write(ticket,dict(name=name,seed=seed,batch=b,slot=j,index=idx,case=world['case'],hash=digest))
    start=time.monotonic()
    try:
        while time.monotonic()-start<160:
            if reply.exists() and info.exists():
                try:
                    rec=read(info)
                    assert rec['hash']==digest and rec['seed']==seed and rec['case']==world['case']
                    with np.load(reply,allow_pickle=False) as x:
                        assert str(x['hash'])==digest and int(x['seed'])==seed and int(x['idx'])==idx
                        assert str(x['case'])==world['case']
                        n=int(x['steps'])
                        wins=int(x['wins'])
                        assert (n,wins)==(rec['cycles'],rec['captures']) and (n==80 or wins==2)
                        assert x['x'].shape==(n,2,299) and x['r'].shape==(n,)
                        assert np.isfinite(x['x']).all() and np.isfinite(x['r']).all()
                    write(RECEIPTS/info.name,dict(source='main',sha=sha(reply),hash=digest,seconds=time.monotonic()-start))
                    info.replace(diag)
                    reply.replace(data)
                    return sample(job)
                except Exception:
                    traceback.print_exc()
                    break
            time.sleep(.35)
    finally:
        ticket.unlink(missing_ok=True)
    print(time.ctime(),'fallback',key,flush=True)
    return sample(job)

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
    workers=72
    progress=ROOT/'meta'/('collection-'+'-'.join(names)+'.json')
    def report():
        status={f'{k[0]}_{k[1]}':v for k,v in lanes.items()}
        write(progress,dict(time=time.time(),live=len(live),remote_slots=48,workers=workers,goal=GOAL,lanes=status,retries=sum(retries.values())))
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
                live[pool.submit(route,job)]=job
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
    for p in (TICKETS,INBOX,RECEIPTS):p.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=='test':
        for m in ('A1C','A2C'):
            assert read(MODELS/m/'manifest.json')==dict(verify(m),seeds=list(SEEDS))
        print('manifest ok')
    else:collect(['A1C','A2C'])
