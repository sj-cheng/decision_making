"""P08 common 2v2 validation. Model seed is independent of the paired simulator seed."""
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from functools import lru_cache
from pathlib import Path
import fcntl,multiprocessing as mp,os,time,tempfile,traceback
from unittest.mock import patch
import torch
import numpy as np
import e87_p4_eval as ev
import ppo_policy
from e87_r_maps import sha,read,write
from e87_r_cpu import usage,apply
from references import decisions

ROOT=Path(__file__).resolve().parents[1]
META=ROOT/'meta'
DATA=ROOT/'inputs'
PREV=ROOT.parents[2]/'parallel7/runs/20261230_1048'
CASES={c['case']:c for c in read(DATA/'panel.json')}
REV=sha(Path(__file__))
EXPECTED={f'{name}_{seed}_{goal}' for name in ('A1C','A2C') for seed in (771,772,773)
          for goal in (30000,60000,100000)}
OLD={'A1C_771_30000','A2C_771_30000'}


@lru_cache(maxsize=3)
def network(card):
    x=read(META/'checkpoints'/(card+'.json'))
    path=ROOT/x['weight']
    assert sha(path)==x['sha']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert (ck['seed'],ck['arm'],ck['steps'])==(x['train_seed'],x['method'][:2],x['steps'])
    net=ev.r.networks(ck['arm'])[0]
    net.load_state_dict(ck['actor'])
    return net.eval()


def simulate(card,key):
    x=read(META/'checkpoints'/(card+'.json'))
    c=CASES[key]
    w=ROOT/x['weight']
    assert sha(w)==x['sha']
    case=dict(c,path=str(DATA/'worlds'/(key+'.json')))
    assert sha(Path(case['path']))==case['sha']
    net=network(card)
    arm=dict(name=card,policy=x['method'],action='mean')
    # Keep P07's action logger, controls and simulator seed, changing only which trained actor is loaded.
    with patch.object(ev,'network',lambda name,weight:net),ppo_policy.installed(ev.sim,arm,w,771,c),ev.speed.fast():
        s,logs,arrays=ev.sim.play(case,771,80)
    assert s['checkpoint_sha256']==x['sha'] and s['seed']==771
    assert s['map_hash']==c['map_hash'] and s['case_seed']==c['seed']
    assert s['hz']==100 and s['radius']==.30 and (s['cycles']==80 or len(s['events'])==2)
    assert s['link']['bytes_sent']==710*s['cycles']
    assert all(r['local'][p]['ppo']['action']=='mean' for r in logs for p in ('P0','P1'))
    s.update(protocol='E87-P08-curve-v1',arm=card,policy=x['method'],line='ppo',host='main',
             train_seed=x['train_seed'],train_steps=x['steps'],world_sha256=c['sha'],revision=REV)
    return s,logs,arrays


def control(card):
    key='e87p4d00_s00'
    folder=PREV/'eval'/(card[:3]+'_mean')/key
    s,logs,arrays=simulate(card,key)
    ev.load_run(folder)
    r=read(folder/'run.json')
    assert s['events']==r['summary']['events'] and decisions(logs)==decisions(r['logs'])
    with np.load(folder/'motion.npz') as z:
        assert all(np.array_equal(z[k],arrays[k]) for k in z.files)
    return dict(case=key,exact=True,parent_sha=sha(folder/'motion.npz'))


def episode(job):
    card,key=job
    x=read(META/'checkpoints'/(card+'.json'))
    if card in OLD:
        folder=PREV/'eval'/(card[:3]+'_mean')/key
        r=read(folder/'run.json')
        s=r['summary']
        assert s['revision']==sha(DATA/'parent.json') and s['arm']==card[:3]+'_mean'
        assert s['comparison']['ok'] and s['link']['bytes_sent']==710*s['cycles']
    else:
        folder=ROOT/'baseline_eval'/card/key
        folder.parent.mkdir(exist_ok=True,parents=True)
        if not folder.exists():
            s,logs,arrays=simulate(card,key)
            with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.pending-') as tmp:
                dst=Path(tmp)/'run'
                dst.mkdir()
                np.savez_compressed(dst/'motion.npz',**arrays)
                write(dst/'run.json',dict(summary=s,logs=logs))
                ev.load_run(dst)
                dst.rename(folder)
        else:s=ev.load_run(folder)['summary']
        assert s['revision']==REV and s['arm']==card and s['train_seed']==x['train_seed']
    assert s['checkpoint_sha256']==x['sha'] and s['world_sha256']==CASES[key]['sha']
    assert (s['host'],s['seed'],s['radius'],s['hz'])==('main',771,.3,100)
    n=len(s['events'])
    v=sum(s['vetoes'].get(p,0) for p in ('P0','P1'))
    gap=min(s['gaps']['static']['P0'],s['gaps']['static']['P1'],
            *(g for k,g in s['gaps']['pairs'].items() if 'P' in k))
    return dict(games=1,first=int(n>0),double=int(n==2),clean=int(n==2 and not v),
                clean20=int(n==2 and not v and gap>=.02),veto=v,veto_case=int(v>0),cycles=s['cycles'])


def main():
    assert __debug__ and os.environ['P08_HOST']=='main' and len(CASES)==120
    lock=(ROOT/'logs/curve-eval.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan=read(META/'plan.json')
    for file,digest in plan['files'].items():
        assert sha(ROOT/file)==digest
    while not all((META/'checkpoints'/(card+'.json')).exists() for card in OLD):time.sleep(10)
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as pool:
        checks=dict(zip(sorted(OLD),pool.map(control,sorted(OLD))))
    write(META/'curve-replay.json',dict(revision=REV,checks=checks))
    scores={}
    live={}
    retries=Counter()
    def status(state):
        write(META/'curve-progress.json',dict(state=state,revision=REV,time=time.time(),scores=scores,
              completed=sum(x['games'] for x in scores.values()),live=len(live),total=2160,
              reused=240,retries=sum(retries.values())))
    for card in sorted(OLD):
        scores[card]=Counter()
        for key in CASES:scores[card].update(episode((card,key)))
    print(time.ctime(),'controls exact, reused',scores,flush=True)
    status('waiting_communication')
    while not (META/'main-scores.json').exists():time.sleep(15)
    assert read(META/'main-progress.json')['state']=='complete'
    cpus=len(os.sched_getaffinity(0))
    cap=min(cpus,108)
    while set(scores)!=EXPECTED:
        available=sorted(card for card in EXPECTED-set(scores) if (META/'checkpoints'/(card+'.json')).exists())
        if not available:
            status('waiting_weights')
            time.sleep(20)
            continue
        queue=deque((card,key) for key in CASES for card in available)
        for card in available:scores[card]=Counter()
        last=0.
        previous=usage()
        limit=min(cap,64)
        with ProcessPoolExecutor(cap,mp_context=mp.get_context('fork')) as pool:
            while live or queue:
                if time.time()-last>=3:
                    cur=usage()
                    busy=1-(cur[1]-previous[1])/max(1,cur[0]-previous[0])
                    if last:limit=max(1,min(cap,limit+min(8,round((.965-busy)*cpus))))
                    apply(list(pool._processes),limit if len(live)>limit else cpus)
                    previous,last=cur,time.time()
                    status('running')
                while queue and len(live)<limit:
                    job=queue.popleft()
                    live[pool.submit(episode,job)]=job
                done,_=wait(live,timeout=1.,return_when=FIRST_COMPLETED)
                for f in done:
                    job=live.pop(f)
                    try:scores[job[0]].update(f.result())
                    except Exception:
                        traceback.print_exc()
                        retries[job]+=1
                        if retries[job]>1:
                            status('failed')
                            raise
                        queue.append(job)
        for card in available:
            assert scores[card]['games']==len(CASES)
            print(time.ctime(),card,scores[card],flush=True)
    assert all(x['games']==120 for x in scores.values())
    status('complete')
    write(META/'curve-scores.json',scores)


if __name__=='__main__':main()
