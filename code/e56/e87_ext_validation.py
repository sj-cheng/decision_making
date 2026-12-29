"""Run adaptations in the common E87 executor on 50 validation starts, separate from paper evaluation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import json,sys,time,random
from functools import lru_cache
from unittest.mock import patch
import numpy as np
import torch
from e87_ext_roll import ROOT,PREV,read,write,sha,resolve,networks,sim,Policy
from e87_p1.evaluation import Method,PROTOCOL,evaluate_case
from e87_p1.voronoi import aim
from e87_p1.planar.bridge import command,peer_estimate
from e87_p1_search import bounded_direction
from e87_p1.dacoop.adapter import DacoopAdapter
from e87_body_replay import load_run
import e87_body_batch as b2

class Pierson:
    def __init__(self,memory):
        self.memory=memory
    def propose(self,v):
        peer=peer_estimate(v)
        tracks={t.id:np.clip(t.position+min(v.time-t.time,1.25)*t.velocity,-9.,9.) for t in v.targets
                if t.id not in v.captured and 0<=v.time-t.time<=self.memory}
        p=aim(v.position,None if peer is None else peer[0],tracks)
        u=bounded_direction(v) if p is None else p-v.position
        return command(v,1.125*u/max(1.e-9,np.linalg.norm(u)))

class EvalPolicy(Policy):
    def propose(self,v):
        if self.arm in ('A1','A2'):
            from e87_p1.rmappo import features
            a,_,self.state=self.actor(features(v)[None],self.state,torch.tensor([[float(v.time>0)]]),deterministic=True)
            return command(v,1.125*np.tanh(a[0].numpy()))
        return super().propose(v)

@lru_cache(maxsize=8)
def method(a):
    if a.startswith('pi'):
        return Method(a,sha(Path(__file__)),lambda i,s:Pierson(float(a[2:])/100),deterministic_law=True)
    arm,seed,idx=a.split('_')
    path=ROOT/arm/seed/f'policy_{idx}.pt'
    net=networks(arm)[0]
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['arm']==arm and ck['seed']==int(seed)
    net.load_state_dict(ck['actor'])
    net.eval()
    return Method(a,sha(Path(__file__)),lambda i,s:EvalPolicy(arm,net,s*1000+i,-1. if arm=='A6' else 0.),sha(path))

def test(job):
    a,k=job
    m=method(a)
    seed=771 if a.startswith('pi') else int(a.split('_')[1])
    folder=FOLDER/PROTOCOL/a/f"{seed}_{k['case']}"
    with patch.object(sim,'development_cases',lambda:[k]):
        if folder.exists():s=load_run(folder)['summary']
        else:s=evaluate_case(m,k['case'],seed,FOLDER)
    assert s['revision']==m.revision and s['checkpoint_sha256']==m.weights and s['map_hash']==k['map_hash']
    veto=sum(s['vetoes'].get(i,0) for i in ('P0','P1'))
    return dict(arm=a,case=k['case'],cycles=s['cycles'],first=int(len(s['events'])>=1),double=int(len(s['events'])==2),
                clean=int(len(s['events'])==2 and not veto),veto=veto)

def run(tag,arms,workers):
    global FOLDER
    FOLDER=ROOT/'validation'/tag
    FOLDER.mkdir(exist_ok=True,parents=True)
    cases=[resolve(c) for c in read(PREV/'schedule.json')[:50]]
    assert len({c['map_hash'] for c in cases})==5
    random.Random(870911).shuffle(cases)
    jobs=[(a,c) for c in cases for a in arms]
    results={a:[] for a in arms}
    def status(n):
        write(FOLDER/'progress.json',dict(completed=n,total=len(jobs),time=time.time(),arms=arms,workers=workers))
    status(0)
    with patch.object(b2.lidar,'raycast_lidar',b2.fast_scan),ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        for n,f in enumerate(as_completed([pool.submit(test,j) for j in jobs]),1):
            r=f.result()
            results[r['arm']].append(r)
            status(n)
    scores={}
    for a,rows in results.items():
        assert len(rows)==len({r['case'] for r in rows})==50
        scores[a]={k:sum(r[k] for r in rows) for k in ['first','double','clean','veto','cycles']}
    write(FOLDER/'scores.json',scores)
    print(scores)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
