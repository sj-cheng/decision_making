"""E87 training-only paired forward branches. Policy inputs stay local."""
import copy, random, time, os, sys
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import multiprocessing as mp
import numpy as np
import torch
from e87_p4_train import ROOT, r, SEED
from e87_p4_safety import SafetyCar, FEATURE_NAMES
from e87_r_cpu import usage, apply
import e87_p3_speed as speed

s=r.sim
OUT=ROOT/'value'
N=250
COUNT=8
class World:
    def __init__(self,c):
        self.boxes,self.state,self.previous=s.load_world(c)
        torch.manual_seed(c['seed']+SEED*1000)
        net,_=s.actor(SEED)
        self.cars=[SafetyCar(i,c,net,arm='F2') for i in range(2)]
        self.link=s.Experiment('B2',{car.i:car.planner for car in self.cars},c,SEED)
        self.env=s.create_environment(self.boxes,horizon=160,capture_dt=.01,evader_speed=1.5)
        self.opponent=s.DiscEvader(True,evader_speed=1.5,max_acceleration=1.5,depth=8,
                            simulations=32,window=8,seed=c['seed'],cruise=True)
        self.opponent.prepare(self.env,self.state[:2,0])
        self.t=0
    def active(self):
        return self.state[self.env.active_idxs[:2],0]>.5
    def plan(self):
        t=self.t
        self.live=self.active()
        assert self.live.any() and t<80
        start=np.stack([a[0] for a in self.previous])
        poses=start[:,0]
        self.link.deliver(t)
        self.obs,self.plans={},{}
        self.proposals=[None]*4
        vis=np.zeros((2,2),bool)
        for i,car in enumerate(self.cars):
            self.obs[i],vis[i]=car.observe(t,start[i+2],poses[:2],self.live,self.boxes,self.link.receive(i,t))
            self.plans[i],self.proposals[i+2],_=car.propose(self.obs[i],s.sensed_cars(i+2,poses,self.boxes))
        for i,(traj,_) in enumerate(s.propose_evaders(self.opponent,self.env,self.state,start,self.live,
                     [c.tracker for c in self.cars],self.obs,vis,self.boxes)):
            self.proposals[i]=traj
    def execute(self):
        tracks,veto=s.simulator_veto(self.previous,self.proposals,self.boxes,self.t)
        p=np.stack([tr[:101,0] for tr in tracks],1)
        self.state=s.advance(self.env,self.state,p)
        events=self.env.last_capture_events
        self.link.advance(self.t,p[:,2:],p[:,:2],self.live.copy(),events,self.obs,self.plans,
                          [c.tracker for c in self.cars],[c.belief for c in self.cars],
                          [c.local_map for c in self.cars],self.boxes,s.RAYS)
        for e in events:self.cars[e['pursuer']].belief.capture(e['evader'])
        for i,c in enumerate(self.cars):c.executed(p[:,i+2])
        self.previous=[s.remainder(tr) for tr in tracks]
        self.t+=1
        # Centralized labels are calculated only after the local actions are fixed.
        def distance(q):
            return np.linalg.norm(q[2:,None]-q[None,:2],axis=2).min(axis=0)
        progress=float((distance(p[0])-distance(p[-1]))[self.live].sum())
        return np.array([len(events),sum(k in veto for k in ('P0','P1')),progress],float)
    def branch(self,i,index):
        # Share only immutable inference network parameters. Preserve object
        # identity between the cars, observations, communication and simulator.
        memo={}
        for net in [self.opponent.net,*(c.planner.brain for c in self.cars)]:
            memo[id(net)]=net
        if hasattr(self.opponent,'_r_memo'):
            memo[id(self.opponent._r_memo)]={}
        child=copy.deepcopy(self,memo)
        # e72_parallel installs a timing closure bound to the original
        # controller. Reinstall it on the branch's own controller.
        for car in child.cars:
            if '_expand' in vars(car.controller):
                assert car.controller._expand.__name__=='timed'
                del car.controller._expand
                car.planner.bound.discard(car.i)
        child.proposals[i+2]=child.cars[i].select(index)[0]
        total=np.zeros(3)
        for k in range(3):
            if not child.active().any():break
            if k:child.plan()
            total+=child.execute()
        s.verify(child.previous,child.boxes)
        return total

def label(w,i,rng):
    candidates=w.cars[i].candidates
    subset={}
    for c in (max(candidates,key=lambda c:c.f2),max(candidates,key=lambda c:c.f1),
              candidates[0],*rng.permutation(list(candidates))):
        subset[c.index]=c
        if len(subset)==4:break
    x=np.zeros((4,len(FEATURE_NAMES)),np.float32)
    valid=np.zeros(4,bool)
    outcomes=np.zeros((4,3),np.float32)
    state=(torch.get_rng_state(),np.random.get_state(),random.getstate())
    for j,c in enumerate(subset.values()):
        x[j]=c.features
        valid[j]=True
        outcomes[j]=w.branch(i,c.index)
        torch.set_rng_state(state[0])
        np.random.set_state(state[1])
        random.setstate(state[2])
    y=outcomes@np.array([5.,-.5,.2],np.float32)
    return x,y,valid,outcomes

def setup_jobs():
    global schedule,order
    schedule=r.read(r.PREV/'schedule.json')
    assert len(schedule)==50050
    order=np.random.default_rng(874771).permutation(np.arange(50,len(schedule)))

@torch.inference_mode()
def collect(k,probe=False):
    dst=OUT/'parts'/f'{k:04}.npz'
    if not dst.exists() or probe:
        rng=np.random.default_rng(874900+k)
        rows=[]
        for j in range(k,len(order),N):
            case=r.resolve(schedule[order[j]])
            with speed.fast():
                w=World(case)
                due=int(rng.integers(1,10))
                while w.t<=77 and w.active().any():
                    w.plan()
                    if w.t>=due:
                        kind=('random','wall','peer','random')[(k+len(rows))%4]
                        for i in rng.permutation(2).tolist():
                            options=w.cars[i].candidates
                            if len(options)<2:continue
                            features=options[0].features
                            near=min(c.static_gap for c in options)<.35
                            peer=features[30] and features[32]<4.
                            if w.t<due+5 and ((kind=='wall' and not near) or (kind=='peer' and not peer)):continue
                            actual=kind
                            if (kind=='wall' and not near) or (kind=='peer' and not peer):actual='random_fallback'
                            x,y,valid,events=label(w,i,rng)
                            rows.append(dict(x=x,y=y,valid=valid,outcomes=events,maps=case['map_hash'],
                                   case=case['case'],ego=i,cycle=w.t,stratum=actual))
                            if probe:
                                ref=w.branch(i,int(x[0,0]))
                                np.testing.assert_allclose(ref,events[0],atol=1e-6)
                                assert w.cars[i].select(int(x[0,0]))[0] is w.proposals[i+2]
                                baseline=w.execute()
                                for _ in range(2):
                                    if not w.active().any():break
                                    w.plan()
                                    baseline+=w.execute()
                                np.testing.assert_allclose(ref,baseline,atol=1e-9)
                                print('unbranched and repeated baseline',ref,case['case'],w.t,x.shape,y,valid)
                                return
                            due=w.t+int(rng.integers(2,7))
                            break
                    if len(rows)==COUNT:break
                    w.execute()
            if len(rows)==COUNT:break
        assert len(rows)==COUNT
        arrays={q:np.stack([row[q] for row in rows]) for q in rows[0]}
        tmp=dst.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
        tmp.replace(dst)
    with np.load(dst) as f:
        assert f['x'].shape==(COUNT,4,len(FEATURE_NAMES)) and f['valid'].sum(1).min()>=2
        return int(f['valid'].sum())

def main():
    setup_jobs()
    if sys.argv[1:] == ['probe']:
        collect(0,True)
        return
    (OUT/'parts').mkdir(parents=True,exist_ok=True)
    from e87_p4_eval import B2
    meta=dict(seed=SEED,groups=N,states_per_group=COUNT,features=list(FEATURE_NAMES),reward=[5.,-.5,.2],
              schedule=r.sha(r.PREV/'schedule.json'),policy=r.sha(B2),
              versions={p:r.sha(Path(p)) for p in ('e87_p4_branches.py','e87_p4_safety.py','e87_body.py',
                       'e87_body_motion.py','e87_p3_speed.py','e87_link.py','e87_p0.py')})
    f=OUT/'manifest.json'
    if f.exists():assert meta==r.read(f)
    else:r.write(f,meta)
    start=last=time.time()
    old=usage()
    limit=2
    num=len(os.sched_getaffinity(0))
    queue=list(reversed(range(N)))
    live=set()
    total=branches=0
    with ProcessPoolExecutor(62,mp_context=mp.get_context('fork')) as pool:
        while queue or live:
            while queue and len(live)<limit:live.add(pool.submit(collect,queue.pop()))
            done,live=wait(live,timeout=2,return_when=FIRST_COMPLETED)
            for fut in done:
                branches+=fut.result()
                total+=COUNT
            if time.time()-last>=4:
                cur=usage()
                busy=1.-(cur[1]-old[1])/max(1,cur[0]-old[0])
                old=cur
                last=time.time()
                cap=62 if (ROOT/'eval/dev/scores.json').exists() else 24
                limit=max(2,min(cap,limit+min(3,round((.958-busy)*num))))
                apply(list(pool._processes),limit if len(live)>limit else num)
            r.write(OUT/'progress.json',dict(time=time.time(),start=start,states=total,branches=branches,
                                      live=len(live),limit=limit,goal=N*COUNT))
    pieces=[]
    for k in range(N):
        with np.load(OUT/'parts'/f'{k:04}.npz') as f:pieces.append(dict(f))
    arrays={q:np.concatenate([a[q] for a in pieces]) for q in pieces[0]}
    keys=set(zip(arrays['case'],arrays['cycle'],arrays['ego']))
    assert len(keys)==N*COUNT and not set(arrays['maps'])&{c['map_hash'] for c in schedule[:50]}
    tmp=OUT/'dataset.tmp'
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(OUT/'dataset.npz')
    r.write(OUT/'ready.json',dict(states=total,branches=branches,sha=r.sha(OUT/'dataset.npz')))
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
