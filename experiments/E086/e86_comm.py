"""10 Hz local sensing, 1 Hz planner. One-tick delivery. No access to a peer's live planner."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e86_data import *
from solvers.e50_distributed_runtime import make_peer_message
from solvers.e50_lidar_map import raycast_scan
from tempfile import TemporaryDirectory
from dataclasses import replace

PERIOD={'C1':0,'C2':20,'C3':10,'C4':5,'C5':2,'C6':1,'C7':1}

class Link:
    def __init__(self,g):
        self.g=g;self.stride=PERIOD[g]
        self.last={};self.sent=0;self.ages=[];self.frames=0;self.elapsed=0.
        self.start=0
    def deliver(self,cycle):
        return self.sent-self.start
    def receive(self,i,cycle):
        msg=self.last.get(1-i)
        if msg is None or cycle-msg.timestamp>4:return ()
        age=cycle-msg.timestamp
        assert msg.sender_id!=i and age>=.099999
        self.ages.append(age)
        # Runtime intent age uses the cycle field; preserve fractional seconds.
        return (replace(msg,cycle=msg.timestamp),)
    def advance(self,t,p,q,active,events,obs,plans,trackers,beliefs,maps,boxes,rays):
        start=time.perf_counter()
        self.start=self.sent
        if isinstance(self,Content):self.begin(t,obs,plans)
        n=len(p)-1
        assert n%10==0 and len(q)==len(p)
        for k in range(10):
            tick=10*t+k;stamp=tick/10;j=k*n//10
            for event in events:
                if event['sample']<=j and k:
                    active[int(event['evader'])]=False
                    beliefs[int(event['pursuer'])].capture(int(event['evader']))
            for i in (0,1):
                pos=p[j,i]
                if k:
                    vel=(p[j,i]-p[j-1,i])*n
                    heading=float(np.arctan2(vel[1],vel[0])) if np.linalg.norm(vel)>1e-6 else obs[i].heading
                    scan=raycast_scan(pos,boxes,frame_id='map',stamp=stamp,num_rays=int(rays),max_range=10.)
                    maps[i].update(pos,scan)
                    frame=trackers[i].step(pos.reshape(1,2),q[j],[True],active,[heading],boxes,dt=.1)
                    beliefs[i].update([(a,x[0]) for a,x in enumerate(frame.reports) if x and x[0] is not None],stamp)
                else:
                    vel=obs[i].velocity;heading=obs[i].heading
                self.frames+=1
                if not self.stride or tick%self.stride:continue
                captured=tuple(sorted(beliefs[i].captured))
                reports=beliefs[i].payload()
                prev=self.last.get(i)
                if self.g=='C7' and prev is not None:
                    keys=lambda z:{a['target_id'] for a in z}
                    if (captured==prev.captured and keys(reports)==keys(prev.beliefs)
                        and np.linalg.norm(plans[i].endpoint-prev.intent)<.5
                        and np.linalg.norm(pos-prev.pose)<.5 and stamp-prev.timestamp<2):continue
                self.sent+=1
                msg=make_peer_message(i,self.sent,t,stamp,pos,vel,heading,beliefs=reports,
                        intent=plans[i].endpoint.copy(),captured=captured,ttl=4)
                if isinstance(self,Content):self.publish(i,msg,tick)
                else:self.last[i]=msg
        self.elapsed+=time.perf_counter()-start

class Content(Link):
    """Variants share the same transmit clock, including the reliability controls."""
    def __init__(self,g,ps,c,s,stride):
        super().__init__('C6')
        self.stride=stride
        self.tag=g;self.ps=ps
        self.rng=np.random.default_rng(c['seed']+s)
        self.inbox={};self.queue=[];self.dropped=0
        self.motions={};self.sender={};self.codes={}
        if g=='C8':
            from e85_bridge import future
            self.gate=future('F4',s)
            self.threshold=e.read(OUT/f'gate{s}.json')['threshold']

    def deliver(self,cycle):
        ready=[(t,m) for t,m in self.queue if t<=10*cycle]
        self.queue=[(t,m) for t,m in self.queue if t>10*cycle]
        for t,m in sorted(ready,key=lambda x:x[0]):
            i=m.sender_id
            if i not in self.inbox or self.inbox[i].seq<m.seq:self.inbox[i]=m
        return len(ready)

    def receive(self,i,cycle):
        m=self.inbox.get(1-i)
        if self.tag in ('C14','C15'):
            self.ps[i].code=None
            if m is not None and cycle-m.timestamp<=4:
                raw=self.codes[m.seq]
                assert len(raw)==128 and m.sender_id==1-i
                self.ps[i].code=torch.from_numpy(np.frombuffer(raw,np.float32).copy()).view(1,4,8)
        if m is None or cycle-m.timestamp>4:return ()
        age=cycle-m.timestamp
        assert age>=.099999
        self.ages.append(age)
        return (replace(m,cycle=m.timestamp),)

    def begin(self,t,obs,plans):
        if self.tag=='C8':
            for i,p in self.ps.items():
                h=torch.from_numpy(p.records[-1][0][0])[None]
                self.sender[i]=bool(self.gate.gate(self.gate.encoder(h)[1][0]).item()>=self.threshold)
        if self.tag not in ('C12','C13'):return
        # Reconstruct planned samples solely from the sender's committed polynomial.
        from solvers.e50_distributed_geometry import evaluate_minco_endpoint
        for i,o in obs.items():
            a=plans[i]
            curve=evaluate_minco_endpoint(o.pose,a.endpoint,duration=a.duration,start_velocity=o.velocity,
                       start_acceleration=o.acceleration,pass_through=a.pass_through)
            self.motions[i]=curve['positions']

    def publish(self,i,msg,tick):
        g=self.tag
        if g=='C8' and not self.sender[i]:
            self.sent-=1
            return
        if g in ('C9','C10','C11','C12','C13'):
            intent=None
            if g in ('C11','C13'):intent=self.ps[i].goal.copy()
            if g in ('C12','C13'):
                path=self.motions[i]
                idx=np.minimum(len(path)-1,5*(tick%10)+np.array([10,20,30,40,50]))
                # Project the planned path to B1's two-coordinate intent interface.
                pooled=path[idx].mean(0)
                intent=pooled if intent is None else .5*(intent+pooled)
            msg=replace(msg,intent=intent,beliefs=msg.beliefs if g in ('C10','C13') else ())
        if g in ('C14','C15'):
            p=self.ps[i]
            h=torch.from_numpy(p.records[-1][0][0])[None]
            self.codes[msg.seq]=p.signal.sender(h).numpy().tobytes()
        delay=1
        if g=='I1' and self.rng.random()<.15:
            self.dropped+=1;return
        if g=='I2':
            if 80<=tick%200<110:
                self.dropped+=1;return
            delay=int(self.rng.integers(1,6))
        self.queue.append((tick+delay,msg))
        self.last[i]=msg

def simulate(c,ps,g,n,s=None,*,stride=None):
    if g in PERIOD:link=Link(g)
    else:
        if g=='C8':stride=10
        if stride is None:stride=e.read(OUT/'link.json')['stride']
        link=Content(g,ps,c,s,stride)
    cfg=e.base.settings()
    cfg.update(cycles=n,pursuer_structure='local',search_experiment=None,isolated_planners=ps,
        strict_zero_comm=g=='C1',peer_period=None if g=='C1' else 1,subcycle_link=link)
    with TemporaryDirectory(dir=os.environ['DM_SIM_SCRATCH']) as tmp:
        tr=e.base.geometry.old.play_with_opponent(c,Path(tmp),**cfg)
    T=len(tr['logs'])
    assert (tr['terminal'] or T==n) and link.frames==20*T
    if g=='C1':assert not link.sent and not link.ages
    elif g not in ('C7','C8','I1','I2'):
        assert link.sent==2*len(range(0,10*T,link.stride))
        expected=[(1+(10*t-1)%link.stride)/10 for t in range(1,T) for i in (0,1)]
        np.testing.assert_allclose(link.ages,expected,atol=1e-6)
    for p in ps.values() if g in PERIOD else []:
        for t,r in enumerate(p.records):
            assert bool(r[0][0][-1,-1])==bool(t and g!='C1')
    return tr,dict(packets=link.sent,dropped=getattr(link,'dropped',0),frames=link.frames,mean_age=float(np.mean(link.ages)) if link.ages else None,subcycle_cpu_s=link.elapsed)
