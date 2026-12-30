"""E85 additional policies. All inputs are causal, peer payloads are simulated bytes."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e85_bridge import Head, packet, features, score, future, ROOT, GROUPS
from e85_data import OUT,e,torch,np,m,SEEDS,time
from e85_eval import trained,RoutePlanner,result
from e85_budget import Budget,Driver
from e83_models import load
from e83_runtime import Direct, DirectPolicy
from functools import lru_cache
from solvers.e52_hmcts import LocalSnapshot

@lru_cache(6)
def models(g,s):
    if g=='H2':
        state=load(OUT/g/f'{s}.pt')
        net=Budget()
        net.load_state_dict(state['net'])
        return net.eval(),state['level']
    net=Head()
    net.load_state_dict(load(ROOT/g/f'{s}.pt')['net'])
    return net.eval(),future(g,s)

class Cooperation(e.Driver):
    def __init__(self,c,g,s,channel):
        super().__init__(c,8)
        self.tag=g
        self.local_only=self.independent_actions=True
        self.head,self.forecaster=models(g,s)
        self.net=self.bridge_rank
        self.channel=channel
        self.sent=self.uses=self.calls=self.changes=0

    def bridge_rank(self,h,x):
        self.calls+=1
        q=score(self.head,features(self.forecaster,h,x,self.payload))
        self.changes+=int(q.argmax()!=x[:,:,42].argmax())
        return q

    def __call__(self,obs,ctrls,world):
        i,o=next(iter(obs.items()))
        start=time.perf_counter()
        self.payload=torch.zeros(1,16)
        comm=self.tag.startswith('F')
        if comm and o.peer_messages:
            msg,=o.peer_messages
            assert msg.sender_id==1-i and o.cycle-msg.cycle in (1,2) and msg.cycle%2==0
            raw=self.channel[1-i,msg.cycle]
            if raw:
                self.payload[0,:len(raw)//4]=torch.from_numpy(np.frombuffer(raw,'f').copy())
                self.uses+=1
        overhead=time.perf_counter()-start
        plans,stats=super().__call__(obs,ctrls,world)
        start=time.perf_counter()
        if comm and o.cycle%2==0:
            h=self.records[-1][0][0]
            v=packet(self.forecaster,torch.from_numpy(h)[None])
            assert v.numel() in (8,16) and torch.isfinite(v).all()
            data=b'' if self.tag=='F4' and not v.any() else v.numpy().tobytes()
            self.channel[i,o.cycle]=data
            self.sent+=len(data)
        stats['agent_planning_ms'][str(i)]+=1000*(overhead+time.perf_counter()-start)
        return plans,stats

def lookahead(o,target):
    # Local visibility graph on a 20 cm grid. Final movement still goes through MINCO.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    snap=LocalSnapshot(o.local_map)
    if snap.segment_safe(o.pose,target):return target
    n=55
    u=np.arange(n)
    xy=o.pose+(np.stack(np.meshgrid(u,u),-1)-n//2)*.2
    ok=(np.abs(xy)<=9).all(2)
    for b in snap.boxes:
        ok &= ~((xy>=b[:,0]-.11)&(xy<=b[:,1]+.11)).all(2)
    mid=n*n//2
    ok.flat[mid]=True
    ids=u[:,None]*n+u
    pairs=[(ids[:-1],ids[1:]),(ids[:,:-1],ids[:,1:])]
    a,b=[np.concatenate([p[j].ravel() for p in pairs]) for j in (0,1)]
    keep=ok.ravel()[a]&ok.ravel()[b]
    graph=csr_matrix((np.ones(keep.sum()),(a[keep],b[keep])),shape=(n*n,n*n))
    dist,prev=dijkstra(graph,indices=mid,directed=False,return_predecessors=True)
    points=xy.reshape(-1,2)
    j=int(np.argmin(np.linalg.norm(points-target,axis=1)+.01*dist))
    while j!=mid:
        if np.linalg.norm(points[j]-o.pose)<=2 and snap.segment_safe(o.pose,points[j]):
            return points[j]
        j=prev[j]
    return target

class Routed(RoutePlanner):
    def advance(self,o):
        super().advance(o)
        self.goal=lookahead(o,self.goal)

class Longer(DirectPolicy):
    def __init__(self,net):
        super().__init__('B1',net,False)
        self.last=[]

    def __call__(self,h):
        self.last=(self.last+[h[:,-1]])[-12:]
        seq=[self.last[-1]]*(12-len(self.last))+self.last
        return super().__call__(torch.stack(seq,1))

@torch.inference_mode()
def episode(job):
    g,s,c,n=job
    path=result(g,s,c)
    if n==80 and path.exists():
        row=e.read(path)
        assert row['arm']==f'{g}_{s}' and row['case']==c['case'] and len(row['latency'])==row['cycles']*2
        return
    channel={}
    if g=='H2':ps={i:Driver(c,*models(g,s)) for i in range(2)}
    elif g=='B5':ps={i:Routed(c,'B1',trained('B1',s)) for i in range(2)}
    elif g.startswith('A'):
        ps={i:Direct(None) for i in range(2)}
        for p in ps.values():
            net=trained(g,s)
            p.model=Longer(net) if g in ('A4','A6') else DirectPolicy('B1',net,False)
    elif g.startswith('E'):
        from e85_rl import Player
        k=e.read(OUT/g/str(s)/'ready.json')['k']
        ps={i:Player(g,s,k,False) for i in range(2)}
    else:
        assert g in GROUPS
        ps={i:Cooperation(c,g,s,channel) for i in range(2)}
    torch.manual_seed(c['seed']+s*1000)
    start=time.perf_counter()
    tr=m.run(c,2,ps,n)
    latency=[r['sensor_stats'][i]['local_decision_ms']+r['sensor_stats'][i]['message_ms']+a['executor_ms']
             for r in tr['logs'] for i,a in r['minco'].items()]
    assert len(latency)==2*len(tr['logs']) and np.isfinite(latency).all()
    def total(k):return sum(getattr(p,k,0) for p in ps.values())
    diag=dict(payload_bytes=total('sent'),payload_uses=total('uses'),changes=total('changes'),
              calls=total('calls'),fallback=total('fallbacks'))
    if g=='H2':
        budgets=[b for p in ps.values() for b in p.counts]
        diag.update(budgets=budgets,checks=sum(v[0] for p in ps.values() for v in p.measurements))
        assert set(budgets)<={2,4,6,8} and budgets
    elif g.startswith('F'):
        assert len(channel)==2*((len(tr['logs'])+1)//2)
        if g!='F4':assert diag['payload_uses']==2*(len(tr['logs'])-1)
    if n<80:
        if g.startswith('A'):assert sum(p.checks for p in ps.values())>0
        elif g!='H2' and not g.startswith('E'):assert diag['calls']>0
        return diag
    e.save(path,dict(case=c['case'],layout=c['layout'],arm=f'{g}_{s}',host='main',latency=latency,
          seconds=time.perf_counter()-start,**diag,**e.base.geometry.outcome(tr)))
