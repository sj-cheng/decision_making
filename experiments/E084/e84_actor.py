"""Only private histories and the ordinary delayed packet enter these actors."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e83_runtime import GoalPlanner,Direct,DirectPolicy,Normal,Categorical,sim
from e83_models import Policy,Goal,nn,F,load
from e84_data import *
from functools import lru_cache

class Team(Policy):
    def __init__(self,g):
        super().__init__('H')
        self.variant=g
        if g=='D2':self.intent=nn.Linear(128,2)
        if g=='D3':
            self.message=nn.Linear(4,128)
            self.attn=nn.MultiheadAttention(128,4,batch_first=True)
            self.gate=nn.Linear(256,1)
    def encode(self,h,state=None):
        z,state=super().encode(h,state)
        if self.variant=='D3':
            msg=h[...,428:]
            kv=self.message(msg)
            # Every token is already received, and only the last query is used.
            u=self.attn(z[:,-1:],kv,kv,need_weights=False)[0]
            q=z[:,-1:]
            z=q+u*self.gate(torch.cat([q,u],-1)).sigmoid()*msg[:,:,-1:].amax(1,keepdim=True)
        return z,state

class Tactical(Goal):
    def __init__(self,g):
        super().__init__()
        self.g=g
        self.head=nn.Linear(128,4)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        if g=='C3':
            self.head=nn.Sequential(nn.Linear(130,128),nn.SiLU(),nn.Linear(128,1))
            self.register_buffer('offset',torch.tensor([[0.,0.],[.9,0.],[-.9,0.],[0.,.9],[0.,-.9]]))
        if g=='C4':
            self.low=nn.Linear(130,2)
            nn.init.zeros_(self.low.weight);nn.init.zeros_(self.low.bias)
    def distribution(self,z):
        mu=self.mean(z)
        if self.g=='C3':
            bank=mu[:,None]+self.offset
            scores=self.head(torch.cat([z[:,None].expand(-1,5,-1),bank],2)).squeeze(-1)
            return Categorical(logits=3*scores),bank
        logits=self.head(z)
        return Categorical(logits=logits[:,:2] if self.g=='C2' else logits),mu

class Hierarchy(GoalPlanner):
    def __init__(self,c,net,sample):
        super().__init__(c,'A3',net,sample)
        self.kind=net.g
    def advance(self,o):
        assert len(self.rows)==o.cycle
        h=torch.from_numpy(self.memory[o.agent_id].sequence(o.cycle)[-1])[None,None]
        z,self.state=self.brain.encode(h,self.state)
        z=z[:,0]
        dist,mu=self.brain.distribution(z)
        def choose(d):
            return d.sample() if self.explore_goal else (d.probs.argmax(-1) if isinstance(d,Categorical) else d.mean)
        renew=self.goal is None or o.cycle>=self.refresh or np.linalg.norm(self.goal-o.pose)<.35
        mode=0;cat=0;lp=0.;a=torch.zeros(2);low=torch.zeros(2)
        if self.kind=='C2':
            if not renew:
                mode=int(choose(dist));cat=1
                lp=dist.log_prob(torch.tensor(mode)).item()
                renew=bool(mode)
            self.period=4
        elif renew:
            mode=int(choose(dist));cat=1
            lp=dist.log_prob(torch.tensor(mode)).item()
            self.period=mode+1 if self.kind in ('C1','C4') else 1
        if renew:
            if self.kind=='C3':mu=mu[:,mode]
            proposal=Normal(mu[0],.55)
            a=choose(proposal);lp+=proposal.log_prob(a).sum().item()
            self.refresh=o.cycle+self.period
            delta=a.numpy().copy();delta*=min(1.,4.5/max(1e-6,np.linalg.norm(delta)))
            self.goal=np.clip(o.pose+delta,-9,9)
            self.goals.append((o.cycle,*o.pose,*self.goal))
        target=torch.as_tensor(self.goal-o.pose,dtype=torch.float32)
        if self.kind=='C4':
            d=Normal(self.brain.low(torch.cat([z[0],target])).tanh(),.2)
            low=choose(d);lp+=d.log_prob(low).sum().item()
        self.request=target+low
        self.rows.append((int(renew or cat or self.kind=='C4'),mode,*a.tolist(),lp,cat,int(renew),*target.tolist(),*low.tolist()))
    def policy_rank(self,h,x):
        self.delta=self.request
        return super().policy_rank(h,x)

def actor(g):
    return Tactical(g) if g.startswith('C') else Team(g)
def initial(g,s):
    if g.startswith('C'):return PREV/'goal'/f'{s}.pt'
    return PREV/'B3/ckpt'/f'{s}_6.pt'
def checkpoint(g,s,k):
    return OUT/g/str(s)/f'{k}.pt' if k else initial(g,s)
def restore(g,s,k):
    net=actor(g)
    w=load(checkpoint(g,s,k))
    diff=net.load_state_dict(w['net'],strict=bool(k))
    assert not diff.unexpected_keys and all(x.startswith(('head.','intent.','gate.','message.','attn.','low.','offset')) for x in diff.missing_keys)
    return net,w
@lru_cache(6)
def cached(g,s,k):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s)
        return restore(g,s,k)[0].eval()
def players(c,g,net,sample):
    ps={}
    for i in (0,1):
        if g.startswith('C'):p=Hierarchy(c,net,sample)
        else:
            p=Direct(net)
            p.model=DirectPolicy('B3',net,sample)
        ps[i]=p
    return ps
@torch.inference_mode()
def play(c,g,s,k,sample,cycles=80):
    torch.manual_seed(c['seed']+s*1000+k)
    ps=players(c,g,cached(g,s,k),sample)
    old=sim.StudentEvader
    if sample and g in ('G1','G2'):
        class Opponent(old):
            def __init__(self,*args,**kw):
                super().__init__(*args,**kw)
                if g=='G1':self.simulations=4 if k<8 else 12 if k<24 else 32
                else:
                    idx=(c['seed']+k+s)%19
                    if idx:
                        file=PREV/'SP/ckpt'/f'{771+(idx-1)//6}_{1+(idx-1)%6}.pt'
                        self.net.load_state_dict(load(file)['evader'])
        sim.StudentEvader=Opponent
    try:tr=m.run(c,2,ps,cycles)
    finally:sim.StudentEvader=old
    return tr,ps
