"""Only local observations enter a deployed policy. Online memory is private per car."""
from e83_models import *
from e81_eval import Direct
from e82_eval import Planner as Budget
from functools import lru_cache
import network_search_positions as sim
from e83_status import MAIN,local_tags,remote_tags
from torch.distributions import Normal,Categorical

OWNER=remote_tags if IS_TITAN else [g for g in MAIN if not g.endswith('il')]+local_tags
def family(g):
    if g.startswith('A'):return 'goal'
    return dict(B1='short',B3='short',B4='long',SP='long',DF='diff',WM='world',W1='world')[g]
def initial(g,s):
    k=family(g)
    return (LAST/'H' if k=='long' else OUT/k)/f'{s}.pt'
def weights(g,s,k):
    return initial(g,s) if k==0 else OUT/g/'ckpt'/f'{s}_{k}.pt'
@lru_cache(16)
def policy(g,s,k):
    if g.startswith('E'):
        if g!='EA':return None
        model=Policy('A')
        model.load_state_dict(load(LAST/'A'/f'{s}.pt')['net'])
    else:
        model=build(family(g))
        model.load_state_dict(load(weights(g,s,k))['net'])
    return model.eval()

def normal(mu,g):
    return Normal(mu,.55 if g.startswith('A') else .13)

class DirectPolicy:
    def __init__(self,g,model,sample):
        self.g,self.net,self.sample=g,model,sample
        self.state=None
        self.rows=[]
    def __call__(self,h):
        if self.g in ('B1','B3'):z=self.net.encode(h)[0][:,-1]
        else:
            out,self.state=self.net.encode(h[:,-1:],self.state)
            z=out[:,0]
        p,logits,_=self.net.generate(z)
        if self.sample:
            dist=Categorical(logits=logits)
            j=dist.sample()
            gauss=normal(p[0,j.item(),:2],self.g)
            a=gauss.sample()
            lp=dist.log_prob(j).item()+gauss.log_prob(a).sum().item()
            self.rows.append((1,j.item(),*a.tolist(),lp))
            p[0,j.item(),:2]=a
            logits[0,j.item()]=logits.max()+1
        return p[:,:,:2],p[:,:,2],p[:,:,3]-.5,logits

class GoalPlanner(e.Driver):
    def __init__(self,c,g,net,sample):
        super().__init__(c,8)
        self.g,self.brain,self.explore_goal=g,net,sample
        assert not self.sample
        self.local_only=self.independent_actions=True
        self.net=self.policy_rank
        self.tag=g
        self.state=None
        self.rows=[]
        self.goal=None
        self.period=4 if g in ('A2','A4','DF') else 1
        self.refresh=0
        self.early=0
        self.goals=[]
    def advance(self,o):
        assert len(self.rows)==o.cycle
        h=torch.from_numpy(self.memory[o.agent_id].sequence(o.cycle)[-1])[None,None]
        z,self.state=self.brain.encode(h,self.state)
        renew=self.goal is None or o.cycle>=self.refresh or np.linalg.norm(self.goal-o.pose)<.35
        if not renew:
            self.rows.append((0,0,0.,0.,0.))
            return
        if o.cycle<self.refresh:self.early+=1
        self.refresh=o.cycle+self.period
        if self.g=='DF':
            # A single reproducible sampled four-step path per refresh.
            a=self.brain.draw(z[:,0],torch.randn(1,8))[0,-1]
            lp=0.
        else:
            mu=self.brain.mean(z[:,0])[0]
            d=normal(mu,self.g)
            a=d.sample() if self.explore_goal else mu
            lp=d.log_prob(a).sum().item()
        self.rows.append((1,0,*a.tolist(),lp))
        delta=a.numpy().copy()
        delta*=min(1.,4.5/max(1e-6,np.linalg.norm(delta)))
        if self.g in ('A1','A2'):
            # Project the same policy request onto lidar rays and three radii.
            scan=o.lidar_scan
            angle=scan.angles[::16]
            unit=np.column_stack((np.cos(angle),np.sin(angle)))
            radii=np.minimum(np.maximum(0,scan.ranges[::16,None]-.15),[1.5,3.,4.5])
            bank=(unit[:,None]*radii[:,:,None]).reshape(-1,2)
            delta=bank[np.linalg.norm(bank-delta,axis=1).argmin()]
        self.goal=np.clip(o.pose+delta,-9,9)
        self.goals.append((o.cycle,*o.pose,*self.goal))
    def select(self,o,pools):
        self.advance(o)
        self.delta=torch.as_tensor(self.goal-o.pose,dtype=torch.float32)
        return super().select(o,pools)
    def policy_rank(self,h,x):
        # Identical MINCO-tested local tracker in all four cells, no pursuit reward.
        return -torch.linalg.vector_norm(x[:,:,44:46]-self.delta,dim=2)-.25*torch.linalg.vector_norm(x[:,:,:2]-self.delta,dim=2)
    def __call__(self,obs,ctrls,world):
        result=super().__call__(obs,ctrls,world)
        if len(self.rows)<len(self.records):self.advance(next(iter(obs.values())))
        return result

class Fixed(e.Driver):
    def __init__(self,c,g,s,i):
        super().__init__(c,8)
        self.local_only=True
        self.g=g
        self.rng=np.random.default_rng(c['seed']+s*2+i)
    def select(self,obs,pools):
        self.budget=4 if self.g=='E4' or (self.g=='ER' and self.rng.random()<.3602) else 8
        return super().select(obs,pools)

class Tree:
    def __init__(self,z,acts):
        self.z=z
        self.actions=acts
        self.visits=np.zeros(len(acts))
        self.sums=np.zeros(len(acts))
        self.children={}
    def simulate(self,model,depth):
        j=int(np.argmax(self.sums/self.visits.clip(1)+.5*np.sqrt(1+self.visits.sum())/(1+self.visits)))
        if j not in self.children:
            z=model.trans(self.actions[j:j+1],self.z)
            menu=model.menu(z).reshape(8,5)
            n=max(1,int((menu[:,4]>0).sum()))
            self.children[j]=Tree(z,menu[:n,:4])
            value=float(model.value(z).sigmoid())
        elif depth<=1:value=float(model.value(self.children[j].z).sigmoid())
        else:value=self.children[j].simulate(model,depth-1)
        self.visits[j]+=1
        self.sums[j]+=value
        return value

class Imagined(e.Driver):
    def __init__(self,c,g,net):
        super().__init__(c,8)
        self.g,self.brain=g,net
        self.local_only=self.independent_actions=True
        self.net=self.policy_rank
        self.tag=g
        self.state=None
        self.scored=0
    def select(self,o,pools):
        h=torch.from_numpy(self.memory[o.agent_id].sequence(o.cycle)[-1])[None,None]
        z,self.state=self.brain.encode(h,self.state)
        self.z=z[:,0]
        return super().select(o,pools)
    def policy_rank(self,h,x):
        self.scored+=1
        acts=x[0,:,[0,1,38,43]]
        if self.g=='W1':
            u=self.brain.trans(acts,self.z.expand(len(acts),-1).contiguous())
            v=self.brain.value(u).sigmoid().flatten()
        else:
            root=Tree(self.z,acts)
            for _ in range(32):root.simulate(self.brain,3)
            v=torch.as_tensor(root.sums/root.visits.clip(1),dtype=torch.float32)
        return x[:,:,42]+v[None]

def make(c,g,net,s,sample,i):
    if g.startswith('A') or g=='DF':return GoalPlanner(c,g,net,sample)
    if g.startswith('W'):return Imagined(c,g,net)
    if g=='EA':return Budget(c,net,'A')
    if g.startswith('E'):return Fixed(c,g,s,i)
    p=Direct(net)
    p.model=DirectPolicy(g,net,sample)
    return p

@torch.inference_mode()
def play(c,g,s,k,cycles=80,sample=False,round_id=0):
    assert g in OWNER
    torch.manual_seed(c['seed']+s*1000+round_id)
    pi=policy(g,s,k)
    ps={i:make(c,g,pi,s,sample,i) for i in (0,1)}
    old=sim.StudentEvader
    opp=[]
    if g=='SP' and sample:
        class Learner(old):
            def __init__(self,*args,**kw):
                super().__init__(*args,**kw)
                if k:self.net.load_state_dict(load(weights(g,s,k))['evader'])
                def explore(net,args,mu):
                    d=Normal(mu,.22)
                    a=d.sample()
                    opp.append(torch.cat([args[0].flatten(),a.flatten(),d.log_prob(a).sum().view(1)]).numpy())
                    return a
                self.net.register_forward_hook(explore)
        sim.StudentEvader=Learner
    try:tr=m.run(c,2,ps,cycles)
    finally:sim.StudentEvader=old
    if g=='SP' and sample:assert len(opp)==len(tr['logs']) and len(opp[0])==55
    return tr,ps,opp
