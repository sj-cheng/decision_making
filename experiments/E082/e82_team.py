"""J/K. Same joint value network. K receives a delayed distribution over three local routes."""
import fcntl,sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e82_models import Policy,SEEDS,OLD,OUT,nn,np,torch,F,m,e,device,step,IS_TITAN
from e82_eval import Planner
ROOT=OUT/'J'

def packet(pose,x):
    p=np.zeros((3,3),dtype='f')
    if len(x):
        order=np.argsort(-x[:,42],kind='stable')[:3]
        w=x[order,42]
        w=np.exp(w-w.max())
        p[:len(w),:2]=pose+x[order,:2]
        p[:len(w),2]=w/w.sum()
    return p

def dataset(split,dev):
    with np.load(OLD/f'B_{split}.npz') as data:
        h,b,y=[data[k] for k in ('h','b','y')]
    messages=[]
    targets=[]
    ptr=0
    for c in m.cases(split):
        with np.load(m.OUT/split/'menus'/(c['case']+'.npz')) as f:
            history,x,n,groups=[f[k] for k in ('h','x','n','groups')]
        pose=history[:,-1,256:258]*10
        for t,i,*ids in groups:
            own=2*t+i
            peer=own^1
            assert np.array_equal(h[ptr],history[own]) and np.array_equal(b[ptr],x[own,ids[:4]])
            msg=np.zeros((3,3),'f')
            if t:
                sent=2*(t-(1 if t%2 else 2))+1-i
                assert sent//2<t and sent//2%2==0
                msg=packet(pose[sent],x[sent,:n[sent]])
            messages.append(msg)
            # Current peer actions are labels only. Never available to the online decision maker.
            targets.append(pose[peer]-pose[own]+x[peer,ids[4:],:2])
            ptr+=1
    assert len(y)==ptr
    return [torch.as_tensor(np.asarray(a),device=dev) for a in (h,b,y,messages,targets)]

class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(432,96),nn.LayerNorm(96),nn.SiLU())
        self.rnn=nn.GRU(96,96,batch_first=True)
        self.intent=nn.Sequential(nn.Linear(99,64),nn.SiLU(),nn.Linear(64,3))
        self.q=nn.Sequential(nn.Linear(96+62+2,96),nn.SiLU(),nn.Linear(96,1))
    def forward(self,h,x,p,targets=None):
        z=self.rnn(self.local(h))[0][:,-1]
        rel=p[:,:,:2]-h[:,-1,None,256:258]*10
        valid=p[:,:,2]>0
        rel=torch.where(valid[:,:,None],rel,torch.zeros_like(rel))
        a=self.intent(torch.cat([z[:,None].expand(-1,3,-1),rel,p[:,:,2:]],2))
        logits=a[:,:,2]+p[:,:,2].clamp_min(1e-8).log()
        prob=logits.masked_fill(~valid,-1e8).softmax(1)
        pred=rel+a[:,:,:2]
        other=pred if targets is None else targets
        pair=torch.cat([z[:,None].expand(-1,x.size(1),-1),x],2)
        val=self.q(torch.cat([pair[:,:,None].expand(-1,-1,other.size(1),-1),
                              other[:,None].expand(-1,x.size(1),-1,-1)],3)).squeeze(-1)
        return val,pred,prob
def objective(net,items,drop):
    h,b,y,p,t=items
    if drop:p=torch.zeros_like(p)
    val,pred,pr=net(h,b,p,t)
    distance=F.smooth_l1_loss(pred,t[:,:1].expand_as(pred),reduction='none').sum(2)
    motion=-torch.logsumexp(pr.clamp_min(1e-9).log()-distance,1).mean()
    better=y[:,:,None]>y[:,None,:]
    rank=(F.softplus(val[:,None,:]-val[:,:,None])*better).sum()/better.sum().clamp_min(1)
    return rank+.2*F.binary_cross_entropy_with_logits(val,y)+.5*motion
def train():
    assert not IS_TITAN
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dev=device()
        tr,va=[dataset(k,dev) for k in ('train','valid')]
        print('train/valid',len(tr[0]),len(va[0]),flush=True)
        for s in SEEDS:
            path=ROOT/f'{s}.pt'
            if path.exists():continue
            torch.manual_seed(s)
            net=Joint().to(dev)
            opt=torch.optim.AdamW(net.parameters(),lr=.00035)
            best=float('inf')
            for it in range(1,1601):
                r=torch.randint(len(tr[0]),(64,),device=dev)
                step(net,opt,objective(net,[v[r] for v in tr],it%2==0))
                if it%50:continue
                with torch.no_grad():
                    loss=float(.5*(objective(net,va,True)+objective(net,va,False)))
                    assert np.isfinite(loss)
                    if loss<best:
                        best=loss
                        state=dict(net={k:v.cpu().clone() for k,v in net.state_dict().items()},loss=best,it=it)
            e.chunks.atomic(state,path)
            print('saved',s,state['it'],best,flush=True)
        e.save(ROOT/'trained.json',dict(seeds=list(SEEDS)))

def load_team(g,s):
    net=Joint()
    net.load_state_dict(torch.load(ROOT/f'{s}.pt',map_location='cpu',weights_only=True)['net'])
    return net.eval()

class TeamDriver(e.Driver):
    def __init__(self,c,g,net,deliver,send):
        super().__init__(c,8)
        self.tag=g
        self.local_only=self.independent_actions=True
        self.net=self.scores
        self.joint_net=net
        self.deliver,self.send=deliver,send
        self.received=self.sent=self.flips=0
    def scores(self,h,x):
        v,_,pr=self.joint_net(h,x,torch.from_numpy(self.extra)[None])
        base=x[:,:,42]
        score=(v.sigmoid()*pr[:,None]).sum(2)
        q=base+.4*(score-score.gather(1,base.argmax(1,keepdim=True)))
        if self.extra[:,2].sum()>0:
            u,_,w=self.joint_net(h,x,torch.zeros(1,3,3))
            self.flips+=int(q.argmax()!= (base+.4*(u.sigmoid()*w[:,None]).sum(2)).argmax())
        return q
    def __call__(self,obs,ctrls,world):
        i,o=next(iter(obs.items()))
        self.extra=np.zeros((3,3),'f')
        if self.tag=='K' and o.peer_messages:
            (msg,)=o.peer_messages
            assert msg.sender_id==1-i and msg.cycle<o.cycle and o.cycle-msg.cycle in (1,2)
            self.extra=self.deliver(msg)
            self.received+=1
        plans,stats=super().__call__(obs,ctrls,world)
        if self.tag=='K' and o.cycle%2==0:
            self.send(o.cycle,packet(o.pose,self.records[-1][0][1]))
            self.sent+=1
        return plans,stats

def play(g,c,net,cycles):
    # Simulated 36-byte payload, keyed to the actual delivered packet. No planner references.
    channel={}
    def send(i,t,p):
        assert p.nbytes==36 and (i,t) not in channel
        channel[i,t]=p.tobytes()
    def receive(msg):
        return np.frombuffer(channel[msg.sender_id,msg.cycle],dtype='f').reshape(3,3).copy()
    ps={i:TeamDriver(c,g,net,receive,lambda t,p,i=i:send(i,t,p)) for i in (0,1)}
    tr=m.run(c,2,ps,cycles)
    count=len(tr['logs'])
    assert all(p.received==(count-1 if g=='K' else 0) for p in ps.values())
    return tr,dict(checks=sum(v[0] for p in ps.values() for v in p.measurements),
                   extra_bytes=36*len(channel),uses=sum(p.received for p in ps.values()),
                   intent_flips=sum(p.flips for p in ps.values()),modified=sum(r[2]!=r[3] for r in m.records(ps)))
if __name__=='__main__':train()
