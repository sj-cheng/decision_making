"""One lane interleaves independent seeds, barriers per policy version, no off-policy samples."""
from e84_actor import *
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E083")]

from e83_ppo import Value,ppo,norm
from e83_models import gpu
import subprocess
from concurrent.futures import ProcessPoolExecutor,as_completed
from e84_data import archive

def sample_path(g,s,k,c):
    return OUT/g/str(s)/f'batch{k}'/(c['case']+'.npz')
def batch(g,s,k):
    cs=cases('train')
    rng=np.random.default_rng(84000+k)
    p=None
    if g=='G3' and k>1:
        counts=load(checkpoint(g,s,k-1))['counts']
        w=np.array([(1+counts.get(c['case'],[0,0])[0])/(2+sum(counts.get(c['case'],[0,0]))) for c in cs])
        p=.3/len(w)+.7*w/w.sum()
    return [cs[i] for i in rng.choice(len(cs),32,replace=False,p=p)]
def rollout(job,trial=False):
    g,s,k,c=job
    path=sample_path(*job)
    if not trial and path.exists():return
    tr,ps=play(c,g,s,k-1,True,7 if trial else 80)
    T=len(tr['logs'])
    h=np.stack([r[0] for r in m.records(ps)]).reshape(T,2,4,432)
    a=np.stack([p.rows if g.startswith('C') else p.model.rows for p in ps.values()],1).astype('f')
    assert a.shape[:2]==(T,2) and np.isfinite(a).all() and np.isfinite(h).all()
    assert np.all(h[:,:,-1,277]==np.arange(2))
    data=dict(h=h,a=a,win=np.float32(len(tr['captures'])==2))
    if trial:return data
    archive(path,**data)

class CounterValue(Value):
    # For each agent, estimate return conditional on the other agent's sampled action.
    def __init__(self):
        super().__init__()
        self.peer=nn.Sequential(nn.Linear(131,96),nn.SiLU(),nn.Linear(96,1))
    def forward(self,h,a):
        z=self.gru(h[:,:,:,-1].flatten(2))[0]
        return self.peer(torch.cat([z[:,:,None].expand(-1,-1,2,-1),a.flip(2)[:,:,:,1:4]],-1)).sigmoid().squeeze(-1)

def terms(pi,g,h,a,returns):
    mask=a[...,0]>0
    y=a[mask]
    zero=y.new_zeros(())
    if g.startswith('C'):
        b,t=h.shape[:2]
        z=pi.encode(h[:,:,:,-1].transpose(1,2).reshape(2*b,t,432))[0]
        z=z.reshape(b,2,t,-1).transpose(1,2)[mask]
        dist,mu=pi.distribution(z)
        j=y[:,1].long()
        lp=dist.log_prob(j)*y[:,5]
        aux=zero
        if g=='C3':
            mu=mu[torch.arange(len(y),device=y.device),j]
            q=pi.head(torch.cat([z,mu],-1)).flatten()
            aux=.2*F.mse_loss(q.sigmoid(),returns[mask])
        lp=lp+Normal(mu,.55).log_prob(y[:,2:4]).sum(-1)*y[:,6]
        if g=='C4':
            u=pi.low(torch.cat([z,y[:,7:9]],-1)).tanh()
            lp=lp+Normal(u,.2).log_prob(y[:,9:11]).sum(-1)
        return lp,aux
    z=pi.encode(h[mask])[0][:,-1]
    p,l,_=pi.generate(z)
    j=y[:,1].long()
    mu=p[torch.arange(len(j),device=y.device),j,:2]
    lp=Categorical(logits=l).log_prob(j)+Normal(mu,.13).log_prob(y[:,2:4]).sum(-1)
    aux=zero
    if g=='D2':
        # Supervision only. Predict peer motion two seconds ahead from own history.
        target=torch.zeros_like(h[:,:,:,-1,256:258])
        target[:,:-2]=(h[:,2:,:,-1,256:258]-h[:,:-2,:,-1,256:258]).flip(2)*10
        valid=torch.zeros_like(mask);valid[:,:-2]=mask[:,2:].flip(2)
        aux=.1*(F.smooth_l1_loss(pi.intent(z),target[mask],reduction='none').mean(-1)*valid[mask]).mean()
    return lp,aux

def update(g,s,k,dev,trial=None):
    torch.manual_seed(s)
    pi,w=restore(g,s,k-1)
    pi=pi.to(dev)
    critic=(CounterValue() if g=='D4' else Value()).to(dev)
    opt=torch.optim.AdamW([dict(params=pi.parameters(),lr=4e-5),dict(params=critic.parameters(),lr=.0005)])
    if k>1 or g=='A':
        critic.load_state_dict(w['critic']);opt.load_state_dict(w['opt'])
    torch.manual_seed(84000+k+s)
    counts=w.get('counts',{})
    episodes=[]
    if trial is not None:episodes=[trial]
    else:
        for c in batch(g,s,k):
            with np.load(sample_path(g,s,k,c)) as f:ep=dict(f)
            episodes.append(ep)
            if g=='G3':counts.setdefault(c['case'],[0,0])[int(ep['win'])]+=1
    def pad(key):
        return nn.utils.rnn.pad_sequence([torch.as_tensor(ep[key]) for ep in episodes],batch_first=True).to(dev)
    h,a=pad('h'),pad('a')
    n=torch.tensor([len(ep['a']) for ep in episodes],device=dev)
    wins=torch.tensor([float(ep['win']) for ep in episodes],device=dev)
    left=n[:,None]-1-torch.arange(h.size(1),device=dev)[None]
    valid=(left>=0)[:,:,None].expand(-1,-1,2)
    targets=(wins[:,None]*.99**left.clamp_min(0))[:,:,None].expand_as(valid)
    chosen=a[...,0]>0
    def values(x,y):
        return critic(x,y) if g=='D4' else critic(x)[:,:,None].expand(-1,-1,2)
    with torch.no_grad():
        lp,_=terms(pi,g,h,a,targets)
        torch.testing.assert_close(lp,a[...,4][chosen],rtol=.003,atol=.005)
        v=values(h,a)
        raw=targets-v
        if g.startswith('D'):
            gae=0.
            for t in reversed(range(h.size(1))):
                nxt=v[:,t+1]*valid[:,t+1] if t+1<h.size(1) else 0.
                td=(left[:,t,None]==0)*wins[:,None]+.99*nxt-v[:,t]
                gae=(td+.99*.95*gae)*valid[:,t]
                raw[:,t]=gae
        adv=torch.zeros_like(raw)
        adv[chosen]=norm(raw[chosen])
    total=w.get('total',0)+int(n.sum())
    for group,base in zip(opt.param_groups,(4e-5,.0005)):
        group['lr']=base*max(.2,1-total/(1250000 if g=='A' else 150000))
    updates=0
    for epoch in range(4):
        for ix in torch.randperm(len(episodes),device=dev).split(8):
            u=a[ix];mask=u[...,0]>0
            lp,aux=terms(pi,g,h[ix],u,targets[ix])
            old=u[...,4][mask]
            delta=lp-old
            kl=float((delta.exp()-1-delta).mean().detach())
            if kl>.04:break
            loss=ppo(lp,old,adv[ix][mask])+aux+.5*F.mse_loss(values(h[ix],u)[valid[ix]],targets[ix][valid[ix]])
            opt.zero_grad();loss.backward()
            for group in opt.param_groups:torch.nn.utils.clip_grad_norm_(group['params'],.5,error_if_nonfinite=True)
            opt.step();updates+=1
        if kl>.04:break
    assert updates>0
    print(time.ctime(),g,s,k,'steps',int(n.sum()),'total',total,'wins',int(wins.sum()),'updates',updates,'KL',kl,'loss',float(loss.detach()))
    if trial is None:
        state=dict(net=pi.state_dict(),critic=critic.state_dict(),opt=opt.state_dict(),total=total,wins=int(wins.sum()),counts=counts,updates=updates)
        e.chunks.atomic(state,checkpoint(g,s,k))

if __name__=='__main__' and sys.argv[1]=='update':
    cap=OUT/'logs/A_two_cpus'
    dedicated=cap.exists() and all(row.startswith('A:') for row in sys.argv[2:])
    if dedicated:
        for thread in Path('/proc/self/task').iterdir():
            try:os.sched_setaffinity(int(thread.name),{94,95})
            except ProcessLookupError:pass
    dev=gpu()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for row in sys.argv[2:]:
        g,s,k=row.split(':')
        update(g,int(s),int(k),dev)


    if dedicated and cap.exists():
        # Release CUDA before collecting the next batch in a clean CPU process.
        os.execv(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve().with_name("e84_train.py")),'--limited-A'])
