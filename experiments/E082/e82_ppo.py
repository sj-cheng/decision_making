"""L. Recurrent actor, centralized recurrent baseline. Only training can read both histories."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import os,sys,fcntl,subprocess
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e82_models import Policy,OUT,SEEDS,IS_TITAN,e,m,torch,nn,np,F,device,causal
from e82_eval import Planner
torch.set_num_threads(1)
ROOT=OUT/'L'
ROUNDS=6
def ckpt(s,k):
    return ROOT/f'{s}_{k}.pt' if k else OUT/'C'/f'{s}.pt'
def jobs(k):
    cs=m.cases('train')
    ix=np.random.default_rng(82000+k).choice(len(cs),24,replace=False)
    return [(s,k,cs[i]) for i in ix for s in SEEDS]
def path(s,k,c):
    return ROOT/'rollouts'/f'{s}_{k}'/(c['case']+'.npz')
def weights(s,k):
    return torch.load(ckpt(s,k),map_location='cpu',weights_only=True)
@torch.inference_mode()
def rollout(job,smoke=False):
    s,k,c=job
    dest=path(*job)
    if dest.exists() and not smoke:return
    pi=Policy('C').eval()
    pi.load_state_dict(weights(s,k-1)['net'])
    ps={i:Planner(c,pi,'C') for i in (0,1)}
    for p in ps.values():p.sample=True
    torch.manual_seed(s*10000+c['seed']+k)
    tr=m.run(c,2,ps,6 if smoke else 80)
    won=e.base.geometry.outcome(tr)['captures']==2
    ret=float(won)*.99**np.arange(len(tr['logs'])-1,-1,-1,dtype='f')
    h,x,n,_,j,lp=map(np.stack,zip(*(e.packed(r) for r in m.records(ps))))
    data=dict(h=h[:,-1],x=x[:,:8],n=n,j=j,lp=lp.astype('f'),ret=ret.repeat(2))
    if smoke:return data
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(dest)

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn=nn.GRU(864,128,batch_first=True)
        self.out=nn.Linear(128,1)
    def forward(self,h):
        z=self.rnn(h.reshape(-1,2,h.size(1),432).transpose(1,2).flatten(2))[0]
        return self.out(z).squeeze(-1).repeat_interleave(2,0)

def update(s,k,dev,smoke=None):
    torch.manual_seed(s+k)
    pi=Policy('C').to(dev)
    v=Critic().to(dev)
    old=weights(s,k-1)
    pi.load_state_dict(old['net'])
    if k>1:v.load_state_dict(old['value'])
    opt=torch.optim.AdamW([dict(params=pi.parameters(),lr=.00006),dict(params=v.parameters(),lr=.0003)])
    if k>1:opt.load_state_dict(old['opt'])
    items=[]
    def add(row):
        for i in (0,1):
            items.append([torch.from_numpy(row[key][i::2].copy()) for key in ('h','x','n','j','lp','ret')])
    if smoke is not None:add(smoke)
    else:
        for job in jobs(k):
            if job[0]!=s:continue
            with np.load(path(*job)) as f:add(dict(f))
    h,x,n,j,lp,r=[nn.utils.rnn.pad_sequence(a,batch_first=True).to(dev) for a in zip(*items)]
    used=(n>1)&(j>=0)
    assert used.any() and (j[used]<n[used]).all()
    def dist():
        scores=pi.rank(pi.encode(h)[0][used],x[used])
        return torch.distributions.Categorical(logits=scores.masked_fill(torch.arange(8,device=dev)[None]>=n[used][:,None],-1e8))
    with torch.no_grad():
        # The saved action must have been sampled by this checkpoint.
        torch.testing.assert_close(dist().log_prob(j[used]),lp[used],atol=.001,rtol=.001)
        adv=(r-v(h))[used]
        adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(.01)
    for epoch in range(4):
        p=dist()
        ratio=(p.log_prob(j[used])-lp[used]).exp()
        loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()-.01*p.entropy().mean()
        loss=loss+.5*F.mse_loss(v(h)[n>0],r[n>0])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(pi.parameters(),.5,error_if_nonfinite=True)
        nn.utils.clip_grad_norm_(v.parameters(),.5,error_if_nonfinite=True)
        opt.step()
    causal(pi.cpu(),h[:2].cpu())
    print('update',s,k,int(used.sum()),float(loss.detach()),flush=True)
    if smoke is None:
        e.chunks.atomic(dict(net=pi.state_dict(),value=v.state_dict(),opt=opt.state_dict()),ckpt(s,k))
def main():
    assert not IS_TITAN and (OUT/'C/trained.json').exists()
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        trial=rollout(jobs(1)[0],True)
        update(SEEDS[0],1,'cpu',trial)
        print('preflight passed',flush=True)
        with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
            for k in range(1,ROUNDS+1):
                tasks=[j for j in jobs(k) if not path(*j).exists()]
                for i,f in enumerate(as_completed([pool.submit(rollout,j) for j in tasks]),1):
                    f.result()
                    if i%6==0:print('round',k,i,flush=True)
                subprocess.run([sys.executable,'-u',__file__,'update',str(k)],check=True)
        for s in SEEDS:
            e.chunks.atomic(dict(net=weights(s,ROUNDS)['net']),ROOT/f'{s}.pt')
        e.save(ROOT/'trained.json',dict(rounds=ROUNDS,episodes=432))
if __name__=='__main__':
    if len(sys.argv)>1:
        dev=device()
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        for s in SEEDS:
            k=int(sys.argv[2])
            if not ckpt(s,k).exists():update(s,k,dev)
    else:main()
