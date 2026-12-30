"""Recurrent PPO over continuous requests, with fixed tactical goal or stochastic MINCO endpoint."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e83_runtime import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import advanced_network_runs as adv
torch.set_num_threads(1)
ROUNDS=6
def schedule(g,k):
    cs=cases('train')
    ix=np.random.default_rng(83000+k).choice(len(cs),32,replace=False)
    return [(g,s,k,cs[i]) for i in ix for s in SEEDS]
def sample_path(g,s,k,c):return OUT/g/'samples'/f'{s}_{k}'/(c['case']+'.npz')

@torch.inference_mode()
def rollout(job,trial=False):
    g,s,k,c=job
    dest=sample_path(*job)
    if not trial and dest.exists():return
    tr,ps,enemy=play(c,g,s,k-1,7 if trial else 80,True,k)
    T=len(tr['logs'])
    h=np.stack([r[0] for r in m.records(ps)]).reshape(T,2,4,432)
    rows=np.stack([p.rows if g.startswith('A') else p.model.rows for p in ps.values()],1).astype('f')
    assert rows.shape==(T,2,5) and np.isfinite(rows).all()
    win=float(e.base.geometry.outcome(tr)['captures']==2)
    data=dict(h=h,a=rows,win=np.float32(win),enemy=np.asarray(enemy,dtype='f'))
    if trial:return data
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(dest)

class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(864,128,batch_first=True)
        self.v=nn.Linear(128,1)
    def forward(self,h):
        u=h[:,:,:,-1].flatten(2)
        return self.v(self.gru(u)[0]).sigmoid().squeeze(-1)
def ppo(lp,old,adv):
    ratio=(lp-old).exp()
    return -torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()
def norm(a):
    return (a-a.mean())/a.std(unbiased=False).clamp_min(.02)
def update(g,s,k,dev,trial=None):
    torch.manual_seed(s+83*k)
    pi=build(family(g)).to(dev)
    critic=Value().to(dev)
    w=load(weights(g,s,k-1))
    pi.load_state_dict(w['net'])
    params=[dict(params=pi.parameters(),lr=4e-5),dict(params=critic.parameters(),lr=.0005)]
    if g=='SP':
        ev=adv.load(adv.mlp(50,4),adv.OUT/'evader.pt').to(dev).train().requires_grad_(True)
        params.append(dict(params=ev.parameters(),lr=.00004))
    opt=torch.optim.AdamW(params)
    if k>1:
        critic.load_state_dict(w['critic'])
        if g=='SP':ev.load_state_dict(w['evader'])
        opt.load_state_dict(w['opt'])
    episodes=[]
    if trial is not None:episodes=[trial]
    else:
        for job in schedule(g,k):
            if job[1]==s:
                with np.load(sample_path(*job)) as data:episodes.append(dict(data))
    def pad(name):
        return nn.utils.rnn.pad_sequence([torch.as_tensor(ep[name]) for ep in episodes],batch_first=True).to(dev)
    h,a=pad('h'),pad('a')
    n=torch.tensor([len(ep['a']) for ep in episodes],device=dev)
    wins=torch.tensor([float(ep['win']) for ep in episodes],device=dev)
    left=n[:,None]-1-torch.arange(h.size(1),device=dev)[None]
    valid=left>=0
    returns=wins[:,None]*.99**left.clamp_min(0)
    chosen=a[:,:,:,0]>0
    labels=a[chosen]
    oldlp=labels[:,4]
    def probabilities():
        if g=='B3':
            z=pi.encode(h[chosen])[0][:,-1]
        else:
            b,t=h.shape[:2]
            z=pi.encode(h[:,:,:,-1].transpose(1,2).reshape(2*b,t,432))[0]
            z=z.reshape(b,2,t,-1).transpose(1,2)[chosen]
        if g.startswith('A'):
            return normal(pi.mean(z),g).log_prob(labels[:,2:4]).sum(-1)
        p,logits,_=pi.generate(z)
        j=labels[:,1].long()
        mu=p[torch.arange(len(p),device=dev),j,:2]
        return Categorical(logits=logits).log_prob(j)+normal(mu,g).log_prob(labels[:,2:4]).sum(-1)
    with torch.no_grad():
        torch.testing.assert_close(probabilities(),oldlp,atol=.002,rtol=.001)
        raw=returns-critic(h)
        advantage=norm(raw[:,:,None].expand_as(chosen)[chosen])
        if g=='SP':
            enemy=pad('enemy')[valid]
            assert enemy.shape[1]==55
            enemy_adv=norm(-raw[valid])
    for epoch in range(4):
        lp=probabilities()
        loss=ppo(lp,oldlp,advantage)+.5*F.mse_loss(critic(h)[valid],returns[valid])
        if g=='SP':
            elp=Normal(ev(enemy[:,:50]),.22).log_prob(enemy[:,50:54]).sum(-1)
            if epoch==0:torch.testing.assert_close(elp,enemy[:,54],atol=.002,rtol=.001)
            loss=loss+ppo(elp,enemy[:,54],enemy_adv)
        opt.zero_grad()
        loss.backward()
        for item in opt.param_groups:
            nn.utils.clip_grad_norm_(item['params'],.5,error_if_nonfinite=True)
        opt.step()
    print('update',g,s,k,'steps',int(n.sum()),'decisions',len(labels),'wins',int(wins.sum()),flush=True)
    if trial is not None:return
    state=dict(net=pi.state_dict(),critic=critic.state_dict(),opt=opt.state_dict(),steps=int(n.sum()),wins=int(wins.sum()))
    if g=='SP':state['evader']=ev.state_dict()
    e.chunks.atomic(state,weights(g,s,k))
def main(groups):
    verify()
    assert len(groups)==len(set(groups)) and set(groups)<=set(OWNER)
    with contextlib.ExitStack() as stack:
        for g in groups:
            stack.enter_context(guard(g+'-ppo'))
            (OUT/g/'ckpt').mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
            # Run gradient and behavior log-probability checks outside the workers.
            samples=[pool.submit(rollout,schedule(g,1)[0],True) for g in groups]
            for g,f in zip(groups,samples):update(g,SEEDS[0],1,'cpu',f.result())
            print('passed',groups,flush=True)
            for k in range(1,ROUNDS+1):
                jobs=[job for block in zip(*(schedule(g,k) for g in groups)) for job in block if not sample_path(*job).exists()]
                for i,f in enumerate(as_completed([pool.submit(rollout,j) for j in jobs]),1):
                    f.result()
                    if i%8==0:print('rollout',k,i,len(jobs),flush=True)
                subprocess.run([sys.executable,'-u',__file__,'update',str(k),*groups],check=True)
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('e83_eval.py')),*groups],check=True)
if __name__=='__main__':
    if sys.argv[1]=='update':
        dev=gpu()
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        k=int(sys.argv[2])
        for g in sys.argv[3:]:
            for s in SEEDS:
                if not weights(g,s,k).exists():update(g,s,k,dev)
    else:main(sys.argv[1:])
