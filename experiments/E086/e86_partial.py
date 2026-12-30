"""Direct PPO comparison: last two causal blocks and output head on CUDA."""
import sys
import time
from copy import deepcopy
import torch
from torch import nn
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e86_direct_rl as r
import e86_direct_eval as ev

OUT = r.ROOT/'ppo_last2'
D = 'cuda'
def prefix(net,h):
    x = net.obs(h)
    return net.layers[:-2](x + net.time[:,:h.shape[1]])

def tail(net):
    return nn.Sequential(net.layers[-2:],net.out)

class Explore(r.Explore):
    def __call__(self,h):
        self.frames.append(h[:,-1:].clone())
        x = prefix(self.net,torch.cat(self.frames,1).to(D))
        logits = self.head(x)[:,-1].cpu()
        # Keep the original CPU random stream for action draws.
        d = r.distributions(logits)
        j = d[0].sample()
        raw = d[1].sample()[0,j.item()]
        flag = d[2].sample()[0,j.item()]
        a = torch.cat((j.float(),raw,flag[None]))[None]
        self.rows.append(torch.cat((self.frames[-1][0,0],a[0],r.logprob(d,a))))
        return (2*raw[:2].tanh().view(1,1,2),(.14+1.86*raw[2].sigmoid()).view(1,1),
                (flag-.5).view(1,1),raw.new_zeros(1,1))

@torch.inference_mode()
def collect(net,actor,seed,k,c,n):
    torch.manual_seed(seed+65537*k+c['seed'])
    ps = {i:r.Direct(None) for i in (0,1)}
    for p in ps.values():
        p.checked = False
        p.model = Explore(net,actor)
    tr = r.m.run(c,2,ps,n)
    rows = torch.stack([torch.stack(p.model.rows) for p in ps.values()],1)
    assert rows.shape==(len(tr['logs']),2,438) and torch.isfinite(rows).all()
    rewards = r.np.array([.1*len(t['captures']) for t in tr['logs']],dtype='f')
    win = int(len(tr['captures'])==2)
    rewards[-1] += win
    for i in range(len(rewards)-2,-1,-1):rewards[i]+=.99*rewards[i+1]
    return dict(rows=rows.numpy(),ret=rewards,win=win,
                bad=sum(not a['feasible'] for t in tr['logs'] for a in t['minco'].values()))

def update(net,actor,critic,opt,eps):
    # Preserve episode boundaries and both private histories. Padding is only
    # on the right, and the transformer uses causal attention at every layer.
    pad = nn.utils.rnn.pad_sequence
    rows = pad([torch.from_numpy(x['rows']) for x in eps],batch_first=True).to(D)
    b,t = rows.shape[:2]
    mask = torch.arange(t,device=D)[None,:]<torch.tensor([len(x['ret']) for x in eps],device=D)[:,None]
    ret = torch.tensor(r.np.concatenate([x['ret'] for x in eps]),device=D)
    a,old = rows[mask].flatten(0,1)[:,432:].split([5,1],1)
    old = old[:,0]
    def valid(x):
        return x.reshape(b,2,t,-1).transpose(1,2)[mask].flatten(0,1)
    with torch.no_grad():
        x = prefix(net,rows[:,:,:,:432].transpose(1,2).reshape(b*2,t,432))
        joint = valid(actor[1][0](actor[0](x))).reshape(len(ret),-1)
        adv = r.norm(ret-critic(joint).flatten()).repeat_interleave(2)
        anchor = valid(tail(net)(x))
        prev = r.distributions(valid(actor(x)))
        err = (r.logprob(prev,a)-old).abs().max().item()
        assert err<.005,err
    before = deepcopy(actor.state_dict())
    for _ in range(4):
        for ids in torch.randperm(len(ret),device=D).split(256):
            ix = (ids[:,None]*2+torch.arange(2,device=D)).flatten()
            cur = r.distributions(valid(actor(x))[ix])
            kl = r.divergence(r.distributions(anchor[ix]),cur).mean()
            loss = r.ppo(r.logprob(cur,a[ix]),old[ix],adv[ix])+.02*kl
            loss = loss+.5*(critic(joint[ids]).flatten()-ret[ids]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for module in (actor,critic):
                nn.utils.clip_grad_norm_(module.parameters(),.5,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            cur = r.distributions(valid(actor(x)))
            drift = r.divergence(prev,cur).mean().item()
            distance = r.divergence(r.distributions(anchor),cur).mean().item()
        if drift>.02:break
    if drift>.06 or distance>.5:
        actor.load_state_dict(before)
        for p in actor.parameters():opt.state.pop(p,None)
        print('actor rollback',drift,distance)
    print('replay error',err,'step KL',drift,'anchor KL',distance,'loss',loss.item())
    return len(ret)

class Online(ev.Online):
    def __call__(self,h):
        return tuple(x.cpu() for x in super().__call__(h.to(D)))

def evaluate(seed):
    ev.ROOT = OUT
    ev.Online = Online
    original = ev.actor
    def gpu(s,trial):
        model,it = original(s,trial)
        return model.to(D),it
    ev.actor = gpu
    ev.episode((seed,r.cases('valid')[0],True))
    rows = []
    for c in r.cases('test'):
        rows.append(ev.episode((seed,c,False)))
        if len(rows)%10==0:print(time.ctime(),'eval',seed,len(rows))
    assert len({x['case'] for x in rows})==200
    r.e.save(OUT/f'{seed}.eval.json',dict(n=200,double=sum(x['captures']==2 for x in rows),
             bad=sum(x['bad'] for x in rows),decisions=sum(x['decisions'] for x in rows)))

def run(seed,smoke):
    assert seed in r.SEEDS and torch.cuda.is_available()
    torch.set_num_threads(1)
    r.verify()
    root = OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    done = OUT/f'{seed}.done.json'
    if done.exists() and not smoke:return evaluate(seed)
    net,it = r.teacher(seed)
    assert it==r.e.read(r.ROOT/f'{seed}.done.json')['at']
    net.to(D)
    torch.manual_seed(seed)
    actor = deepcopy(tail(net)).eval().requires_grad_(True)
    critic = nn.Sequential(nn.Linear(2*r.WIDTH,256),nn.Tanh(),nn.Linear(256,1)).to(D)
    opt = torch.optim.Adam([dict(params=actor[0].parameters(),lr=1e-7),
                            dict(params=actor[1].parameters(),lr=1e-6),
                            dict(params=critic.parameters(),lr=2e-4)])
    cs = r.training_cases()
    print(time.ctime(),torch.cuda.get_device_name(),seed,'BC',it,'trainable',sum(p.numel() for p in actor.parameters()))
    if smoke:
        ep = collect(net,actor,seed,1,cs[0],5)
        ep['ret'] = r.np.linspace(0,1,len(ep['ret']),dtype='f')
        update(net,actor,critic,opt,[ep])
        for i in range(2):
            assert not torch.equal(actor[0][i].proj[0].weight,net.layers[i-2].proj[0].weight)
        assert not torch.equal(actor[1][-1].weight,net.out[-1].weight)
        print('smoke passed')
        return
    resume = root/'latest.pt'
    total = k = 0
    if resume.exists():
        w = r.load(resume)
        assert w['bc']==it
        actor.load_state_dict(w['actor'])
        critic.load_state_dict(w['critic'])
        opt.load_state_dict(w['opt'])
        total,k = w['steps'],w['k']
    while total<r.TARGET:
        jobs = cs[k*r.BATCH:(k+1)*r.BATCH]
        assert len(jobs)==r.BATCH
        k+=1
        paths = [root/(c['case']+'.npz') for c in jobs]
        eps = []
        for c,p in zip(jobs,paths):
            if not p.exists():r.archive(p,**collect(net,actor,seed,k,c,80))
            with r.np.load(p) as z:eps.append(dict(z))
            print(time.ctime(),seed,k,'episodes',len(eps),len(eps[-1]['ret']))
        torch.manual_seed(seed+k*991)
        total+=update(net,actor,critic,opt,eps)
        r.e.chunks.atomic(dict(bc=it,steps=total,k=k,actor=actor.state_dict(),
            critic=critic.state_dict(),opt=opt.state_dict()),resume)
        print(time.ctime(),seed,k,total,'wins',sum(int(v['win']) for v in eps))
        for p in paths:p.unlink()
    tail(net).load_state_dict(actor.state_dict())
    r.e.chunks.atomic(dict(net=net.cpu().state_dict(),it=total,bc=it),OUT/f'{seed}.pt')
    r.e.save(done,dict(at=total,bc=it,k=k))
    evaluate(seed)

if __name__=='__main__':
    run(int(sys.argv[1]),'smoke' in sys.argv)
