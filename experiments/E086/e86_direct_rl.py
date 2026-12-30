"""Team PPO on the direct actor's final projection. Separate private history per car."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from copy import deepcopy
import sys
import time
import torch
from torch import nn
from torch.distributions import Categorical, Normal, Bernoulli, kl_divergence
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_direct import Actor, ROOT, WIDTH, verify, e, np
from e86_data import m, cases, load, PREV, SEEDS
from e81_eval import Direct

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E083"))

from e83_ppo import norm, ppo
from e84_data import archive

OUT = ROOT/'team_ppo'
TARGET = 100000
BATCH = 24

def distributions(raw):
    r = raw.reshape(-1,4,5)
    return (Categorical(logits=r[:,:,4]), Normal(r[:,:,:3],r.new_tensor([.04,.04,.10])),
            Bernoulli(logits=r[:,:,3]))

def logprob(d, a):
    cat,xy,flag = d
    j = a[:,0].long()
    all_lp = xy.log_prob(a[:,None,1:4]).sum(-1)+flag.log_prob(a[:,4:5])
    return cat.log_prob(j)+all_lp.gather(1,j[:,None]).squeeze(1)

def divergence(base, new):
    # Exact KL of the joint mode, continuous pre-squash command and binary flag.
    c,x,b = base
    u,y,d = new
    cond = kl_divergence(x,y).sum(-1)+kl_divergence(b,d)
    return kl_divergence(c,u)+(c.probs*cond).sum(-1)

class Explore:
    def __init__(self, net, head):
        self.net, self.head = net,head
        self.frames, self.rows = [],[]

    def __call__(self,h):
        self.frames.append(h[:,-1:])
        net = self.net
        z = net.obs(torch.cat(self.frames,1))
        z = net.out[0](net.layers(z+net.time[:,:z.size(1)])[:,-1])
        d = distributions(self.head(z))
        j = d[0].sample()
        raw = d[1].sample()[0,j.item()]
        flag = d[2].sample()[0,j.item()]
        a = torch.cat((j.float(),raw,flag[None]))[None]
        self.rows.append(torch.cat((z[0],a[0],logprob(d,a))))
        # Only this sample is executed. The likelihood covers the entire sampled action.
        return (2*raw[:2].tanh().view(1,1,2),(.14+1.86*raw[2].sigmoid()).view(1,1),
                (flag-.5).view(1,1),raw.new_zeros(1,1))

@lru_cache(1)
def teacher(seed):
    ck = load(ROOT/f'{seed}.pt')
    net = Actor()
    net.load_state_dict(ck['net'])
    return net.eval().requires_grad_(False),ck['it']

@torch.inference_mode()
def collect(seed,k,case,head,path=None):
    net,_ = teacher(seed)
    torch.manual_seed(seed+65537*k+case['seed'])
    ps = {i:Direct(None) for i in (0,1)}
    for p in ps.values():
        p.checked = False
        p.model = Explore(net,head)
    tr = m.run(case,2,ps,5 if path is None else 80)
    rows = torch.stack([torch.stack(p.model.rows) for p in ps.values()],1)
    assert rows.shape==(len(tr['logs']),2,WIDTH+6) and torch.isfinite(rows).all()
    # Both actors receive the same discounted team outcome; no role or switch labels.
    r = np.array([.1*len(t['captures']) for t in tr['logs']],dtype='f')
    r[-1] += int(len(tr['captures'])==2)
    for i in range(len(r)-2,-1,-1):r[i]+=.99*r[i+1]
    data = dict(rows=rows.numpy(),ret=r,win=int(len(tr['captures'])==2),
                bad=sum(not a['feasible'] for t in tr['logs'] for a in t['minco'].values()))
    if path is None:return data
    archive(path,**data)

def update(head,base,critic,opt,eps):
    rows = torch.from_numpy(np.concatenate([x['rows'] for x in eps]))
    ret = torch.from_numpy(np.concatenate([x['ret'] for x in eps]))
    joint = rows[:,:,:WIDTH].flatten(1)
    z,a,old = rows.flatten(0,1).split([WIDTH,5,1],dim=1)
    old = old[:,0]
    with torch.no_grad():
        prev = distributions(head(z))
        mismatch = (logprob(prev,a)-old).abs().max().item()
        assert mismatch<.005,mismatch
        adv = norm(ret-critic(joint).flatten()).repeat_interleave(2)
        anchor = distributions(base(z))
    before = deepcopy(head.state_dict())
    for _ in range(4):
        for ids in torch.randperm(len(ret)).split(256):
            ix = (ids[:,None]*2+torch.arange(2)).flatten()
            cur = distributions(head(z[ix]))
            lp = logprob(cur,a[ix])
            kl = divergence(distributions(base(z[ix])),cur).mean()
            loss = ppo(lp,old[ix],adv[ix])+.02*kl+.5*(critic(joint[ids]).flatten()-ret[ids]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for module in (head,critic):
                nn.utils.clip_grad_norm_(module.parameters(),.5,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            cur = distributions(head(z))
            drift = divergence(prev,cur).mean().item()
            distance = divergence(anchor,cur).mean().item()
        if drift>.02:break
    if drift>.06 or distance>.5:
        head.load_state_dict(before)
        # Keep critic statistics consistent with the critic, reset only the policy moments.
        for p in head.parameters():opt.state.pop(p,None)
        print('actor rollback',drift,distance)
    print('replay error',mismatch,'step KL',drift,'anchor KL',distance,'loss',float(loss.detach()))
    return len(ret)

def init(seed):
    net,it = teacher(seed)
    torch.manual_seed(seed)
    head = deepcopy(net.out[-1]).requires_grad_(True)
    critic = nn.Sequential(nn.Linear(2*WIDTH,256),nn.Tanh(),nn.Linear(256,1))
    opt = torch.optim.Adam([dict(params=head.parameters(),lr=1e-6),
                            dict(params=critic.parameters(),lr=2e-4)])
    return net,it,head,critic,opt

def training_cases():
    cs = []
    held = {c['map_hash'] for k in ('valid','test') for c in cases(k)}
    for n in (10000,20000,50000):
        folder = PREV/str(n)/'extra'
        for c in e.read(folder/'cases.json'):
            assert c['map_hash'] not in held
            c['path'] = str(folder/'worlds'/(c['case']+'.json'))
            cs.append(c)
    assert len(cs)==45000==len({c['case'] for c in cs})
    np.random.default_rng(86101).shuffle(cs)
    return cs

def run(seed,trial):
    verify()
    assert seed in SEEDS
    root = OUT/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    done = OUT/f'{seed}.done.json'
    if not trial:
        if done.exists():return
        print(time.ctime(),'waiting for finished BC seed',seed)
        while not (ROOT/f'{seed}.done.json').exists():time.sleep(60)
    net,it,head,critic,opt = init(seed)
    cs = training_cases()
    if trial:
        samples = [collect(seed,1,cs[0],head)]
        # Exercise learning with a nonconstant synthetic return only in this isolated test.
        samples[0]['ret'] = np.linspace(0,1,len(samples[0]['ret']),dtype='f')
        update(head,net.out[-1],critic,opt,samples)
        assert not torch.equal(head.weight,net.out[-1].weight)
        print('smoke passed',it)
        return
    assert it==e.read(ROOT/f'{seed}.done.json')['at']
    resume = root/'latest.pt'
    total = k = 0
    if resume.exists():
        w = load(resume)
        assert w['bc']==it
        head.load_state_dict(w['head'])
        critic.load_state_dict(w['critic'])
        opt.load_state_dict(w['opt'])
        total,k = w['steps'],w['k']
    with ProcessPoolExecutor(6) as pool:
        while total<TARGET:
            jobs = cs[k*BATCH:(k+1)*BATCH]
            assert len(jobs)==BATCH
            k+=1
            paths = [root/(c['case']+'.npz') for c in jobs]
            frozen = deepcopy(head).requires_grad_(False)
            for f in as_completed([pool.submit(collect,seed,k,c,frozen,p)
                                   for c,p in zip(jobs,paths) if not p.exists()]):f.result()
            eps = []
            for p in paths:
                with np.load(p) as data:eps.append(dict(data))
            torch.manual_seed(seed+k*991)
            total+=update(head,net.out[-1],critic,opt,eps)
            e.chunks.atomic(dict(bc=it,steps=total,k=k,head=head.state_dict(),
                                 critic=critic.state_dict(),opt=opt.state_dict()),resume)
            if k%10==0:e.chunks.atomic(head.state_dict(),root/f'head{k}.pt')
            print(time.ctime(),seed,k,total,'wins',sum(int(v['win']) for v in eps),
                  'infeasible',sum(int(v['bad']) for v in eps))
            for p in paths:p.unlink()
    net.out[-1].load_state_dict(head.state_dict())
    e.chunks.atomic(dict(net=net.state_dict(),it=total,bc=it),OUT/f'{seed}.pt')
    e.save(done,dict(at=total,bc=it,k=k))

if __name__=='__main__':
    run(int(sys.argv[1]),'smoke' in sys.argv)
