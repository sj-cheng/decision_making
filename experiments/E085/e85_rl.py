"""E85 E1-E3. A fixed B5 generator, train only the distribution over its proposals."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e85_data import *
from e84_pretrain import model
from e83_models import nn,F,load
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E083"))

from e83_ppo import Value,ppo,norm
from e81_eval import Direct
from e69_reacquisition import prev,LocalSnapshot,LocalPlan,evaluate_minco_endpoint,SPEED,ACC
from functools import lru_cache
from torch.distributions import Categorical
from itertools import chain
from tempfile import TemporaryDirectory

ARMS=('E1','E2','E3')
def root(g,s):return OUT/g/str(s)
def ck(g,s,k):return root(g,s)/f'{k}.pt'
def head():
    net=nn.Sequential(nn.Linear(512,128),nn.SiLU(),nn.Linear(128,4))
    nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
    return net
@lru_cache(3)
def frozen(s):
    net=model('B5')
    net.load_state_dict(load(OUT/'B5'/f'{s}.pt')['net'])
    return net.requires_grad_(False).eval()
@lru_cache(12)
def selector(g,s,k):
    with torch.random.fork_rng(devices=[]):
        net=head()
        if k:net.load_state_dict(load(ck(g,s,k))['net'])
    return net.eval()
def distribution(z,l,ok,net):
    return Categorical(logits=(l+net(z)).masked_fill(~ok,-1e8))

class Player(Direct):
    def __init__(self,g,s,k,sample):
        super().__init__(None)
        self.g,self.pi,self.gen,self.sample=g,selector(g,s,k),frozen(s),sample
        self.samples=[]
    @torch.inference_mode()
    def act(self,o,scan,captured):
        mem=self.memory[o.agent_id]
        mem.add(prev.local_input(o,scan,captured),o.cycle,o.belief.captured)
        z=self.gen.encode(torch.from_numpy(mem.sequence(o.cycle))[None])[0][:,-1]
        pts,l,_=self.gen.generate(z)
        pts=pts[0].numpy()
        safe=[]
        local=LocalSnapshot(o.local_map)
        for x,y,t,v in pts:
            track=evaluate_minco_endpoint(o.pose,o.pose+np.array([x,y]),duration=float(t),
                start_velocity=o.velocity,start_acceleration=o.acceleration,max_speed=SPEED,
                max_acceleration=ACC,proxy=o.local_map,continuous_speed=True,
                continuous_acceleration=True,pass_through=bool(v>=.5))
            safe.append(bool(track['feasible'] and local.path_safe(track['positions'])))
        self.checks+=4
        valid=any(safe)
        mask=torch.tensor([safe if valid and self.g=='E3' else [True]*4])
        dist=distribution(z,l,mask,self.pi)
        j=dist.sample() if self.sample else dist.logits.argmax(1)
        req=int(j.item())
        pick=req
        if not valid:
            pick=int(l.argmax());self.fallbacks+=1
        elif not safe[req]:
            pick=max((i for i in range(4) if safe[i]),key=lambda i:float(l[0,i]))
        if self.g=='E3' and valid:assert req==pick
        self.samples.append((z[0].numpy(),l[0].numpy(),mask[0].numpy(),req,
            float(dist.log_prob(j)),valid,pick,safe))
        x,y,t,v=pts[pick];d=np.array([x,y])
        return LocalPlan(o.agent_id,o.pose+d,d,0.,0,-1,True,float(t),bool(v>=.5))

def play(g,s,k,c,sample,n):
    ps={i:Player(g,s,k,sample) for i in (0,1)}
    torch.manual_seed(c['seed']+s*1000+k)
    tr=m.run(c,2,ps,n)
    return tr,ps
def path(g,s,k,c):return root(g,s)/f'batch{k}'/(c['case']+'.npz')
def rollout(job,trial=False):
    g,s,k,c=job
    dest=path(*job)
    if not trial and dest.exists():return
    tr,ps=play(g,s,k-1,c,True,6 if trial else 80)
    T=len(tr['logs'])
    h=np.stack([r[0][-1] for r in m.records(ps)]).reshape(T,2,1,432)
    arrays={key:np.asarray([[p.samples[t][j] for p in ps.values()] for t in range(T)],dtype=dtype)
            for j,(key,dtype) in enumerate(zip('zlmjqvrf',['f','f','?',int,'f','?',int,'?']))}
    assert np.all(h[:,:,0,277]==np.arange(2))
    assert all(np.isfinite(a).all() for a in list(arrays.values())+[h])
    data=dict(h=h,win=np.float32(len(tr['captures'])==2),**arrays)
    if trial:
        with TemporaryDirectory(dir=OUT) as tmp:
            check=Path(tmp)/'trial.npz'
            archive(check,**data)
            with np.load(check) as f:
                saved=dict(f)
            for key,value in data.items():
                np.testing.assert_array_equal(value,saved[key])
            return saved
    archive(dest,**data)

def update(g,s,k,episodes,trial=False):
    torch.manual_seed(s+k*1000)
    pi=head();critic=Value()
    opt=torch.optim.AdamW([dict(params=pi.parameters(),lr=.0002),dict(params=critic.parameters(),lr=.0005)])
    total=0
    if k>1:
        w=load(ck(g,s,k-1));total=w['total']
        pi.load_state_dict(w['net']);critic.load_state_dict(w['critic']);opt.load_state_dict(w['opt'])
    def pad(key):
        return nn.utils.rnn.pad_sequence([torch.from_numpy(ep[key]) for ep in episodes],batch_first=True)
    h,z,l,ok,j,old,valid,pick,safe=[pad(key) for key in 'hzlmjqvrf']
    keep=valid.bool()
    assert keep.any() and torch.equal(valid,safe.any(-1))
    if g=='E3':assert torch.equal(j[keep],pick[keep])
    length=torch.tensor([len(ep['h']) for ep in episodes])
    wins=torch.tensor([float(ep['win']) for ep in episodes])
    left=length[:,None]-1-torch.arange(h.size(1))[None]
    ret=wins[:,None]*.99**left.clamp_min(0)
    with torch.no_grad():
        lp=distribution(z,l,ok,pi).log_prob(j)
        torch.testing.assert_close(lp[keep],old[keep],rtol=.002,atol=.0003)
        adv=torch.zeros_like(lp)
        adv[keep]=norm((ret-critic(h))[:,:,None].expand_as(lp)[keep])
    steps=0
    for _ in range(4):
        for ix in torch.randperm(len(episodes)).split(8):
            mask=keep[ix]
            if not mask.any():continue
            dist=distribution(z[ix][mask],l[ix][mask],ok[ix][mask],pi)
            lp=dist.log_prob(j[ix][mask]);base=old[ix][mask]
            if ((lp-base).exp()-1-(lp-base)).mean().item()>.025:break
            loss=ppo(lp,base,adv[ix][mask])
            if g!='E1':
                teacher=Categorical(logits=l[ix][mask].masked_fill(~ok[ix][mask],-1e8))
                loss=loss+.2*torch.distributions.kl_divergence(teacher,dist).mean()
            timed=left[ix]>=0
            loss=loss+.5*F.mse_loss(critic(h[ix])[timed],ret[ix][timed])
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(chain(pi.parameters(),critic.parameters()),1.,error_if_nonfinite=True)
            opt.step();steps+=1
    assert steps>0
    total+=int(length.sum())
    print(time.ctime(),g,s,k,'total',total,'wins',int(wins.sum()),'all rejected',int(2*length.sum()-keep.sum()),
          'changed',int(((pick!=j)&keep).sum()),'loss',loss.item())
    if not trial:e.chunks.atomic(dict(net=pi.state_dict(),critic=critic.state_dict(),opt=opt.state_dict(),total=total),ck(g,s,k))

def train(pool):
    assert not IS_TITAN
    pre={g:pool.submit(rollout,(g,771,1,cases('valid')[0]),True) for g in ARMS}
    for g,f in pre.items():update(g,771,1,[f.result()],True)
    print('PPO preflight OK')
    cs=cases('train')
    while True:
        lanes=[]
        for g in ARMS:
            for s in SEEDS:
                folder=root(g,s);folder.mkdir(parents=True,exist_ok=True)
                k=max([int(p.stem) for p in folder.glob('*.pt') if p.stem.isdigit()] or [0])
                total=load(ck(g,s,k))['total'] if k else 0
                if total>=100000:
                    e.save(folder/'ready.json',dict(k=k,total=total));continue
                ids=np.random.default_rng(85000+k).choice(len(cs),32,replace=False)
                lanes.append([(g,s,k+1,cs[i]) for i in ids])
        if not lanes:break
        progress(pool,rollout,[j for block in zip(*lanes) for j in block if not path(*j).exists()],'PPO')
        for jobs in lanes:
            episodes=[]
            for job in jobs:
                with np.load(path(*job)) as data:episodes.append(dict(data))
            g,s,k,_=jobs[0]
            update(g,s,k,episodes)
            for job in jobs:path(*job).unlink()
            if k>=3:ck(g,s,k-2).unlink(missing_ok=True)
    print('PPO complete')
if __name__=='__main__':
    verify()
    with lock('PPO'),ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        train(pool)
