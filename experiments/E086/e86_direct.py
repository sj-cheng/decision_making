"""Long-context direct imitation. Each vehicle attends only to its own history."""
import math
import sys
import time
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_direct_data import ROOT, PARTS, part, e, np, verify

WIDTH, DEPTH, BATCH, LIMIT = 768, 12, 24, 300000

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = WIDTH
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3*d))
        self.proj = nn.Sequential(nn.Linear(d,d), nn.Dropout(.1))
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,4*d), nn.GELU(),
                                nn.Linear(4*d,d), nn.Dropout(.1))

    def forward(self, x):
        b,t,d = x.shape
        q,k,v = self.qkv(x).view(b,t,3,12,d//12).permute(2,0,3,1,4).unbind()
        att = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.proj(att.transpose(1,2).reshape(b,t,d))
        return x + self.ff(x)

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs = nn.Sequential(nn.Linear(432,WIDTH), nn.LayerNorm(WIDTH))
        self.time = nn.Parameter(torch.randn(1,80,WIDTH)*.02)
        self.layers = nn.Sequential(*(Block() for _ in range(DEPTH)))
        self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH,20))

    def forward(self, h):
        x = self.obs(h)
        z = self.layers(x + self.time[:,:x.size(1)].to(x.dtype))
        r = self.out(z).float().reshape(*h.shape[:2],4,5)
        return (2*r[...,:2].tanh(), .14+1.86*r[...,2].sigmoid(), r[...,3], r[...,4])

class Online:
    """Per-vehicle state for the existing Direct interface. No geometric ranking."""
    def __init__(self, net):
        self.net = net
        self.frames = []

    def __call__(self, h):
        self.frames.append(h[:,-1:])
        return tuple(v[:,-1] for v in self.net(torch.cat(self.frames,1)))

class Streams:
    def __init__(self, keys):
        obs, labels = [], []
        for key in keys:
            x = part(key)
            obs.append(x[:,:432].contiguous())
            labels.append(torch.from_numpy(np.load(ROOT/f'{key}.npy')))
        self.x = torch.cat(obs).cuda()
        self.y = torch.cat(labels).cuda()
        assert len(self.x)==len(self.y)
        self.start = torch.where(self.x[:,275]==0)[0]
        assert len(self.start)==(100 if keys==['valid'] else 100000)
        steps = torch.arange(80,device='cuda')
        self.index = self.start[:,None]+2*steps
        self.length = (torch.cat((self.start[2:],self.start.new_tensor([len(self.x),len(self.x)+1])))-self.start)//2
        assert (self.length>0).all() and (self.length<=80).all()
        self.mask = steps < self.length[:,None]
        self.index.masked_fill_(~self.mask,0)
        assert torch.equal((self.x[self.index,275]*80).round(), steps*self.mask)
        assert (self.x[self.index,277][self.mask] == (self.index%2)[self.mask]).all()
        print('streams',len(self.start),'actions',int(self.y[:,4].sum()))

    def batch(self, ids):
        ix = self.index[ids]
        y = self.y[ix]
        return self.x[ix],y[:,:,:4],self.mask[ids]*y[:,:,4]

def objective(net,batch):
    x,y,mask = batch
    xy,dur,flag,logits = net(x)
    # Fixed-scale mixture avoids averaging mutually incompatible directions.
    err = (xy-y[:,:,None,:2]).square().sum(-1)
    dt = (dur-y[:,:,None,2]).square()
    bce = F.binary_cross_entropy_with_logits(flag,y[:,:,None,3].expand_as(flag),reduction='none')
    nll = -torch.logsumexp(logits.log_softmax(-1)-err/(2*.22**2)-dt/(2*.25**2)-bce,dim=-1)
    pick = logits.argmax(-1,keepdim=True)
    distance = err.detach().gather(-1,pick).squeeze(-1).sqrt()
    return (nll*mask).sum(), (distance*mask).sum(), mask.sum()

@torch.no_grad()
def validate(net,va):
    net.eval()
    stats = torch.stack([torch.stack(objective(net,va.batch(ids)))
                         for ids in torch.arange(len(va.start),device='cuda').split(BATCH)]).sum(0)
    net.train()
    assert torch.isfinite(stats).all() and stats[2]>0
    return (stats[:2]/stats[2]).tolist()

def train(seed):
    verify()
    assert e.read(ROOT/'ready.json')['games']==50000
    done = ROOT/f'{seed}.done.json'
    if done.exists():return
    torch.manual_seed(seed)
    va = Streams(['valid'])
    tr = Streams(PARTS)
    net = Actor().cuda()
    print('parameters',sum(p.numel() for p in net.parameters()))
    net.eval()
    with torch.no_grad():
        x = va.batch(torch.arange(2,device='cuda'))[0]
        for a,b in zip(net(x[:,:7]),net(x)):
            torch.testing.assert_close(a,b[:,:7],rtol=1e-4,atol=2e-5)
    print('causal prefix passed')
    net.train()
    opt = torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=.05,fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=1024)
    start,best,at = 0,math.inf,0
    resume = ROOT/f'{seed}.resume'
    if resume.exists():
        ck = torch.load(resume,map_location='cpu',weights_only=True)
        net.load_state_dict(ck['net'])
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['scaler'])
        torch.cuda.set_rng_state(ck['rng'])
        start,best,at = ck['it'],ck['best'],ck['at']
        del ck
    for i in range(start+1,LIMIT+1):
        lr = 1.2e-4*min(1,i/2000)*(.1+.9*(1+math.cos(math.pi*i/LIMIT))/2)
        opt.param_groups[0]['lr']=lr
        ids = torch.randint(len(tr.start),(BATCH,),device='cuda')
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            val,_,n = objective(net,tr.batch(ids))
            loss = val/n.clamp_min(1)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        if i in (1,10,50) or i%250==0:
            print(time.ctime(),seed,i,'loss',float(loss.detach()),'scale',scaler.get_scale(),'lr',lr)
        if i not in (1,100) and i%1000:continue
        score,meters = validate(net,va)
        print(time.ctime(),'valid',i,'nll',score,'top1_m',meters)
        if score<best:
            best,at = score,i
            e.chunks.atomic(dict(net=net.state_dict(),it=i,nll=score,meters=meters),ROOT/f'{seed}.pt')
        stop = i>=60000 and i-at>=40000
        if i%5000==0 or stop:
            e.chunks.atomic(dict(net=net.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),
                                 it=i,best=best,at=at,rng=torch.cuda.get_rng_state()),resume)
        if stop:break
    e.save(done,dict(seed=seed,it=i,best=best,at=at))

if __name__=='__main__':
    train(int(sys.argv[1]))
