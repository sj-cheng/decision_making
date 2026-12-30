"""Adaptive 2/4/6/8 check budget. Fit attempts on training maps, calibrate on validation only."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e85_data import OUT, IS_TITAN, lock, np, torch, e, cases, verify, sys, SEEDS
from e83_models import nn, F, step, load

class Budget(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.GRU(432,96,batch_first=True)
        self.head=nn.Linear(96,4)
    def forward(self,h):
        return self.head(self.enc(h)[1][0])
    def choose(self,h,level):
        cdf=self(h).softmax(-1).cumsum(-1)
        return 2+2*(cdf[:,:3]<level).sum(1)

def data(split):
    chunks=[]
    for c in cases(split):
        with np.load(OUT/'attempts'/split/(c['case']+'.npz')) as f:
            h,a=f['h'],f['attempt']
        assert len(h)==len(a) and (a>=1).all() and (a<=9).all()
        # No feasible action at 8 checks is not evidence for stopping early.
        chunks.append((h,(a.clip(max=8)-1)//2))
    return [torch.from_numpy(np.concatenate(u)).cuda() for u in zip(*chunks)]

def train(s):
    root=OUT/'H2'
    root.mkdir(exist_ok=True)
    if (root/f'{s}.done.json').exists():return
    torch.manual_seed(s)
    h,a=data('train')
    x,y=data('valid')
    net=Budget().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006)
    best=float('inf')
    for it in range(1,4001):
        j=torch.randint(len(h),(256,),device=h.device)
        step(net,opt,F.cross_entropy(net(h[j]),a[j]))
        if it%100:continue
        with torch.no_grad():
            val=F.cross_entropy(net(x),y).item()
            assert np.isfinite(val)
            if val<best:
                best=val
                weights={k:v.cpu().clone() for k,v in net.state_dict().items()}
                epoch=it
        if it%1000==0:print('H2',s,it,val,best)
    net.load_state_dict(weights)
    with torch.no_grad():
        cdf=net(x).softmax(1).cumsum(1)[:,:3]
        for level in range(50,101):
            b=2+2*(cdf<level/100).sum(1)
            miss=float((b<2*(1+y)).float().mean())
            if miss<=.05:break
        assert miss<=.05
        torch.testing.assert_close(b,net.choose(x,level/100))
    meta=dict(best=best,it=epoch,level=level/100,valid_attempts=len(y),miss=miss,
              mean_budget=float(b.float().mean()),counts=torch.bincount(b,minlength=9).tolist())
    print(s,meta)
    e.chunks.atomic(dict(net=weights,**meta),root/f'{s}.pt')
    e.save(root/f'{s}.done.json',meta)

class Driver(e.Driver):
    def __init__(self,c,net,level):
        super().__init__(c,8)
        self.local_only=True
        self.head,self.level=net,level
        self.counts=[]
    def select(self,o,pools):
        h=torch.from_numpy(self.memory[o.agent_id].sequence(o.cycle))[None]
        self.budget=int(self.head.choose(h,self.level).item())
        self.counts.append(self.budget)
        return super().select(o,pools)

if __name__=='__main__':
    s=int(sys.argv[2])
    assert IS_TITAN and s in SEEDS
    verify()
    with lock('H2-'+str(s)):train(s)
