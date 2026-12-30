"""Offline diagnostic only. True teammate alternatives are not available to deployed agents."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e83_models import *
from e81_models import OLD

def data(split,dev,repeat):
    with np.load(OLD/f'B_{split}.npz') as f:
        h,a,b,x,y=[f[k] for k in 'habxy']
    if repeat and split=='train':
        files=sorted((OUT/'branches').glob('*_0.json'))
        assert len(files)*8==e.read(OUT/'branches/done.json')['n']
        for path in files:
            i=int(path.stem.split('_')[0])
            y2=np.array([e.read(path.with_name(f'{i}_{k}.json'))['captures']==2 for k in range(8)],dtype='f').reshape(4,2)
            y[i]=(y[i]+y2)/2
    # Order-invariant shared scorer, no ID of the chosen actions.
    rel=(a[:,-1,256:258]-h[:,-1,256:258])*10
    return [torch.from_numpy(v).to(dev) for v in (h,b,x,rel,y)]

class Pair(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.ctx=nn.GRU(432,96,batch_first=True)
        self.own=nn.Sequential(nn.Linear(158,96),nn.SiLU(),nn.Linear(96,32))
        self.peer=nn.Sequential(nn.Linear(8,64),nn.SiLU(),nn.Linear(64,32))
        self.joint=nn.Sequential(nn.Linear(64+(0 if kind=='relative' else 9),96),nn.SiLU(),nn.Linear(96,1))
    def forward(self,h,b,x,rel):
        z=self.ctx(h)[0][:,-1]
        u=self.own(torch.cat((z[:,None].expand(-1,b.size(1),-1),b),-1))
        v=self.peer(torch.cat((rel[:,None].expand(-1,x.size(1),-1),x[:,:,[0,1,38,43,44,45]]),-1))
        pair=list(torch.broadcast_tensors(u[:,:,None],v[:,None,:]))
        if self.kind!='relative':
            for start in (None,44,0):
                d=rel[:,None,None].expand(-1,b.size(1),x.size(1),-1)
                if start is not None:d=d+x[:,None,:,start:start+2]-b[:,:,None,start:start+2]
                pair.extend([d,d.norm(dim=-1,keepdim=True)])
        return self.joint(torch.cat(pair,-1)).squeeze(-1)

def objective(net,batch):
    *obs,y=batch
    z=net(*obs)
    fit=F.binary_cross_entropy_with_logits(z,y)
    if net.kind=='traj':return fit
    gap=y[:,:,None]-y[:,None,:]
    rank=(F.softplus(z[:,None,:]-z[:,:,None])*gap.clamp_min(0)).mean()
    def interaction(t):
        p=t[:,:,0]-t[:,:,1]
        return p-p.mean(1,keepdim=True)
    return fit+2*rank+F.mse_loss(interaction(z.sigmoid()),interaction(y))

def train(kind):
    torch.set_num_threads(1)
    repeat=not IS_TITAN
    if repeat:
        import time
        while not (OUT/'branches/done.json').exists():time.sleep(30)
    dev=gpu()
    tr,va=[data(s,dev,repeat) for s in ('train','valid')]
    root=OUT/('Drepeat' if repeat else 'Dinitial')/kind
    root.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        if (root/f'{seed}.json').exists():continue
        torch.manual_seed(seed)
        net=Pair(kind).to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=.0003)
        best=float('inf')
        for it in range(1,1601):
            idx=torch.randint(len(tr[0]),(64,),device=dev)
            step(net,opt,objective(net,[v[idx] for v in tr]))
            if it%50:continue
            with torch.no_grad():
                val=float(objective(net,va))
                if val<best:
                    best=val
                    state=dict(net={k:v.cpu().clone() for k,v in net.state_dict().items()},iteration=it,loss=val)
        net.load_state_dict(state['net'])
        with torch.no_grad():
            h,b,x,rel,y=va
            score=net(h,b,x,rel)
            torch.testing.assert_close(net(h,b.flip(1),x.flip(1),rel),score.flip((1,2)),atol=1e-5,rtol=1e-4)
            need=(y.max(1).values.min(1).values>0)&(y.sum(2).max(1).values==1)
            assert int(need.sum())==36
            pick=score.argmax(1)
            wins=y.gather(1,pick[:,None]).squeeze(1)
            stats=dict(required=36,changed=int((pick[need,0]!=pick[need,1]).sum()),both_correct=int(wins[need].prod(1).sum()),
                       wins=int(wins.sum()),base=int(y[:,0].sum()),nominal=int(wins[:,0].sum()),loss=best)
        e.chunks.atomic(state,root/f'{seed}.pt')
        e.save(root/f'{seed}.json',stats)
        print(kind,seed,stats,flush=True)
    e.save(root/'done.json',dict(seeds=list(SEEDS)))
if __name__=='__main__':
    for k in sys.argv[2:]:
        with guard('joint-'+k):train(k)
