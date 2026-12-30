"""Full-episode causal recurrent policies. No simulator state is used at inference."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import fcntl
if sys.argv[1:2]==['train']:
    lib=Path(sys.prefix)/'lib/decision-making-cu128'
    if lib.exists():sys.path.insert(0,str(lib))
from e81_models import OLD,m,e,device,step,nn,F,torch,np,IS_TITAN,SEEDS

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E082"))

from e82_budget import OUT
PRIMARY='ABCDEJKL'
SECONDARY='FHI'
OWN=SECONDARY if IS_TITAN else PRIMARY

def dataset(g,split,dev):
    rows=[]
    ptr=0
    if g=='E':
        with np.load(OLD/f'B_{split}.npz') as f:
            bh,bx,by=[f[k] for k in ('h','b','y')]
    for c in m.cases(split):
        folder=OUT/'attempts' if g=='A' else m.OUT
        file=folder/split if g=='A' else folder/split/'menus'
        with np.load(file/(c['case']+'.npz')) as f:
            history,j=f['h'],f['j']
            h=history[:,-1]
            assert len(h)%2==0 and 0<len(h)<=160
            assert np.allclose(h[:,275]*80,np.arange(len(h))//2,atol=1e-4)
            assert np.array_equal(h[:,277],np.arange(len(h))%2)
            mask=j>=0
            if g=='A':
                attempt=f['attempt']
                assert np.all(attempt[mask]>=j[mask]+1)
                vals=[h,mask,(attempt<=4).astype('f')]
            else:
                n,x=f['n'],f['x'][:,:8]
                assert (j<n).all() and (n<=8).all() and (mask==(n>0)).all()
                if g=='E':
                    mask=np.zeros(len(h),bool)
                    xx=np.zeros((len(h),4,62),'f')
                    yy=np.zeros((len(h),4,2),'f')
                    for t,i,*ids in f['groups']:
                        r=2*t+i
                        assert np.array_equal(bh[ptr],history[r]) and np.array_equal(bx[ptr],x[r,ids[:4]])
                        xx[r],yy[r],mask[r]=bx[ptr],by[ptr],True
                        ptr+=1
                    vals=[h,mask,xx,yy]
                elif g=='H':
                    vals=[h,mask,x[np.arange(len(h)),np.maximum(j,0)][:,[0,1,38,43]]]
                else:
                    vals=[h,mask,x,j,n]
                    if g=='F':
                        target=np.zeros((len(h),3),'f')
                        # Peer location 2 s later is a target only.
                        ix=np.arange(max(0,len(h)-4))
                        target[ix,:2]=(h[(ix+4)^1,256:258]-h[ix,256:258])*10
                        target[ix,2]=h[ix,262]
                        vals.append(target)
            for i in (0,1):
                rows.append([torch.from_numpy(a[i::2].copy()) for a in vals])
    if g=='E':assert len(by)==ptr
    return [nn.utils.rnn.pad_sequence(v,batch_first=True).to(dev) for v in zip(*rows)]

class Policy(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.g=g
        self.enc=nn.Sequential(nn.Linear(432,128),nn.LayerNorm(128),nn.SiLU())
        self.rnn=(nn.GRU if g=='B' else nn.LSTM)(128,128,batch_first=True)
        if g=='D':self.att=nn.MultiheadAttention(128,4,batch_first=True)
        if g=='A':self.gate=nn.Linear(128,1)
        elif g=='H':
            self.points=nn.Linear(128,20)
            self.reorder=nn.Sequential(nn.Linear(132,128),nn.SiLU(),nn.Linear(128,1))
        else:
            if g=='F':self.peer=nn.Linear(128,2)
            self.score=nn.Sequential(nn.Linear(190+2*(g=='F'),128),nn.SiLU(),nn.Linear(128,1))
    def encode(self,h,state=None):
        hidden,buf=(None,None) if state is None else state
        z,hidden=self.rnn(self.enc(h),hidden)
        if self.g=='D':
            buf=z if buf is None else torch.cat((buf,z),1)
            mask=torch.ones(z.size(1),buf.size(1),device=z.device,dtype=torch.bool).triu(1+buf.size(1)-z.size(1))
            z=z+self.att(z,buf,buf,attn_mask=mask,need_weights=False)[0]
        return z,(hidden,buf)
    def rank(self,z,x):
        if self.g=='F':z=torch.cat((z,self.peer(z)),1)
        return self.score(torch.cat([z[:,None].expand(-1,x.size(1),-1),x],2)).squeeze(-1)
    def generate(self,z):
        raw=self.points(z).reshape(-1,4,5)
        p=torch.cat([raw[:,:,:2],.14+1.86*raw[:,:,2:3].sigmoid(),raw[:,:,3:4].sigmoid()],2)
        # Independent second scorer cannot influence the generator.
        rerank=self.reorder(torch.cat([z.detach()[:,None].expand(-1,4,-1),p.detach()],2)).squeeze(2)
        return p,raw[:,:,4],rerank

def loss(net,batch):
    h,mask,*rest=batch
    z=net.encode(h)[0][mask]
    vals=[v[mask] for v in rest]
    if net.g=='A':return F.binary_cross_entropy_with_logits(net.gate(z).flatten(),vals[0])
    if net.g=='H':
        p,logits,rank=net.generate(z)
        err=(p-vals[0][:,None]).square()
        err=err[:,:,:2].sum(2)+.2*err[:,:,2:].sum(2)
        best,idx=err.min(1)
        return best.mean()+.2*F.cross_entropy(logits,idx)+.2*F.cross_entropy(rank,(-err.detach()/.15).softmax(1))
    if net.g=='E':
        x,y=vals
        v=net.rank(z,x)
        # Compare all actions under each of two fixed partner choices.
        diff=y[:,:,None]-y[:,None,:]
        gap=v[:,:,None]-v[:,None,:]
        return ((F.softplus(-gap)[:,:,:,None]*(diff>0)).sum()/(diff>0).sum().clamp_min(1)
                +.15*F.binary_cross_entropy_with_logits(v,y.mean(2)))
    x,j,n=vals[:3]
    v=net.rank(z,x).masked_fill(torch.arange(8,device=z.device)[None]>=n[:,None],-1e8)
    result=F.cross_entropy(v,j)
    if net.g=='F':
        t=vals[3]
        result=result+.25*(F.smooth_l1_loss(net.peer(z),t[:,:2],reduction='none')*t[:,2:]).mean()
    return result

@torch.no_grad()
def causal(net,h):
    net.eval()
    q=h[:2,:12]
    full=net.encode(q)[0]
    state=None
    seq=[]
    for t in range(q.size(1)):
        z,state=net.encode(q[:,t:t+1],state)
        seq.append(z)
    torch.testing.assert_close(full,torch.cat(seq,1),atol=3e-5,rtol=1e-4)

def train(g):
    assert g in OWN and g!='I' and len(g)==1
    torch.set_num_threads(1)
    folder=OUT/g
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'train.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dev=device()
        tr,va=[dataset(g,split,dev) for split in ('train','valid')]
        print(g,dev,'valid rows',int(va[1].sum()),flush=True)
        for seed in SEEDS:
            path=folder/f'{seed}.pt'
            if path.exists():continue
            torch.manual_seed(seed)
            net=Policy(g).to(dev)
            causal(net,va[0])
            opt=torch.optim.AdamW(net.parameters(),lr=.0004)
            best=float('inf')
            for it in range(1,801):
                r=torch.randint(len(tr[0]),(12,),device=dev)
                net.train()
                step(net,opt,loss(net,[v[r] for v in tr]))
                if it%50:continue
                net.eval()
                with torch.no_grad():
                    val=float(loss(net,va))
                    assert np.isfinite(val)
                    if val<best:
                        best=val
                        state=dict(net={k:v.cpu().clone() for k,v in net.state_dict().items()},loss=best,it=it)
                    if it%200==0:print(g,seed,it,val,flush=True)
            net.load_state_dict(state["net"])
            causal(net.cpu(),va[0].cpu())
            e.chunks.atomic(state,path)
            print('saved',g,seed,state['it'],best,flush=True)
        e.save(folder/'trained.json',dict(seeds=list(SEEDS)))
if __name__=='__main__':train(sys.argv[2])
