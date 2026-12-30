"""Frozen forecasts + local team return readout. Supervision only from training branch outcomes."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e85_data import OUT, OLD, IS_TITAN, lock, np, torch, e, m, cases, verify, sys, SEEDS, time
from e85_future import Future,HORIZONS
from e83_models import nn,F,load,step
from e81_models import OLD as BRANCH
from functools import lru_cache

ROOT=OUT/'bridge'
GROUPS=('plain','C4','F2','F3','F4','F1','C5','C1','C2','C3')

def dataset(split):
    with np.load(BRANCH/f'B_{split}.npz') as f:
        h,b,y=f['h'],f['b'],f['y']
    with np.load(OLD/f'labels/{split}.npz') as f:
        np.testing.assert_array_equal(y,f['original'])
        # Each label keeps the same two teammate interventions for every own action.
        returns=f['y'].mean(2)
    messages=[]
    for c in cases(split):
        with np.load(m.OUT/split/'menus'/(c['case']+'.npz')) as f:
            hist,x,groups=f['h'],f['x'],f['groups']
        for t,i,*ids in groups:
            j=len(messages)
            np.testing.assert_array_equal(h[j],hist[2*t+i])
            np.testing.assert_array_equal(b[j],x[2*t+i,ids[:4]])
            age=int(round(float(h[j,-1,430])*12))
            assert bool(h[j,-1,431])==(t>0)
            if t:
                assert age==1+(t-1)%2
                msg=hist[2*(t-age)+1-i]
                np.testing.assert_allclose(h[j,-1,256:258]+h[j,-1,258:260],msg[-1,256:258],atol=2e-6)
            else:msg=np.zeros_like(h[j])
            messages.append(msg)
    assert len(messages)==len(h)
    return [torch.as_tensor(a,device='cuda',dtype=torch.float32) for a in (h,b,np.stack(messages),returns)]

def future(g,s):
    if g=='plain':return None
    net=Future(g)
    net.load_state_dict(load(OUT/g/f'{s}.pt')['net'])
    return net.eval().requires_grad_(False)

def packet(net,h):
    peer=net.encoder(h)[1][0]
    if net.g=='F1':return net.forecast(peer).view(-1,4,4)[:,:,:2].flatten(1)
    if net.g=='F2':return net.forecast(peer)
    data=net.signal(peer).tanh()
    if net.g=='F4':data=data*(net.gate(peer).sigmoid()>=.5)
    return data

def features(net,h,x,p,check=None):
    n,k=x.shape[:2]
    z=h.new_zeros((n,k,4,14))
    if net is not None:
        enc=net.encoder(h)[1][0]
        a=x[:,:,[0,1,38,43]]
        inp=torch.cat((enc[:,None].expand(-1,k,-1),a,p[:,None].expand(-1,k,-1)),2)
        fused=net.fuse(inp.flatten(0,1))
        if net.g=='C5':
            seq=[]
            for t in range(1,9):
                fused=net.recur(fused.new_ones((n*k,1)),fused)
                if t in HORIZONS:seq.append(fused)
            fused=torch.stack(seq,1)
        z=net.head(fused).reshape(n,k,4,14)
        if check is not None:
            ref=net(h,a[:,0],check)[0]
            torch.testing.assert_close(z[:,0],ref,atol=1e-4,rtol=1e-4)
        # Never feed unsupervised heads into the readout.
        if net.g=='C1':z[...,2:]=0
        if net.g=='C2':z[...,:4]=0;z[...,12:]=0
        if net.g=='C3':z[...,:2]=0;z[...,4:12]=0
    return torch.cat((x,z.flatten(2)),2)

def offline(net,data):
    h,x,msg,y=data
    p=h.new_zeros((len(h),16))
    if net is not None and net.g.startswith('F'):
        v=packet(net,msg)
        p[:,:v.size(1)]=v*h[:,-1,431:]
    return features(net,h,x,p,msg),y

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(118,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64))
        self.out=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,4))
    def forward(self,x):
        a=self.encode(x)
        return self.out(torch.cat((a,a-a.mean(1,keepdim=True)),2))

def loss(z,y):
    delta=y-y.mean(1,keepdim=True)
    q=z.sigmoid()
    return F.binary_cross_entropy_with_logits(z,y)+6*F.mse_loss(q-q.mean(1,keepdim=True),delta)

def score(head,feat):
    q=head(feat).sigmoid()
    return feat[:,:,42]+(q[...,3]+q[...,2])*.5

def fit(g,s,tr,va):
    root=ROOT/g
    root.mkdir(exist_ok=True,parents=True)
    if (root/f'{s}.done.json').exists():return
    net=future(g,s)
    if net is not None:net.cuda()
    a,y=offline(net,tr)
    b,t=offline(net,va)
    torch.manual_seed(s)
    head=Head().cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.0004)
    best=float('inf')
    for it in range(1,2501):
        j=torch.randint(len(a),(128,),device='cuda')
        step(head,opt,loss(head(a[j]),y[j]))
        if it==1 or it%50==0:
            with torch.no_grad():
                val=loss(head(b),t).item()
                assert np.isfinite(val)
                if val<best:
                    weights={k:v.cpu().clone() for k,v in head.state_dict().items()}
                    best,epoch=val,it
    head.load_state_dict(weights)
    with torch.no_grad():
        scores=score(head,b)
        torch.testing.assert_close(score(head,b.flip(1)),scores.flip(1),atol=1e-5,rtol=1e-5)
        pick=scores.argmax(1)
        gain=t[torch.arange(len(t),device='cuda'),pick,-1]-t[:,0,-1]
        meta=dict(best=best,it=epoch,changed=int((pick!=0).sum()),valid=len(t),gain=float(gain.mean()))
    print(time.ctime(),s,g,meta)
    e.chunks.atomic(dict(net=weights,**meta),root/f'{s}.pt')
    e.save(root/f'{s}.done.json',meta)

if __name__=='__main__':
    s=int(sys.argv[2])
    assert IS_TITAN and s in SEEDS
    verify()
    with lock('bridge'+str(s)):
        tr,va=dataset('train'),dataset('valid')
        for g in GROUPS:fit(g,s,tr,va)
