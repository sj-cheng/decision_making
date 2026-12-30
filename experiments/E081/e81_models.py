"""E81 first wave. Causal local inputs only. Future fields are supervised targets."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import os,fcntl
if sys.argv[1:2]==['train']:
    lib=Path(sys.prefix)/'lib/decision-making-cu128'
    if lib.exists():sys.path.insert(0,str(lib))

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E080"))

from e80_e import IS_TITAN,SEEDS,torch,np,e,m,device,step,nn,F,OUT as OLD
from experiment_paths import output as experiment_output

OUT = experiment_output("E081", historical=True)
OWN='CFGH' if IS_TITAN else 'ADE'
VERSIONS=['frame','gru','attention']
def prepare(split):
    pieces=[]
    for c in m.cases(split):
        with np.load(m.OUT/split/'menus'/(c['case']+'.npz')) as f:
            h,x,n,j=[f[key] for key in 'hxnj']
            win=float(f['double'])
        assert len(h)%2==0 and n.max()<=8
        # t+1,t+2 are two and four rows ahead; both cars stay inside one episode.
        r=np.where((n>0)&(j>=0))[0]
        frame=h[:,-1]
        pose=frame[:,256:258]*10
        y=np.zeros((len(h),18),np.float32)
        for k in range(2):
            ix=np.arange(max(len(h)-2*(k+1),0))
            u=ix+2*(k+1)
            y[ix,k*2:k*2+2]=pose[u^1]-pose[ix]
            y[ix,4+k]=frame[ix,262]
            for tid in (0,1):
                track=frame[u,263+tid*6:269+tid*6]
                start=6+(2*k+tid)*3
                y[ix,start:start+2]=pose[u]+10*track[:,:2]-pose[ix]
                y[ix,start+2]=(track[:,5]>0)&(track[:,4]==0)
        future=np.zeros((len(h),6),np.float32)
        future[:-2,:2]=pose[2:]-pose[:-2]
        future[:-2,2:4]=frame[2:,[268,274]]
        future[:-2,4]=1
        future[:,5]=win
        pieces.append((h[r],x[r,:8],n[r],j[r],y[r],future[r]))
    return [torch.from_numpy(np.concatenate(v)) for v in zip(*pieces)]

def data(group,split,dev):
    if group=='A':
        with np.load(OLD/f'B_{split}.npz') as f:
            arrays=[torch.from_numpy(f[k]) for k in ('h','b','y')]
    else:arrays=prepare(split)
    assert all(torch.isfinite(v).all() for v in arrays)
    return [v.to(dev) for v in arrays]

class Net(nn.Module):
    def __init__(self,g,v):
        super().__init__()
        self.g,self.v=g,v
        self.enc=nn.Sequential(nn.Linear(432,128),nn.LayerNorm(128),nn.SiLU())
        if v==1:self.hist=nn.GRU(128,128,batch_first=True)
        if v==2:
            self.pos=nn.Parameter(torch.randn(1,4,128)*.01)
            self.hist=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,256,0.,batch_first=True),2)
        self.aux=nn.Linear(128,dict(C=4,F=8,G=1,D=24,H=20).get(g,1))
        self.head=nn.Sequential(nn.Linear(128+62+dict(C=4,F=8).get(g,0),128),nn.SiLU(),nn.Linear(128,5 if g=='E' else 1))
    def forward(self,h,x=None):
        z=self.enc(h)
        if self.v==1:z=self.hist(z)[0]
        if self.v==2:z=self.hist(z+self.pos)
        z=z[:,-1]
        a=self.aux(z)
        if self.g in 'DHG':return a
        if self.g in 'CF':z=torch.cat((z,a),1)
        b=self.head(torch.cat((z[:,None].expand(-1,x.size(1),-1),x),2))
        return b,a

def loss(net,d):
    g=net.g
    if g=='A':
        h,x,y=d
        z=net(h,x)[0].squeeze(-1)
        # Same peer action, different own action. Learn gain relative to geometry.
        gap=y[:,1:,0]-y[:,:1,0]
        return F.mse_loss((z[:,1:]-z[:,:1]).tanh(),gap)
    h,x,n,j,y,f=d
    ix=torch.arange(len(j),device=j.device)
    t=x[ix,j]
    if g=='G':return F.binary_cross_entropy_with_logits(net(h).flatten(),(j<4).float())
    if g in 'DH':
        a=net(h)
        p=a[:,:20].reshape(-1,4,5)
        error=(p[:,:,:2]-t[:,None,:2]).square().sum(-1)+.2*(p[:,:,2]-t[:,None,38]).square()+.2*(p[:,:,3]-t[:,None,43]).square()
        val,best=error.min(1)
        cost=val.mean()+.2*F.cross_entropy(p[:,:,4],best)
        if g=='D':cost=cost+peer_loss(a[:,20:],y)
        return cost
    b,a=net(h,x)
    mask=torch.arange(8,device=h.device)[None]>=n[:,None]
    if g=='E':
        pred=b[ix,j]
        return F.binary_cross_entropy_with_logits(pred[:,0],f[:,5])+(F.smooth_l1_loss(pred[:,1:],f[:,:4],reduction='none')*f[:,4:5]).mean()
    imitation=F.cross_entropy(b[:,:,0].masked_fill(mask,-1e8),j)
    if g=='C':return imitation+peer_loss(a,y)
    tr=y[:,6:].reshape(-1,4,3)
    return imitation+.25*(F.smooth_l1_loss(a.reshape(-1,4,2),tr[:,:,:2],reduction='none')*tr[:,:,2:]).mean()

def peer_loss(a,y):
    return .25*(F.smooth_l1_loss(a,y[:,:4],reduction='none')*y[:,4:6].repeat_interleave(2,1)).mean()

def train(g):
    assert g in OWN and len(g)==1
    folder=OUT/g
    folder.mkdir(exist_ok=True,parents=True)
    guard=(folder/'train.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dev=device()
    tr,va=[data(g,split,dev) for split in ('train','valid')]
    print(g,dev,len(tr[0]),len(va[0]),flush=True)
    scores=[]
    for v,name in enumerate(VERSIONS):
        scores.append([])
        for seed in SEEDS:
            path=folder/f'{name}_{seed}.pt'
            if not path.exists():
                torch.manual_seed(seed)
                model=Net(g,v).to(dev)
                opt=torch.optim.AdamW(model.parameters(),lr=.0004)
                best=float('inf')
                for it in range(1,1201):
                    r=torch.randint(len(tr[0]),(128,),device=dev)
                    model.train()
                    step(model,opt,loss(model,[a[r] for a in tr]))
                    if it%100:continue
                    model.eval()
                    with torch.no_grad():
                        val=float(sum(loss(model,[a[r] for a in va])*len(r) for r in torch.arange(len(va[0]),device=dev).split(512))/len(va[0]))
                    assert np.isfinite(val)
                    if val<best:
                        best=val
                        state=dict(net={k:w.cpu().clone() for k,w in model.state_dict().items()},iteration=it,loss=val)
                    if it%400==0:print(g,name,seed,it,val,flush=True)
                e.chunks.atomic(state,path)
            scores[-1].append(torch.load(path,map_location='cpu',weights_only=True)['loss'])
    e.save(folder/'selected.json',dict(index=int(np.argmin(np.mean(scores,1))),versions=VERSIONS,loss=scores))
    print(g,'selected',scores,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    assert sys.argv[1]=='train'
    train(sys.argv[2])
