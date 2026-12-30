"""E83 offline bootstrap. One sequence per vehicle, no cross-episode memory."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import os,fcntl,contextlib
from functools import lru_cache
if sys.argv[1:2] in (['train'],['update']):
    lib=Path(sys.prefix)/'lib/decision-making-cu128'
    if lib.exists():sys.path.insert(0,str(lib))
from e82_models import OUT as LAST, Policy,SEEDS,IS_TITAN,torch,nn,np,F,m,e,device,step
from experiment_paths import output as experiment_output

OUT = experiment_output("E083", historical=True)
OUT.mkdir(exist_ok=True,parents=True)
@lru_cache(maxsize=1)
def gpu():
    if IS_TITAN and os.getenv('E83_GPU'):
        os.environ['CUDA_VISIBLE_DEVICES']=os.environ['E83_GPU']
        assert torch.cuda.is_available()
        print('Titan GPU',os.environ['E83_GPU'],torch.cuda.get_device_name(0),flush=True)
        return 'cuda'
    return device()
@contextlib.contextmanager
def guard(name):
    with (OUT/(name+'.lock')).open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
def cases(split):
    rows=m.cases(split)
    for c in rows:
        c['path']=str(m.OUT/split/'worlds'/(c['case']+'.json'))
    return rows
def verify():
    maps=set()
    for split,count in [('train',250),('valid',50),('test',200)]:
        cs=cases(split)
        assert len(cs)==len({c['case'] for c in cs})==count
        hashes={c['map_hash'] for c in cs}
        assert len(hashes)*10==count and not maps&hashes
        maps|=hashes
        if split!='valid':assert all(Path(c['path']).exists() for c in cs)

def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def offline(split,dev):
    rows=[]
    for c in cases(split):
        with np.load(m.OUT/split/'menus'/(c['case']+'.npz')) as f:
            h,x,j,n,win=[f[k] for k in ('h','x','j','n','double')]
        assert (n<=8).all() and (j<n).all()
        for i in (0,1):
            u=h[i::2,-1]
            T=len(u)
            assert np.all(u[:,277]==i) and np.allclose(u[:,275]*80,np.arange(T))
            pos=u[:,256:258]*10
            path=np.stack([pos[np.minimum(np.arange(T)+k,T-1)]-pos for k in range(1,5)],1)
            acts=x[i::2,:8][:,:,[0,1,38,43]]
            rows.append([torch.from_numpy(np.asarray(a).copy()) for a in
              (u,h[i::2],acts,j[i::2],n[i::2],path,np.arange(T)[::-1],float(win)*.99**np.arange(T,dtype='f')[::-1])])
    return [nn.utils.rnn.pad_sequence(r,batch_first=True).to(dev) for r in zip(*rows)]
class Goal(Policy):
    def __init__(self):
        super().__init__('H')
        self.goal=nn.Linear(128,2)
    def mean(self,z):return 4.5*torch.tanh(self.goal(z))
class Diff(Policy):
    def __init__(self):
        super().__init__('H')
        self.denoise=nn.Sequential(nn.Linear(138,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,8))
    def predict(self,z,x,t):
        angle=t*1.55
        return self.denoise(torch.cat((z,x,angle.cos(),angle.sin()),1))
    def draw(self,z,noise):
        y=noise
        for k in range(12,0,-1):
            t=y.new_full((len(y),1),k/12)
            angle=1.55*t
            v=self.predict(z,y,t)
            clean=angle.cos()*y-angle.sin()*v
            eps=angle.sin()*y+angle.cos()*v
            prev=angle-1.55/12
            y=prev.cos()*clean+prev.sin()*eps
        return y.reshape(-1,4,2)*2
class World(Policy):
    def __init__(self):
        super().__init__('H')
        self.trans=nn.GRUCell(4,128)
        self.menu=nn.Linear(128,8*5)
        self.value=nn.Linear(128,1)
        self.motion=nn.Linear(128,2)
def build(family):
    return dict(goal=Goal,diff=Diff,world=World,short=lambda:Policy('H'),long=lambda:Policy('H'))[family]()
def loss(net,k,b):
    h,h4,x,j,n,path,left,r=b
    valid=(n>0)&(j>=0)
    if k=='short':
        z=net.encode(h4[valid])[0][:,-1]
    else:
        states=net.encode(h)[0]
        if k in ('goal','diff'):valid=valid&(left>=4)
        z=states[valid]
    action=x[valid][torch.arange(len(z),device=z.device),j[valid]]
    if k=='short':
        p,l,_=net.generate(z)
        err=(p-action[:,None]).square()
        v,ix=(err[:,:,:2].sum(2)+.2*err[:,:,2:].sum(2)).min(1)
        return v.mean()+.2*F.cross_entropy(l,ix)
    if k=='goal':return F.smooth_l1_loss(net.mean(z),path[valid][:,-1])
    if k=='diff':
        clean=path[valid].flatten(1)/2
        t=torch.rand(len(z),1,device=z.device)
        co,si=(1.55*t).cos(),(1.55*t).sin()
        noise=torch.randn_like(clean)
        return F.mse_loss(net.predict(z,co*clean+si*noise,t),co*noise-si*clean)
    # Unroll teacher transitions for three steps. Supervise next available actions and value.
    i,u=torch.where(valid)
    vals=[]
    for lag in range(4):
        menu=net.menu(z).reshape(-1,8,5)
        mask=torch.arange(8,device=z.device)[None]<n[i,u,None]
        l=F.mse_loss(net.value(z).flatten().sigmoid(),r[i,u])
        l=l+F.smooth_l1_loss(menu[:,:,:4][mask],x[i,u][mask])+.15*F.binary_cross_entropy_with_logits(menu[:,:,4],mask.float())
        vals.append(l)
        if lag==3:break
        ok=(left[i,u]>0)
        i,u,z=i[ok],u[ok],z[ok]
        nxt=net.trans(x[i,u,j[i,u]],z)
        vals[-1]=l+F.smooth_l1_loss(net.motion(nxt),path[i,u,0])
        u=u+1
        ok=valid[i,u]
        i,u,z=i[ok],u[ok],nxt[ok]
        vals[-1]=vals[-1]+.2*F.mse_loss(z,states[i,u].detach())
    return torch.stack(vals).mean()
def train(k):
    assert k in (('short','diff','world') if IS_TITAN else ('goal',))
    torch.set_num_threads(1)
    verify()
    dest=OUT/k
    dest.mkdir(exist_ok=True)
    dev=gpu()
    tr,va=[offline(s,dev) for s in ('train','valid')]
    print(k,len(tr[0]),len(va[0]),dev,flush=True)
    for s in SEEDS:
        path=dest/f'{s}.pt'
        if path.exists():continue
        torch.manual_seed(s)
        net=build(k).to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=.0004)
        best=float('inf')
        iters=dict(goal=1400,short=800,diff=4000,world=2400)[k]
        for it in range(1,iters+1):
            ids=torch.randint(len(tr[0]),(12,),device=dev)
            net.train()
            step(net,opt,loss(net,k,[v[ids] for v in tr]))
            if it%100:continue
            with torch.no_grad(),torch.random.fork_rng(devices=[0] if dev=='cuda' else []):
                net.eval()
                torch.manual_seed(830)
                val=float(loss(net,k,va))
                assert np.isfinite(val)
                if val<best:
                    best=val
                    state=dict(net={a:b.cpu().clone() for a,b in net.state_dict().items()},it=it,val=val)
                print(k,s,it,round(val,5),flush=True)
        e.chunks.atomic(state,path)
    e.save(dest/'trained.json',dict(seeds=list(SEEDS)))
if __name__=='__main__':
    with guard(sys.argv[2]+'-train'):train(sys.argv[2])
