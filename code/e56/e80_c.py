"""Predict the teammate's 1s and 2s displacements from the last packet, in metres."""
import sys
from torch import nn
from torch.nn import functional as F
from e80_common import OUT,e,SEEDS,C_KINDS,np,torch,menus,step,publish


def examples(h):
    # Rows alternate cars. Never cross an episode boundary. Exclude the start before any packet.
    r=np.arange(2,len(h)-4)
    ref=h[r,-1,256:258]+h[r,-1,258:260]
    y=np.stack([10*(h[(r^1)+2*k,-1,256:258]-ref) for k in (1,2)],1)
    assert (h[r,-1,262]==1).all()
    return r,y


def data(split,device):
    cache=OUT/f'C_{split}.npz'
    if not cache.exists():
        parts=[]
        for _,h,*_ in menus(split):
            r,y=examples(h)
            parts.append((h[r],y))
        x,y=[np.concatenate(col) for col in zip(*parts)]
        e.base.dump_rows(cache,x=x,y=y)
    with np.load(cache) as f:return tuple(torch.from_numpy(f[k]).to(device) for k in 'xy')


def cv(x):
    age=x[:,-1,-2]*12
    return x[:,-1,None,260:262]*(age[:,None,None]+x.new_tensor([1.,2.])[None,:,None])


class Predictor(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.enc=nn.Sequential(nn.Linear(432,64),nn.LayerNorm(64),nn.SiLU())
        if kind in ('gru','mixture'):self.gru=nn.GRU(64,64,batch_first=True)
        if kind=='temporal':
            self.pos=nn.Parameter(torch.randn(1,4,64)*.03)
            self.tr=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,0.,batch_first=True),2)
        if kind=='attention':
            self.query=nn.Linear(9,64)
            self.att=nn.MultiheadAttention(64,4,batch_first=True)
        self.head=nn.Sequential(nn.Linear(256 if kind=='mlp' else 64,96),nn.SiLU(),nn.Linear(96,18 if kind=='mixture' else 4))

    def forward(self,x):
        z=self.enc(x)
        if self.kind=='temporal':z=self.tr(z+self.pos)[:,-1]
        elif self.kind in ('gru','mixture'):z=self.gru(z)[0][:,-1]
        elif self.kind=='attention':
            q=self.query(torch.cat([x[:,-1:,258:263],x[:,-1:,-4:]],-1))
            z=self.att(q,z,z,need_weights=False)[0][:,0]+q[:,0]
        else:z=z.flatten(1)
        a=self.head(z)
        if self.kind!='mixture':return a.reshape(-1,2,2)+cv(x),None
        a=a.reshape(-1,3,6)
        logp=a[:,:,4].log_softmax(1)
        sigma=a[:,:,5].clamp(-2,2)
        mu=a[:,:,:4]+cv(x).flatten(1)[:,None]
        return (mu*logp.exp()[:,:,None]).sum(1).reshape(-1,2,2),(mu,logp,sigma)


def metric(x,y,p):
    err=(p-y).norm(dim=-1)
    age=(x[:,-1,-2]*12).round()
    assert torch.isfinite(err).all()
    return dict(mean=float(err.mean()),error_m=err.mean(0).tolist(),within_1m=(err<=1).float().mean(0).tolist(),
                by_age={str(i):err[age==i].mean(0).tolist() for i in (1,2)})


def run(device,smoke=False):
    x,y=data('train',device)
    v,w=data('valid',device)
    baseline={'cv':metric(v,w,cv(v)),'hold':metric(v,w,torch.zeros_like(w)),
              'intent':metric(v,w,10*(v[:,-1,None,-4:-2]-v[:,-1,None,258:260]))}
    print('C examples',len(x),len(v),baseline,flush=True)
    if not smoke:e.save(OUT/'C/baselines.json',baseline)
    for seed in (SEEDS[:1] if smoke else SEEDS):
        for kind in C_KINDS:
            if not smoke and (OUT/'C'/f'{kind}_{seed}.json').exists():continue
            torch.manual_seed(seed)
            net=Predictor(kind).to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.0005)
            rng=torch.Generator().manual_seed(seed)
            best=float('inf')
            for it in range(1,3 if smoke else 1601):
                ix=torch.randint(len(x),(128,),generator=rng)
                net.train()
                p,aux=net(x[ix])
                loss=F.smooth_l1_loss(p,y[ix])
                if aux is not None:
                    mu,lp,sigma=aux
                    sq=(y[ix].flatten(1)[:,None]-mu).square().sum(-1)
                    loss=loss-.2*torch.logsumexp(lp-4*sigma-.5*sq*(-2*sigma).exp(),1).mean()
                step(net,opt,loss)
                if it%80 and not smoke:continue
                net.eval()
                with torch.no_grad():
                    pred=torch.cat([net(u)[0] for u in v.split(256)])
                    stat=metric(v,w,pred)
                    if stat['mean']<best:
                        best=stat['mean']
                        state={k:t.cpu().clone() for k,t in net.state_dict().items()}
                        chosen=dict(stat,iteration=it,device=device)
            net.load_state_dict(state)
            if not smoke:publish('C',kind,seed,net,chosen)
            else:print('C passed',kind)
    if not smoke:e.save(OUT/'C/ready.json',dict(n=15))


if __name__=='__main__':
    torch.set_num_threads(1)
    run('cpu',True)
