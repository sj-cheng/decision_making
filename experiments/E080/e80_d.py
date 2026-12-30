"""E80 D. Learn to use explicit peer motion fields on a shared feasible menu."""
import sys
from torch import nn
from torch.nn import functional as F
from e80_common import OUT,e,a,m,SEEDS,D_KINDS,np,torch,menus,step,publish
from e80_c import examples


def data(split,device):
    cache=OUT/f'D_{split}.npz'
    if not cache.exists():
        rows=[]
        for c,h,x,n,j,_,_ in menus(split):
            valid=(j>=0)&(n>=2)
            r,future=examples(h)
            y=np.zeros((len(h),5),np.float32)
            y[r,:4]=future.reshape(len(r),4)
            y[r,4]=1
            assert n.max()<=8
            rows.append((h[valid],x[valid,:8],n[valid],j[valid],y[valid]))
        e.base.dump_rows(cache,**{k:np.concatenate(col) for k,col in zip('hxnjy',zip(*rows))})
    with np.load(cache) as f:return [torch.from_numpy(f[k]).to(device) for k in 'hxnjy']


def motion(h):
    return torch.cat([h[...,258:263],h[...,-4:]],-1)


def age_or_drop(h):
    # Emulate missing/older motion fields only. Historical fused beliefs cannot be undone.
    p=motion(h).clone()
    r=torch.rand(len(h),device=h.device)
    old=p[:,0].clone()
    delta=h[:,0,256:258]-h[:,-1,256:258]
    old[:,:2]+=delta
    old[:,5:7]+=delta
    old[:,7]+=3/12
    available=(old[:,4]>0)&(old[:,7]*12<=4.01)&(h[:,-1,275]-h[:,0,275]>.03)
    p[:,-1]=torch.where(((r<.25)&available)[:,None],old,p[:,-1])
    p[(r>=.25)&(r<.5)]=0
    return p


class MotionActor(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.base=e.RankNet('gru')
        if kind=='gate':
            self.gate=nn.Sequential(nn.Linear(25,48),nn.SiLU(),nn.Linear(48,1))
        if kind in ('attention','temporal','dual','predict'):
            self.embed=nn.Linear(9,48)
            self.query=nn.Linear(62,48)
            self.score=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
            if kind in ('attention','temporal'):
                self.att=nn.MultiheadAttention(48,4,batch_first=True)
                if kind=='temporal':
                    self.pos=nn.Parameter(torch.randn(1,4,48)*.02)
                    self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(48,4,96,0.,batch_first=True),2)
            else:
                self.rnn=nn.GRU(48,48,batch_first=True)
                if kind=='predict':
                    self.pred=nn.Linear(48,4)
                    self.future=nn.Linear(4,48)

    def scores(self,h,x,mask=None):
        p=age_or_drop(h) if self.kind=='drop' and self.training else motion(h)
        # Direct geometry score is the teacher decision rule and would leak the label.
        u=x.clone()
        u[:,:,42]=0.
        z=h.clone()
        pred=None
        if self.kind in ('gate','control','drop'):
            if self.kind=='gate':
                w=self.gate(torch.cat([p,h[:,:,263:279]],-1)).sigmoid()
                p=p*w
            z[:,:,258:263]=p[:,:,:5]
            z[:,:,-4:]=p[:,:,5:]
            u[:,:,9:14]=p[:,-1:,:5]
            u[:,:,46:48]=p[:,-1:,5:7]*10
            u[:,:,48]=p[:,-1:,7]*12
            u[:,:,49]=p[:,-1:,8]
            return self.base(z,u,mask),pred
        z[:,:,258:263]=0
        z[:,:,-4:]=0
        u[:,:,9:14]=0
        u[:,:,46:50]=0
        base=self.base(z,u,mask)
        q=self.query(u)
        keys=self.embed(p)
        if self.kind in ('attention','temporal'):
            if self.kind=='temporal':keys=self.enc(keys+self.pos)
            # A null token is always available, including at a zero-message start.
            keys=torch.cat([keys,torch.zeros_like(keys[:,:1])],1)
            absent=torch.cat([p[:,:,4]==0,torch.zeros_like(p[:,:1,4],dtype=torch.bool)],1)
            extra=self.att(q,keys,keys,key_padding_mask=absent,need_weights=False)[0]
        else:
            context=self.rnn(keys)[0][:,-1]
            if self.kind=='predict':
                pred=self.pred(context)
                context=context+self.future(pred)
            extra=context[:,None].expand_as(q)
        correction=self.score(torch.cat([q,extra],-1)).squeeze(-1)
        return base+correction*p[:,-1:,4],pred

    def forward(self,h,x,mask=None):
        return self.scores(h,x,mask)[0]


def loss(net,data,r):
    h,x,n,j,y=[v[r] for v in data]
    mask=torch.arange(x.shape[1],device=x.device)[None,:]<n[:,None]
    z,pred=net.scores(h,x,mask)
    ce=F.cross_entropy(z,j)
    extra=0 if pred is None else .25*(F.smooth_l1_loss(pred,y[:,:4],reduction='none').mean(1)*y[:,4]).mean()
    return ce+extra,ce,(z.argmax(1)==j).float().mean()


def actor(c,name):
    kind,seed=name.split('_')
    p=m.planner(c)
    p.independent_actions=True
    p.tag=name
    p.net=MotionActor(kind)
    p.net.load_state_dict(torch.load(OUT/'D'/(name+'.pt'),map_location='cpu',weights_only=True))
    p.net.eval()
    return p


def check(net,va):
    net.eval()
    with torch.no_grad():
        h,x,n=va[0][:8],va[1][:8],va[2][:8]
        mask=torch.arange(8,device=x.device)[None]<n[:,None]
        z=net(h,x,mask)
        assert z.isfinite().all()
        torch.testing.assert_close(z.flip(1),net(h,x.flip(1),mask.flip(1)),rtol=2e-4,atol=2e-5)
        k=int(n[0])
        torch.testing.assert_close(z[:1,:k],net(h[:1],x[:1,:k]),rtol=2e-4,atol=2e-5)
        alt=x.clone()
        alt[:,:,42]=100
        torch.testing.assert_close(net(h,alt,mask),z)


def run(device,smoke=False):
    tr,va=[data(split,device) for split in ('train','valid')]
    print('D menus',len(tr[0]),len(va[0]),flush=True)
    for seed in (SEEDS[:1] if smoke else SEEDS):
        for kind in D_KINDS:
            tag=f'{kind}_{seed}'
            if not smoke and (OUT/'D'/f'{tag}.json').exists():continue
            torch.manual_seed(seed)
            net=MotionActor(kind)
            net.base.load_state_dict(torch.load(a.MODELS/f'teacher_{seed}.pt',map_location='cpu',weights_only=True))
            net=net.to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.0002)
            rng=torch.Generator().manual_seed(seed)
            best=float('inf')
            for it in range(1,3 if smoke else 1201):
                net.train()
                ix=torch.randint(len(tr[0]),(96,),generator=rng)
                step(net,opt,loss(net,tr,ix)[0])
                if it%100 and not smoke:continue
                net.eval()
                with torch.no_grad():
                    rows=torch.arange(len(va[0]) if not smoke else 128)
                    v=sum(torch.stack(loss(net,va,r)[1:])*len(r) for r in rows.split(256))/len(rows)
                    if float(v[0])<best:
                        best=float(v[0])
                        state={k:t.cpu().clone() for k,t in net.state_dict().items()}
                        chosen=dict(ce=best,imitation_accuracy=float(v[1]),iteration=it,device=device)
            net.load_state_dict(state)
            check(net,va)
            if smoke:
                print('D passed',kind,flush=True)
            else:
                publish('D',kind,seed,net,chosen)
                p=actor(m.cases('valid')[0],tag)
                h,x=[v[:2] for v in va[:2]]
                with torch.no_grad():
                    torch.testing.assert_close(p.net(h.cpu(),x.cpu()),net(h,x).cpu(),atol=.001,rtol=.001)
    if not smoke:
        # Release to the shared queue only after an actual simulator forward pass for each variant.
        from e80_sim import Receiver,simulate
        c=m.cases('valid')[0]
        for k in D_KINDS:
            ps={i:actor(c,f'{k}_{SEEDS[0]}') for i in range(2)}
            simulate(c,ps,Receiver(7),3)
            assert all(any(r[0][3]>=0 for r in p.records) for p in ps.values())
        e.save(OUT/'D/ready.json',dict(n=21))


if __name__=='__main__':
    torch.set_num_threads(1)
    run('cpu',True)
