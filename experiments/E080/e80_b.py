"""Joint value diagnostic. No ordering, chosen flag, action index or future data in network inputs."""
import sys
from torch import nn
from torch.nn import functional as F
from e80_common import OUT,e,m,SEEDS,B_KINDS,np,torch,menus,step,publish


def data(split):
    cache=OUT/f'B_{split}.npz'
    if not cache.exists():
        rows=[]
        for c,h,x,n,j,groups,won in menus(split):
            for t,i,*ids in groups.tolist():
                r=2*t+i
                q=2*t+1-i
                assert j[r]==ids[0] and j[q]==ids[4]
                assert len(set(ids[:4]))==4 and len(set(ids[4:]))==2
                y=[won]
                for k in range(1,8):
                    item=e.read(m.branch_path(c,split,t,k))
                    assert item['actions'][i]==ids[k//2] and item['actions'][1-i]==ids[4+k%2]
                    y.append(int(item['captures']==2))
                rows.append((h[r],h[q],x[r,ids[:4]],x[q,ids[4:]],np.array(y,np.float32).reshape(4,2)))
        assert len(rows)==(2000 if split=='train' else 400)
        e.base.dump_rows(cache,**{k:np.stack(col) for k,col in zip('habxy',zip(*rows))})
    with np.load(cache) as f:return tuple(torch.from_numpy(f[k]) for k in 'habxy')


class Team(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.state=nn.Sequential(nn.Linear(432,64),nn.LayerNorm(64),nn.SiLU())
        self.history=nn.GRU(64,64,batch_first=True)
        self.edge=nn.Sequential(nn.Linear(126,64),nn.LayerNorm(64),nn.SiLU())
        if kind=='transformer':
            self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,0.,batch_first=True),2)
        if kind=='cross':
            self.att=nn.MultiheadAttention(32,4,batch_first=True)
        if kind=='graph':
            self.msg=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,64))
            self.up=nn.GRUCell(64,64)
        self.out=nn.Sequential(nn.Linear(128 if kind in ('joint','contribution') else 64,64),nn.SiLU(),nn.Linear(64,1))

    def token(self,h,x):
        s=self.history(self.state(h))[0][:,-1]
        return self.edge(torch.cat([s[:,None].expand(-1,x.shape[1],-1),x],-1))

    def forward(self,h,g,x,y):
        l=self.token(h,x)
        r=self.token(g,y)
        if self.kind=='add':return self.out(l)+self.out(r).transpose(1,2)
        l,r=torch.broadcast_tensors(l[:,:,None],r[:,None,:])
        shape=l.shape[:-1]
        l,r=l.reshape(-1,64),r.reshape(-1,64)
        if self.kind in ('joint','contribution'):
            z=torch.cat([l+r,(l-r).abs()],-1)
        elif self.kind=='transformer':
            z=self.enc(torch.stack([l,r],1)).mean(1)
        elif self.kind=='cross':
            def send(u,v):
                u,v=u.reshape(-1,2,32),v.reshape(-1,2,32)
                return self.att(u,v,v,need_weights=False)[0].flatten(1)
            z=l+r+send(l,r)+send(r,l)
        else:
            def update(u,v):return self.up(self.msg(torch.cat([u,v],-1)),u)
            for _ in range(2):l,r=update(l,r),update(r,l)
            z=l+r
        return self.out(z).reshape(shape)


def objective(net,d):
    y=d[-1]
    z=net(*d[:-1])
    loss=F.binary_cross_entropy_with_logits(z,y)
    if net.kind=='contribution':
        for axis in (1,2):
            loss=loss+F.mse_loss(z.sigmoid()-z.sigmoid().mean(axis,keepdim=True),y-y.mean(axis,keepdim=True))
    return loss


def metrics(z,y):
    pair=(y[:,:,None,:]>y[:,None,:,:])
    correct=(z[:,:,None,:]>z[:,None,:,:])
    flip=pair & pair.transpose(1,2).flip(-1)
    gap=(y.gather(1,z.argmax(1,keepdim=True))-y[:,:1]).mean()
    return dict(accuracy=float(correct[pair].float().mean()),flip_both=float(
        (correct & correct.transpose(1,2).flip(-1))[flip].float().mean()),pairs=int(pair.sum()),
        gain=float(gap),bce=float(F.binary_cross_entropy_with_logits(z,y)))


def run(device,smoke=False):
    tr,va=[tuple(t.to(device) for t in data(s)) for s in ('train','valid')]
    print('B geometry',metrics(va[2][:,:,42,None].expand_as(va[-1]),va[-1]),flush=True)
    for seed in (SEEDS[:1] if smoke else SEEDS):
        for kind in B_KINDS:
            if not smoke and (OUT/'B'/f'{kind}_{seed}.json').exists():continue
            torch.manual_seed(seed)
            net=Team(kind).to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            rng=torch.Generator().manual_seed(seed)
            best=-1
            for it in range(1,3 if smoke else 1201):
                ix=torch.randint(len(tr[0]),(48,),generator=rng)
                net.train()
                step(net,opt,objective(net,[t[ix] for t in tr]))
                if it%60 and not smoke:continue
                net.eval()
                with torch.no_grad():
                    z=torch.cat([net(*(v[i:i+64] for v in va[:-1])) for i in range(0,len(va[0]),64)])
                    stat=metrics(z,va[-1])
                    if stat['accuracy']>best:
                        best=stat['accuracy']
                        chosen=dict(stat,iteration=it,device=device)
                        state={k:v.cpu().clone() for k,v in net.state_dict().items()}
            net.load_state_dict(state)
            with torch.no_grad():
                h,g,x,y=[v[:8] for v in va[:-1]]
                z=net(h,g,x,y)
                torch.testing.assert_close(net(g,h,y,x).transpose(1,2),z,rtol=1e-4,atol=2e-5)
                torch.testing.assert_close(net(h,g,x.flip(1),y),z.flip(1),rtol=1e-4,atol=2e-5)
            if not smoke:publish('B',kind,seed,net,chosen)
            else:print('B passed',kind)
    if not smoke:e.save(OUT/'B/ready.json',dict(n=18))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'smoke' in sys.argv)
