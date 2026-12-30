"""One GPU lane per seed. Nested training sets; validation never enters training."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e84_data import *
from e83_models import Policy,nn,F,step,load
from functools import lru_cache

# number of episodes, network, depth, width, updates
CFG={'B1':(250,'lstm',1,128,20000),'B2':(1000,'lstm',1,128,20000),
     'B3':(5000,'lstm',1,128,20000),'B4':(5000,'lstm',3,256,50000),
     'B5':(5000,'lstm',4,512,100000),'B6':(5000,'transformer',6,256,100000),
     'B7':(5000,'transformer',8,512,100000)}
for g in ('B4','B5','B6','B7'):
    CFG[g+'small']=(250,*CFG[g][1:4],20000)

class Actor(nn.Module):
    def __init__(self,kind,layers,w):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(432,w),nn.LayerNorm(w),nn.SiLU())
        self.att=kind=='transformer'
        if self.att:
            self.pos=nn.Parameter(torch.randn(1,4,w)*.02)
            self.seq=nn.TransformerEncoder(nn.TransformerEncoderLayer(w,8,w*3,dropout=0.,batch_first=True,norm_first=True),layers,enable_nested_tensor=False)
            for layer in self.seq.layers:nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
        else:self.seq=nn.LSTM(w,w,layers,batch_first=True)
        self.points=nn.Linear(w,20)
    def encode(self,h):
        z=self.enc(h)
        return (self.seq(z+self.pos),None) if self.att else self.seq(z)
    def generate(self,z):
        r=self.points(z).reshape(-1,4,5)
        return torch.cat([r[:,:,:2],.14+1.86*r[:,:,2:3].sigmoid(),r[:,:,3:4].sigmoid()],2),r[:,:,4],None
def model(g):
    _,kind,layers,w,_=CFG[g]
    return Policy('H') if layers==1 else Actor(kind,layers,w)
def files(n):
    ps=[m.OUT/'train/menus'/(c['case']+'.npz') for c in cases('train')]
    if n>250:ps.extend(OUT/'extra/menus'/(c['case']+'.npz') for c in extra()[:n-250])
    return ps
def dataset(ps):
    xs=[];ys=[]
    for p in ps:
        with np.load(p) as f:
            if 'y' in f:
                h,y,ok=f['h'],f['y'],f['mask']
            else:
                h,j=f['h'],f['j']
                ok=j>=0
                y=f['x'][np.arange(len(j)),j][:,[0,1,38,43]]
            xs.append(h[ok]);ys.append(y[ok])
    data=tuple(torch.from_numpy(np.concatenate(a)).float().cuda() for a in (xs,ys))
    assert data[0].shape[1:]==(4,432) and all(t.isfinite().all() for t in data)
    return data
def loss(net,x,y):
    z=net.encode(x)[0][:,-1]
    p,l,_=net.generate(z)
    d=(p-y[:,None]).square()
    v,j=(d[:,:,:2].sum(-1)+.2*d[:,:,2:].sum(-1)).min(1)
    return v.mean()+.2*F.cross_entropy(l,j)
def train(g,s,tr,va):
    torch.manual_seed(s)
    iters=CFG[g][-1]
    folder=OUT/g
    folder.mkdir(exist_ok=True)
    best=folder/f'{s}.pt';latest=folder/f'{s}.resume'
    net=model(g).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    start=0;score=float('inf')
    if latest.exists():
        w=load(latest)
        net.load_state_dict(w['net']);opt.load_state_dict(w['opt'])
        start=w['it'];score=w['best'];torch.cuda.set_rng_state(w['rng'])
    print(g,s,'rows',len(tr[0]),'parameters',sum(p.numel() for p in net.parameters()),'start',start)
    for it in range(start+1,iters+1):
        ix=torch.randint(len(tr[0]),(256,),device='cuda')
        net.train()
        l=loss(net,tr[0][ix],tr[1][ix]);step(net,opt,l)
        if it==1 or it%500==0:
            net.eval()
            with torch.no_grad():
                val=sum(len(x)*float(loss(net,x,y)) for x,y in zip(*(v.split(512) for v in va)))/len(va[0])
            assert np.isfinite(val)
            print(time.ctime(),g,s,it,'train',round(float(l.detach()),6),'valid',round(val,6))
            if val<score:
                score=val
                e.chunks.atomic(dict(net=net.state_dict(),it=it,val=val),best)
            e.chunks.atomic(dict(net=net.state_dict(),it=it,opt=opt.state_dict(),best=score,rng=torch.cuda.get_rng_state()),latest)
    e.save(folder/f'{s}.done.json',dict(best=score,iters=iters,config=CFG[g]))
    latest.unlink(missing_ok=True)
def lane(s):
    assert IS_TITAN and torch.cuda.is_available()
    verify()
    va=dataset([m.OUT/'valid/menus'/(c['case']+'.npz') for c in cases('valid')])
    size=0
    for g in ['B1','B4small','B6small','B5small','B7small','B2','B3','B4','B6','B5','B7']:
        if (OUT/g/f'{s}.done.json').exists():continue
        n=CFG[g][0]
        if n!=size:
            ps=files(n)
            print('waiting for',n,'training episodes')
            while not all(p.exists() for p in ps):time.sleep(60)
            tr=dataset(ps);size=n
        train(g,s,tr,va)
if __name__=='__main__':
    s=int(sys.argv[-1])
    with lock('pretrain-'+str(s)):lane(s)
