"""E86: predict spatial goals (not low-level endpoint commands)."""
from e86_data import *
from e85_offline import Route
from e84_pretrain import Actor
from functools import lru_cache

HORIZON={'B1':2,'B2':6,'B3':8,'E1':0}
def spec(g):
    if g.startswith('A'):
        return (20000 if g=='A2' else 50000,100000 if g in ('A2','A3') else 300000)
    return (20000,30000) if g=='E1' else (5000,30000)

class SpatialGoal(nn.Module):
    def __init__(self,g):
        super().__init__()
        w=256 if g=='A7' else 512
        self.model=Actor('transformer' if g=='A7' else 'lstm',6 if g=='A7' else 4,w)
        self.model.points=nn.Linear(w,2)
        self.grid=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,16,3,stride=2,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(576,144)) if g!='A5' else None
    def forward(self,h):
        if self.grid is not None:
            x=self.grid(h[:,:,284:428].reshape(-1,1,12,12)).reshape(*h.shape[:2],144)
            h=torch.cat([h[:,:,:284],x,h[:,:,428:]],2)
        return self.model.points(self.model.encode(h)[0][:,-1])

def build(g):
    if g in ('A5','A6','A7'):return SpatialGoal(g)
    net=Route('B1')
    if g in ('B6','E1'):net.out=nn.Linear(256,12 if g=='B6' else 1)
    return net

@lru_cache(None)
def part(key):
    meta=e.read(OUT/f'{key}.json')
    return torch.from_numpy(np.memmap(OUT/f'{key}.bin',mode='c',dtype='f',shape=(meta['rows'],443)))

def sample(x,i,d):
    t=x[i,432].long()
    lag=torch.arange(3,-1,-1)
    h=x[i[:,None]-2*lag*(t[:,None]>=lag),:432]
    y=(x[i+2*d,256:258]-h[:,-1,256:258])*10 if d else x[i,442:443]
    return h.cuda(),y.cuda()

def loss(g,net,h,y):
    z=net(h)
    if g=='E1':return F.binary_cross_entropy_with_logits(z,y)
    if g=='B6':
        r=z.reshape(-1,4,3)
        v,j=(r[:,:,:2]-y[:,None]).abs().mean(-1).min(1)
        return v.mean()+.2*F.cross_entropy(r[:,:,2],j)
    return F.smooth_l1_loss(z,y)

def train(g,s):
    root=OUT/g;root.mkdir(exist_ok=True)
    done=root/f'{s}.done.json'
    if done.exists():return
    n,steps=spec(g)
    d=HORIZON.get(g,4)
    xs=[part(k) for k in (5000,20000,50000) if k<=n]
    idx=[torch.where(x[:,433]>=d)[0] for x in xs]
    bounds=np.cumsum([0]+[len(v) for v in idx])
    assert sum(int((x[:,432]==0).sum()) for x in xs)==2*n
    va=part('valid');vi=torch.where(va[:,433]>=d)[0]
    torch.manual_seed(s)
    net=build(g).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    resume=root/f'{s}.resume'
    best=float('inf');start=0
    if resume.exists():
        w=load(resume);net.load_state_dict(w['net']);opt.load_state_dict(w['opt'])
        start=w['it'];best=w['best'];torch.set_rng_state(w['rng'])
    print(time.ctime(),g,s,n,'eligible',bounds[-1],'resume',start)
    for it in range(start+1,steps+1):
        r=torch.randint(int(bounds[-1]),(256,))
        batches=[sample(x,j[r[(r>=a)&(r<b)]-a],d) for x,j,a,b in zip(xs,idx,bounds,bounds[1:])]
        h,y=[torch.cat(p) for p in zip(*batches)]
        assert len(h)==256
        net.train();v=loss(g,net,h,y);step(net,opt,v)
        if it!=1 and it%1000:continue
        net.eval()
        with torch.no_grad():
            val=sum(len(i)*float(loss(g,net,*sample(va,i,d))) for i in vi.split(512))/len(vi)
        assert np.isfinite(val)
        print(time.ctime(),g,s,it,'train',float(v.detach()),'valid',val)
        if val<best:
            best=val
            e.chunks.atomic(dict(net={k:v.cpu() for k,v in net.state_dict().items()},it=it,val=val),root/f'{s}.pt')
        if it%5000==0:
            e.chunks.atomic(dict(net=net.state_dict(),opt=opt.state_dict(),it=it,best=best,rng=torch.get_rng_state()),resume)
            if g=='A4' and it==100000:
                # Same seed, architecture, batches, validation cadence: shared prefix.
                import shutil
                a=OUT/'A3';a.mkdir(exist_ok=True)
                shutil.copyfile(root/f'{s}.pt',a/f'{s}.pt')
                e.save(a/done.name,dict(best=best,iterations=it,games=n,prefix='A4'))
    e.save(done,dict(best=best,iterations=steps,games=n))
    resume.unlink(missing_ok=True)

if __name__=='__main__':
    assert IS_TITAN and torch.cuda.is_available()
    verify()
    print('GPU',torch.cuda.get_device_name(),flush=True)
    for g in sys.argv[2:]:train(g,int(sys.argv[1]))
