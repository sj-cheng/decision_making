"""Free routes, data scaling and distillation. Bounded device batches even at 50k games."""
from e85_data import *
import e84_pretrain as pt
from e83_models import Diff,load,nn,F,step

SIZE=dict(A1=10000,A2=20000,A3=50000,A4=20000,A5=20000,A6=20000)
FIRST=('B1','B2','B3','B4','H1')
def files(n):
    ps=pt.files(5000)
    for limit in (10000,20000,50000):
        if n<limit:break
        root=OUT/str(limit)
        assert (root/'ready.json').is_file()
        ps.extend(root/'extra/menus'/(c['case']+'.npz') for c in e.read(root/'extra/cases.json'))
    assert len(ps)==len(set(ps))==n
    return ps

class Dataset:
    def __init__(self,ps):
        # Reconstruct history with the original current-frame padding rule.
        parts=[]
        for p in ps:
            with np.load(p) as f:
                h=f['h'][:,-1]
                assert len(h)%2==0 and np.all(h[:,277]==np.arange(len(h))%2)
                if 'y' in f:
                    y,ok=f['y'],f['mask']
                else:
                    j=f['j'];ok=j>=0
                    y=f['x'][np.arange(len(j)),j][:,[0,1,38,43]]
                ticks=np.arange(len(h))//2
                parts.append((h,y,ok,ticks,len(h)//2-1-ticks))
        self.h,self.y,mask,self.t,self.left=[torch.from_numpy(np.concatenate(x)) for x in zip(*parts)]
        self.direct=torch.where(mask.bool())[0]
        self.route=torch.where(self.left>=4)[0]
        assert torch.isfinite(self.h).all() and torch.isfinite(self.y).all()
    def batch(self,idx,g):
        lag=torch.arange(11 if g in ('A4','A6') else 3,-1,-1)
        pos=idx[:,None]-2*lag*(self.t[idx,None]>=lag)
        h=self.h[pos].float()
        if g.startswith('B'):
            y=10*(self.h[idx[:,None]+torch.arange(2,10,2),256:258]-h[:,None,-1,256:258])
        else:y=self.y[idx]
        return h.cuda(),y.float().cuda()

class Route(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(432,256),nn.LayerNorm(256),nn.SiLU())
        self.seq=nn.LSTM(256,256,2,batch_first=True)
        self.out=nn.Linear(256,dict(B1=2,B2=8,B3=36)[g])
    def forward(self,h):return self.out(self.seq(self.enc(h))[0][:,-1])

class Spatial(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.base=pt.model('B5' if g=='A5' else 'B6')
        if self.base.att:self.base.pos=nn.Parameter(torch.randn(1,12,256)*.02)
        self.grid=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,16,3,stride=2,padding=1),nn.SiLU(),
                                nn.Flatten(),nn.Linear(576,144))
    def encode(self,h):
        m=self.grid(h[:,:,284:428].reshape(-1,1,12,12)).reshape(len(h),h.size(1),144)
        return self.base.encode(torch.cat([h[:,:,:284],m,h[:,:,428:]],2))
    def generate(self,z):return self.base.generate(z)

def build(g):
    if g=='B4':return Diff()
    if g.startswith('B'):return Route(g)
    if g in ('A5','A6'):return Spatial(g)
    if g=='A4':
        net=pt.model('B6');net.pos=nn.Parameter(torch.randn(1,12,256)*.02)
        return net
    return pt.model('B1' if g=='H1' else 'B5')

def loss(g,net,h,y,teacher):
    if g=='B4':
        z=net.encode(h)[0][:,-1]
        angle=torch.rand(len(h),1,device=h.device)*1.55
        a,b=angle.cos(),angle.sin()
        x=y.flatten(1)/2
        noise=torch.randn_like(x)
        return F.mse_loss(net.predict(z,a*x+b*noise,angle/1.55),a*noise-b*x)
    if g=='B1':return F.smooth_l1_loss(net(h),y[:,-1])
    if g=='B2':return F.smooth_l1_loss(net(h),y.flatten(1))
    if g=='B3':
        r=net(h).view(-1,4,9)
        paths=r[:,:,:8].reshape(-1,4,4,2)
        err=(paths-y[:,None]).abs().mean((2,3))
        v,j=err.min(1)
        sep=torch.triu_indices(4,4,1,device=h.device)
        dist=(paths[:,sep[0]]-paths[:,sep[1]]).norm(dim=-1).mean(-1)
        return v.mean()+.15*F.cross_entropy(r[:,:,8],j)+.05*F.relu(.8-dist).mean()
    if g=='H1':
        with torch.no_grad():tp,tl,_=teacher.generate(teacher.encode(h)[0][:,-1])
        p,l,_=net.generate(net.encode(h)[0][:,-1])
        return pt.loss(net,h,y)+F.smooth_l1_loss(p,tp)+.4*F.kl_div(l.log_softmax(1),tl.softmax(1),reduction='batchmean')
    return pt.loss(net,h,y)

def fit(g,s,tr,va):
    folder=OUT/g;folder.mkdir(exist_ok=True)
    torch.manual_seed(s)
    teacher=None
    if g=='H1':
        teacher=pt.model('B5')
        teacher.load_state_dict(load(OLD/'B5'/f'{s}.pt')['net'])
        teacher.cuda().eval()
    net=build(g).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    best=float('inf');it0=0
    tmp=folder/f'{s}.resume'
    if tmp.exists():
        w=load(tmp);net.load_state_dict(w['net']);opt.load_state_dict(w['opt'])
        best=w['best'];it0=w['it'];torch.set_rng_state(w['rng']);torch.cuda.set_rng_state(w['gpu'])
    ix=tr.route if g.startswith('B') else tr.direct
    vx=va.route if g.startswith('B') else va.direct
    total=100000 if g in SIZE else 30000
    print(time.ctime(),g,s,'rows',len(ix),'updates',total,'resume',it0)
    for it in range(it0+1,total+1):
        h,y=tr.batch(ix[torch.randint(len(ix),(256,))],g)
        net.train();l=loss(g,net,h,y,teacher);step(net,opt,l)
        if it!=1 and it%500:continue
        net.eval()
        with torch.no_grad(),torch.random.fork_rng(devices=[0]):
            torch.manual_seed(8500)
            val=sum(len(j)*float(loss(g,net,*va.batch(j,g),teacher)) for j in vx.split(512))/len(vx)
        assert np.isfinite(val) and torch.isfinite(l)
        print(time.ctime(),g,s,it,'loss',float(l),'valid',val)
        if val<best:
            best=val
            e.chunks.atomic(dict(net={k:v.cpu() for k,v in net.state_dict().items()},val=best,it=it),folder/f'{s}.pt')
        e.chunks.atomic(dict(net=net.state_dict(),opt=opt.state_dict(),best=best,it=it,rng=torch.get_rng_state(),
                             gpu=torch.cuda.get_rng_state()),tmp)
    e.save(folder/f'{s}.done.json',dict(best=best,iterations=total,games=SIZE.get(g,5000)))
    tmp.unlink()

def lane(s):
    assert IS_TITAN and torch.cuda.is_available()
    verify()
    va=Dataset([m.OUT/'valid/menus'/(c['case']+'.npz') for c in cases('valid')])
    tr=None;size=0
    for g in [*FIRST,'A1','A2','A4','A5','A6','A3']:
        if (OUT/g/f'{s}.done.json').exists():continue
        n=SIZE.get(g,5000)
        if n!=size:
            del tr
            if n>5000:
                print(time.ctime(),'waiting',n)
                while not (OUT/str(n)/'ready.json').exists():time.sleep(30)
            tr=Dataset(files(n));size=n
        fit(g,s,tr,va)
if __name__=='__main__':
    s=int(sys.argv[2])
    with lock('offline'+str(s)):lane(s)
