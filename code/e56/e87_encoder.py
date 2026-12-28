"""C8: encode a five-point path with learned convex weights, predicting
the sender's realized position at t+2. No use of E87 outcomes."""
from e87_maps import ROOT, E86
from e86_data import np,torch,nn,F,e,load,time,sys,SEEDS,IS_TITAN
from functools import lru_cache

class Pool(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights=nn.Sequential(nn.Linear(10,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,5))
    def forward(self,x):
        return (self.weights(x.flatten(1)).softmax(1).unsqueeze(2)*x).sum(1)

def samples(key):
    # Frozen E86 cache. Exclude failed actions and boundaries between games.
    n=e.read(E86/f'{key}.json')['rows']
    a=np.memmap(E86/f'{key}.bin',mode='c',dtype='f',shape=(n,443))
    b=np.load(E86/'direct50k'/f'{key}.npy',mmap_mode='r')
    i=np.where((a[:,433]>=2)&(b[:,4]>0))[0]
    assert np.all(a[i+4,432]==a[i,432]+2) and np.all(a[i+4,277]==a[i,277])
    x=torch.tensor(a[i,278:282],device='cuda')
    v,acc=x.split(2,dim=1)
    q,T,cruise=torch.tensor(b[i,:4],device='cuda').split([2,1,1],1)
    w=(15*q/T-7*v-T*acc)/8
    w=w*(1.5/w.norm(dim=1,keepdim=True).clamp_min(1.5))*cruise
    # Quintic Hermite curve with terminal acceleration zero.
    def point(t):
        u=(t/T).clamp_max(1)
        return (q*(10*u**3-15*u**4+6*u**5)+T*v*(u-6*u**3+8*u**4-3*u**5)
                +.5*acc*T*T*u*u*(1-u)**3+T*w*(-4*u**3+7*u**4-3*u**5))
    p=point(.8)
    y=torch.tensor((a[i+4,256:258]-a[i,256:258])*10,device='cuda')
    return torch.stack([point(1.+j*.2)-p for j in range(5)],1),y-p

def train(s):
    assert IS_TITAN and s in SEEDS and torch.cuda.is_available()
    folder=ROOT/'C8';folder.mkdir(exist_ok=True)
    if (folder/f'{s}.done.json').exists():return
    torch.manual_seed(s)
    x,y=samples(5000)
    a,b=samples('valid')
    print(time.ctime(),torch.cuda.get_device_name(),s,len(x),len(a))
    model=Pool().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    best=float('inf')
    for k in range(1,3001):
        i=torch.randint(len(x),(512,),device='cuda')
        loss=F.smooth_l1_loss(model(x[i]),y[i])
        opt.zero_grad();loss.backward();opt.step()
        if k%100==0:
            with torch.no_grad():
                score=F.smooth_l1_loss(model(a),b).item()
                assert np.isfinite(score)
                if score<best:
                    best=score
                    e.chunks.atomic(dict(net=model.state_dict(),loss=best,step=k),folder/f'{s}.pt')
    e.save(folder/f'{s}.done.json',dict(valid_loss=best,uniform_loss=F.smooth_l1_loss(a.mean(1),b).item(),seed=s))
    print(time.ctime(),'complete',s,best)
@lru_cache(3)
def encoder(s):
    model=Pool()
    model.load_state_dict(load(ROOT/'C8'/f'{s}.pt')['net'])
    return model.eval()
if __name__=='__main__':train(int(sys.argv[1]))
