"""B4/B5: learn time and renewal from teacher paths, without pursuit roles."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e86_fit import *
from e85_eval import RoutePlanner

class Timed(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=Route('B1')
        self.body.out=nn.Identity()
        self.head=nn.Linear(256,12)
        self.gate=nn.Sequential(nn.Linear(259,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,h):
        z=self.body(h)
        return z,self.head(z).view(-1,4,3)

def cost(g,net,x,i):
    h,_=sample(x,i,4)
    z,r=net(h)
    path=((x[i[:,None]+2*torch.arange(1,9),256:258]-x[i,None,256:258])*10).cuda()
    # Compress a demonstrated path using a variable-duration straight segment.
    # Distortion and a per-segment cost determine the supervision, never test returns.
    ends=path[:,1::2]
    errors=[]
    for j in (2,4,6,8):
        reconstructed=path[:,j-1:j]*torch.arange(1,j+1,device=h.device)[None,:,None]/j
        errors.append((reconstructed-path[:,:j]).square().sum(2).mean(1)+.36/j)
    best=torch.stack(errors,1).argmin(1)
    value=F.smooth_l1_loss(r[:,:,:2],ends)+.2*F.cross_entropy(r[:,:,2],best)
    if g=='B5':
        # Compare reusing a past goal and replanning at the same remaining horizon.
        dt=torch.randint(1,5,(len(i),))
        lag=torch.randint(1,5,(len(i),))
        lag=torch.minimum(lag,x[i,432].long())
        with torch.no_grad():
            prev=net(sample(x,i-2*lag,4)[0])[1]
            j=torch.arange(len(i))
            offset=(x[i-2*lag,256:258]-x[i,256:258])*10
            k=((dt+lag-1)//2)
            old=prev[j,k,:2]+offset.cuda()
            left=2*(k+1)-lag
            new=r[j,(left-1)//2,:2].detach()*(left/(2*((left+1)//2))).cuda()[:,None]
            y=path[j,left-1]
            renew=((old-y).norm(dim=1)>(new-y).norm(dim=1)+.1).float()
        inp=torch.cat([z,old,left[:,None].cuda()/8],1)
        value=value+.2*F.binary_cross_entropy_with_logits(net.gate(inp).flatten(),renew)
    return value

def fit(g,s):
    root=OUT/g;root.mkdir(exist_ok=True)
    if (root/f'{s}.done.json').exists():return
    torch.manual_seed(s)
    tr,va=part(5000),part('valid')
    ix,vx=(torch.where(x[:,433]>=8)[0] for x in (tr,va))
    net=Timed().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    best=float('inf')
    for it in range(1,30001):
        v=cost(g,net,tr,ix[torch.randint(len(ix),(256,))])
        step(net,opt,v)
        if it!=1 and it%1000:continue
        with torch.no_grad(),torch.random.fork_rng(devices=[0]):
            torch.manual_seed(8605)
            score=sum(len(i)*float(cost(g,net,va,i)) for i in vx.split(512))/len(vx)
        assert np.isfinite(score)
        print(time.ctime(),g,s,it,float(v.detach()),score)
        if score<best:
            best=score
            e.chunks.atomic(dict(net={k:v.cpu() for k,v in net.state_dict().items()},val=score,it=it),root/f'{s}.pt')
    e.save(root/f'{s}.done.json',dict(best=best,iterations=it))

class Variable(RoutePlanner):
    def advance(self,o):
        h=torch.from_numpy(self.memory[o.agent_id].sequence(o.cycle))[None]
        z,r=self.brain(h)
        left=self.refresh-o.cycle
        reuse=False
        if self.timed=='B5' and self.goal is not None and left>0:
            arg=torch.tensor([*(self.goal-o.pose),left/8],dtype=z.dtype)[None]
            reuse=self.brain.gate(torch.cat([z,arg],1)).item()<0
        if not reuse:
            j=int(r[0,:,2].argmax())
            self.refresh=o.cycle+2*(j+1)
            self.goal=np.clip(o.pose+r[0,j,:2].numpy(),-9,9)
        self.rows.append(self.goal)
        self.goals.append((self.refresh-o.cycle,int(reuse)))

if __name__=='__main__':
    verify()
    for g in ('B4','B5'):fit(g,int(sys.argv[1]))
