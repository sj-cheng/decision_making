"""A learned 32-float supplement to the standard packet, with or without attention."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e86_data import *
from e85_eval import RoutePlanner,trained

class Signal(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.sender=nn.Sequential(nn.Linear(432,64),nn.SiLU(),nn.Linear(64,8),nn.Tanh())
        self.listener=nn.Linear(432,32)
        self.attn=nn.MultiheadAttention(8,2,batch_first=True) if g=='C15' else None
        self.out=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
    def receive(self,h,code):
        own=self.listener(h[:,-1])
        if self.attn is not None:
            code=self.attn(own.reshape(-1,4,8),code,code,need_weights=False)[0]
        return self.out(torch.cat((own,code.flatten(1)),1))

def pairs(split):
    rows=[]
    for c in cases(split):
        with np.load(m.OUT/split/'menus'/(c['case']+'.npz')) as z:h=z['h'].reshape(-1,2,4,432)
        t=np.arange(1,len(h)-4)
        if not len(t):continue
        send=t-1-(t-1)%2
        assert (t>send).all()
        rows.append((h[t],h[send,::-1],(h[t+4,:,-1,256:258]-h[t,:,-1,256:258])*10))
    return [torch.from_numpy(np.concatenate(v)).flatten(0,1) for v in zip(*rows)]

@torch.no_grad()
def targets(x,s):
    h,b,y=x
    pred=torch.cat([trained('B1',s)(u) for u in h.split(256)])
    return h,b,y-pred

def train(g,s,tr,va):
    folder=OUT/g;folder.mkdir(exist_ok=True)
    if (folder/f'{s}.done.json').exists():return
    torch.manual_seed(s)
    net=Signal(g);opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    best=float('inf')
    def loss(a,b,y):return F.smooth_l1_loss(net.receive(a,net.sender(b)),y)
    for it in range(1,3001):
        i=torch.randint(len(tr[0]),(128,))
        v=loss(*(x[i] for x in tr));step(net,opt,v)
        if it%250:continue
        with torch.no_grad():score=float(loss(*va))
        assert np.isfinite(score)
        print(time.ctime(),g,s,it,score)
        if score<best:
            best=score
            e.chunks.atomic(dict(net=net.state_dict(),val=score,it=it),folder/f'{s}.pt')
    e.save(folder/f'{s}.done.json',dict(best=best,steps=it))

class Listener(RoutePlanner):
    def __init__(self,c,g,s):
        super().__init__(c,'B1',trained('B1',s))
        self.signal=Signal(g)
        self.signal.load_state_dict(load(OUT/g/f'{s}.pt')['net'])
        self.signal.eval()
        self.code=None
    def advance(self,o):
        super().advance(o)
        if self.code is not None:
            h=torch.from_numpy(self.memory[o.agent_id].sequence(o.cycle))[None]
            self.goal=np.clip(self.goal+self.signal.receive(h,self.code)[0].numpy(),-9,9)
            self.rows[-1]=self.goal

if __name__=='__main__':
    verify()
    tr,va=pairs('train'),pairs('valid')
    for s in SEEDS:
        a,b=targets(tr,s),targets(va,s)
        for g in ('C14','C15'):train(g,s,a,b)
