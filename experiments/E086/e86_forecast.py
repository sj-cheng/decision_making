"""D1/D2 auxiliary forecasts. Inputs restricted to a single pursuer's history."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e86_fit import *
from e85_future import dataset,old
class Forecast(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.g=g
        self.model=Actor('lstm' if g=='D1' else 'transformer',2,192)
        self.model.points=nn.Linear(192,2+4*(4 if g=='D1' else 8))
    def outputs(self,h):
        z=self.model.points(self.model.encode(h)[0][:,-1])
        return z[:,:2],z[:,2:].reshape(len(z),4,-1,2)
    def forward(self,h):return self.outputs(h)[0]

def objective(net,b):
    h,valid,own,peer,enemy,active=b
    goal,z=net.outputs(h)
    def reg(x,y,ok):
        d=F.smooth_l1_loss(x,y,reduction='none').mean(-1)
        return (d*ok).sum()/ok.sum().clamp_min(1)
    v=reg(goal,own[:,2],valid[:,2])+reg(z[:,:,:2],enemy,valid[:,:,None]*active)
    if net.g=='D2':
        v=v+reg(z[:,:,2],own,valid)+reg(z[:,:,3],peer,valid)
    return v

def fields(cs):
    h,_,_,valid,own,peer,enemy,active,_,_=dataset(cs)
    return h,valid,own,peer,enemy,active
def fit(g,s,tr,va):
    folder=OUT/g;folder.mkdir(exist_ok=True)
    if (folder/f'{s}.done.json').exists():return
    torch.manual_seed(s)
    net=Forecast(g).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    best=float('inf')
    for it in range(1,30001):
        i=torch.randint(len(tr[0]),(256,),device='cuda')
        net.train();loss=objective(net,[x[i] for x in tr]);step(net,opt,loss)
        if it!=1 and it%1000:continue
        net.eval()
        with torch.no_grad():
            score=sum(len(b[0])*float(objective(net,b)) for b in zip(*(x.split(512) for x in va)))/len(va[0])
        assert np.isfinite(score)
        print(time.ctime(),g,s,it,float(loss.detach()),score)
        if score<best:
            best=score
            e.chunks.atomic(dict(net={k:v.cpu() for k,v in net.state_dict().items()},val=score,it=it),folder/f'{s}.pt')
    e.save(folder/f'{s}.done.json',dict(best=best,iterations=it))
if __name__=='__main__':
    verify()
    cs=old.extra()
    assert len(cs)==4750 and not {c['map_hash'] for c in cs[:4500]}&{c['map_hash'] for c in cs[4500:]}
    va=fields(cs[4500:]);tr=fields(cs[:4500])
    print('verified splits',len(tr[0]),len(va[0]))
    for g in ('D1','D2'):fit(g,int(sys.argv[1]),tr,va)
