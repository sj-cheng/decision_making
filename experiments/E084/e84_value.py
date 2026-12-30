"""Counterfactual diagnostics. Paired true teammate options are training-only inputs."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e84_data import *
from e81_models import OLD
from e83_models import nn,F,step,load

def data(split,repeated):
    with np.load(OLD/f'B_{split}.npz') as f:
        h,a,b,x,orig=[f[k] for k in 'habxy']
    with np.load(OUT/f'labels/{split}.npz') as f:
        np.testing.assert_array_equal(f['original'],orig)
        y=f['y']
    if repeated and split=='train':
        for p in (OUT/'repeat0').glob('*_0.json'):
            i=int(p.stem.split('_')[0])
            for k in range(8):
                values=2*y[i,k//2,k%2]
                for n in (0,1):
                    q=e.read(OUT/f'repeat{n}/{i}_{k}.json')
                    values+=[int(q['captures']==2 and q['double']<=q['t']+dt) for dt in (10,20,40,80)]
                y[i,k//2,k%2]=values/4
    rel=(a[:,-1,256:258]-h[:,-1,256:258])*10
    return [torch.as_tensor(t,dtype=torch.float32,device='cuda') for t in (h,b,x,rel,y)]

class Pair(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.g=g
        self.enc=nn.GRU(432,128,batch_first=True)
        self.own=nn.Sequential(nn.Linear(190,128),nn.SiLU(),nn.Linear(128,64))
        self.peer=nn.Sequential(nn.Linear(64,128),nn.SiLU(),nn.Linear(128,64))
        self.score=nn.Sequential(nn.Linear(198,128),nn.SiLU(),nn.Linear(128,4))
    def forward(self,h,b,x,rel):
        z=self.enc(h)[0][:,-1]
        a=self.own(torch.cat([z[:,None].expand(-1,4,-1),b],-1))
        p=self.peer(torch.cat([x,rel[:,None].expand(-1,2,-1)],-1))
        a,p=torch.broadcast_tensors(a[:,:,None],p[:,None])
        diffs=[rel[:,None,None]+x[:,None,:,i:i+2]-b[:,:,None,i:i+2] for i in (0,44)]
        v=torch.cat([a,p,a*p,*diffs,*[d.norm(dim=-1,keepdim=True) for d in diffs]],-1)
        return self.score(v)
def objective(g,z,y):
    if g=='E1':return F.binary_cross_entropy_with_logits(z,y)
    if g=='E2':
        d=z[:,:,None]-z[:,None,:]
        diff=y[:,:,None]-y[:,None,:]
        return F.smooth_l1_loss(d,diff)
    fit=F.binary_cross_entropy_with_logits(z,y)
    effect=y-y.mean(1,keepdim=True)
    q=z.sigmoid()
    return fit+3*F.mse_loss(q-q.mean(1,keepdim=True),effect)+F.mse_loss(q[:,:,1]-q[:,:,0],y[:,:,1]-y[:,:,0])
def train(g,s,tr,va,root):
    folder=root/g
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/f'{s}.json').exists():return
    members=[]
    for mbr in range(3 if g=='E4' else 1):
        torch.manual_seed(84000+s+1000*mbr)
        net=Pair(g).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.00035)
        best=float('inf')
        ids=torch.arange(len(tr[0]),device='cuda')
        if g=='E4':ids=ids[torch.randint(len(ids),ids.shape,device='cuda')]
        for it in range(1,6001):
            j=ids[torch.randint(len(ids),(128,),device='cuda')]
            z=net(*[u[j] for u in tr[:-1]])
            step(net,opt,objective(g,z,tr[-1][j]))
            if it%100==0:
                with torch.no_grad():
                    z=net(*va[:-1]);v=float(objective(g,z,va[-1]))
                    if v<best:
                        best=v
                        state=dict(net={k:u.cpu().clone() for k,u in net.state_dict().items()},loss=v,it=it)
                    if it%1000==0:print(time.ctime(),g,s,mbr,it,v,best)
        net.load_state_dict(state['net'])
        e.chunks.atomic(state,folder/f'{s}_{mbr}.pt')
        with torch.no_grad():
            z=net(*va[:-1])
            torch.testing.assert_close(z.flip((1,2)),net(va[0],va[1].flip(1),va[2].flip(1),va[3]),atol=1e-5,rtol=1e-4)
            members.append(z if g=='E2' else z.sigmoid())
    pred=torch.stack(members)
    q=pred.mean(0)-.5*pred.std(0,unbiased=False)
    y=va[-1][...,-1]
    need=(y.max(1).values.min(1).values>0)&(y.sum(2).max(1).values==1)
    assert int(need.sum())==36
    pick=q[...,-1].argmax(1)
    w=y.gather(1,pick[:,None]).squeeze(1)
    stats=dict(required=int(need.sum()),changed=int((pick[need,0]!=pick[need,1]).sum()),both_correct=int(w[need].prod(1).sum()),
               wins=int(w.sum()),base=int(y[:,0].sum()),uncertainty=float(pred.std(0,unbiased=False).mean()))
    print(g,s,stats)
    e.save(folder/f'{s}.json',stats)
if __name__=='__main__':
    s=int(sys.argv[-1])
    assert IS_TITAN and torch.cuda.is_available()
    with lock('value'+str(s)):
        for repeat in (False,True):
            required=OUT/('repeat1/done.json' if repeat else 'labels/train.npz')
            while not required.exists():time.sleep(30)
            tr,va=[data(split,repeat) for split in ('train','valid')]
            for g in ['E1','E2','E3','E4']:train(g,s,tr,va,OUT/('value4' if repeat else 'value2'))
