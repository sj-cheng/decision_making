"""Extra supervised initializations for F5 and H4, separate from 5k B4/B5."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_duration import Timed,cost
from e86_fit import OUT,IS_TITAN,verify,part,torch,step,e,time,sys,load

def train(tag,s,x,idx):
    g={'F5':'B4','H4':'B5'}[tag]
    root=OUT/'warm50k'/tag
    root.mkdir(parents=True,exist_ok=True)
    done=root/f'{s}.done.json'
    if done.exists():return
    torch.manual_seed(s)
    va=part('valid')
    vi=torch.where(va[:,433]>=8)[0]
    net=Timed().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    tmp=root/f'{s}.resume'
    best=float('inf');start=0
    if tmp.exists():
        w=load(tmp);net.load_state_dict(w['net']);opt.load_state_dict(w['opt'])
        start=w['it'];best=w['best'];torch.set_rng_state(w['rng'])
    for i in range(start+1,100001):
        v=cost(g,net,x,idx[torch.randint(len(idx),(256,))])
        step(net,opt,v)
        if i!=1 and i%1000:continue
        with torch.no_grad(),torch.random.fork_rng(devices=[0]):
            torch.manual_seed(8605)
            val=sum(len(j)*float(cost(g,net,va,j)) for j in vi.split(512))/len(vi)
        assert 0<=val<float('inf')
        print(time.ctime(),tag,s,i,float(v.detach()),val)
        if val<best:
            best=val
            e.chunks.atomic(dict(net={k:t.cpu() for k,t in net.state_dict().items()},it=i,val=val),root/f'{s}.pt')
        if not i%5000:
            e.chunks.atomic(dict(net=net.state_dict(),opt=opt.state_dict(),it=i,best=best,rng=torch.get_rng_state()),tmp)
    e.save(done,dict(best=best,iterations=i,games=50000))
    tmp.unlink(missing_ok=True)

if __name__=='__main__':
    assert IS_TITAN and torch.cuda.is_available()
    verify()
    x=torch.cat([part(n) for n in (5000,20000,50000)])
    assert (x[:,432]==0).sum()==100000
    idx=torch.where(x[:,433]>=8)[0]
    assert (x[idx+16,432]==x[idx,432]+8).all()
    print('verified 50000 games',len(idx))
    for tag in sys.argv[2:]:train(tag,int(sys.argv[1]),x,idx)
