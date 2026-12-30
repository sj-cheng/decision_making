"""C/F offline pretraining. The opponent arrays are targets only. No future or current peer observations at inference."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e85_data import *
from e83_models import nn,F,step
HORIZONS=(1,2,4,8)
VARIANTS=('C4','F1','F2','F3','F4','C1','C2','C3','C5')

def dataset(cs):
    chunks=[]
    for c in cs:
        with np.load(OLD/'extra/menus'/(c['case']+'.npz')) as f:
            h=f['h'];act=f['y'];ok=f['mask'];state=f['enemy']
        n=len(state)
        assert len(h)==2*n
        np.testing.assert_allclose(h[:,-1,256:258]*10,state[:,4:8].reshape(-1,2),atol=2e-5)
        t,i=np.where(ok.reshape(n,2))
        good=t<n-1;t,i=t[good],i[good]
        ix=t*2+i
        pose=h[ix,-1,256:258]*10
        dt=np.array(HORIZONS)[None,:]
        u=t[:,None]+dt
        valid=u<n;u=u.clip(max=n-1)
        positions=state[u,:8].reshape(len(ix),4,4,2)
        rel=(positions-pose[:,None,None,:])
        own=np.take_along_axis(rel,(2+i)[:,None,None,None],axis=2)[:,:,0]
        peer=np.take_along_axis(rel,(3-i)[:,None,None,None],axis=2)[:,:,0]
        enemy=rel[:,:,:2]
        active=state[u,16:18]>0
        future_peer=h[2*u+(1-i[:,None]),-1]
        seen=(future_peer[:,:,[268,274]]>.5)&(future_peer[:,:,[267,273]]<.001)
        age=np.rint(h[ix,-1,430]*12).astype(int)
        arrived=h[ix,-1,431]>.5
        assert np.all((t[~arrived]==0)) and np.all(age[arrived]>=1)
        sent=t-age
        assert (sent>=0).all() and ((sent[arrived]%2)==0).all()
        msg=h[2*sent+1-i].copy()
        msg[~arrived]=0
        me=h[2*u+i[:,None],-1]
        own_seen=(me[:,:,[268,274]]>.5)&(me[:,:,[267,273]]<.001)
        chunks.append((h[ix],act[ix],msg,valid,own,peer,enemy,active,seen,own_seen))
    return [torch.from_numpy(np.concatenate(x)).float().cuda() for x in zip(*chunks)]

class Future(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.g=g
        self.encoder=nn.GRU(432,128,batch_first=True)
        self.forecast=nn.Linear(128,4*4)
        self.signal=nn.Linear(128,16)
        self.gate=nn.Linear(128,1)
        self.fuse=nn.Sequential(nn.Linear(128+4+16,192),nn.SiLU(),nn.Linear(192,128))
        self.recur=nn.GRUCell(1,128)
        self.head=nn.Linear(128,14 if g=='C5' else 4*14)
    def forward(self,h,a,msg):
        z=self.encoder(h)[1][0]
        zero=z.new_zeros((len(h),16))
        aux=cost=z.new_zeros(())
        solo=self.forecast(z).view(-1,4,4)
        if self.g.startswith('F'):
            peer=self.encoder(msg)[1][0]
            raw=self.forecast(peer).view(-1,4,4)
            if self.g=='F1':zero[:,:8]=raw[:,:,:2].flatten(1)
            elif self.g=='F2':zero=raw.flatten(1)
            else:
                zero=self.signal(peer).tanh()
                if self.g=='F4':
                    prob=self.gate(peer).sigmoid()
                    send=(prob>=.5).float()+prob-prob.detach()
                    cost=(prob[:,0]*h[:,-1,431]).mean()
                    zero=zero*send
            zero=zero*h[:,-1,431:]
        out=self.fuse(torch.cat((z,a,zero),1))
        if self.g=='C5':
            seq=[]
            for _ in range(8):
                out=self.recur(out.new_ones((len(h),1)),out)
                seq.append(out)
            pred=self.head(torch.stack([seq[t-1] for t in HORIZONS],1))
        else:pred=self.head(out).view(-1,4,14)
        return pred,solo,cost

def loss(net,b):
    h,a,msg,valid,own,peer,enemy,active,seen,own_seen=b
    z,solo,cost=net(h,a,msg)
    def mean(y,mask=valid):return (y*mask).sum()/mask.sum().clamp_min(1)
    def reg(p,t):return mean(F.smooth_l1_loss(p,t,reduction='none').mean(-1))
    def sight(v):return mean(F.binary_cross_entropy_with_logits(v,seen,reduction='none').mean(-1))
    err=z[:,:,4:8].reshape_as(enemy)-enemy
    logscale=z[:,:,8:12].reshape_as(enemy).clamp(-2.,3.)
    nll=mean((.5*err.square()*(-2*logscale).exp()+logscale).mean(-1),valid[:,:,None]*active)
    losses=[reg(z[:,:,:2],own),nll,reg(z[:,:,2:4],peer)+.25*sight(z[:,:,12:])]
    if net.g in ['C1','C2','C3']:return losses[int(net.g[1])-1]
    if net.g.startswith('F'):
        # The sender is trained to predict its own motion and detections.
        aux=reg(solo[:,:,:2],own)
        aux=aux+.25*mean(F.binary_cross_entropy_with_logits(solo[:,:,2:],own_seen,reduction='none').mean(-1))
        return sum(losses)+.25*aux+.03*cost
    return sum(losses)

def fit(g,s,tr,va):
    root=OUT/g;root.mkdir(exist_ok=True)
    if (root/f'{s}.done.json').exists():return
    torch.manual_seed(s)
    net=Future(g).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005)
    best=float('inf')
    for it in range(1,20001):
        ix=torch.randint(len(tr[0]),(256,),device='cuda')
        l=loss(net,[x[ix] for x in tr])
        step(net,opt,l)
        if it==1 or it%500==0:
            with torch.no_grad():
                score=sum(len(b[0])*float(loss(net,b)) for b in zip(*(x.split(1024) for x in va)))/len(va[0])
            assert np.isfinite(score) and torch.isfinite(l)
            print(time.ctime(),g,s,it,'loss',float(l),'valid',score)
            if score<best:
                best=score
                e.chunks.atomic(dict(net={k:v.cpu() for k,v in net.state_dict().items()},it=it,valid=score),root/f'{s}.pt')
    e.save(root/f'{s}.done.json',dict(best=best,updates=it))

def run(s):
    assert IS_TITAN and torch.cuda.is_available()
    cs=old.extra()
    assert not {c['map_hash'] for c in cs[:4500]}&{c['map_hash'] for c in cs[4500:]}
    va=dataset(cs[4500:]);tr=dataset(cs[:4500])
    print('offline future rows',len(tr[0]),len(va[0]))
    for g in VARIANTS:fit(g,s,tr,va)
if __name__=='__main__':
    s=int(sys.argv[2])
    with lock('future'+str(s)):run(s)
