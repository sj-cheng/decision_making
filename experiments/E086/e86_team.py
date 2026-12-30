"""Offline tactical models. Held-out branch ranking is a diagnostic, not game win rate."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_data import *
from e86_branch import dest
from concurrent.futures import ThreadPoolExecutor
ROOT=OUT/'branches'
TASKS=('D3','D5','E2','E3','E4','E5')

def readgroup(item):
    name,t=item
    rows=[]
    for k in range(9):
        with np.load(dest(dict(case=name),t,k)) as z:
            assert z['eligible']
            rows.append(dict(z))
    assert len({str(q['prefix']) for q in rows})==1
    h=rows[0]['h']
    assert all(np.array_equal(q['h'],h) for q in rows)
    a=np.stack([q['goal'] for q in rows]).reshape(3,3,2,2)
    assert np.allclose(a[:,:,0],a[:,:1,0]) and np.allclose(a[:,:,1],a[:1,:,1])
    y=np.stack([q['future'] for q in rows]).reshape(3,3,4,4,2)
    ok=np.stack([q['valid'] for q in rows]).reshape(3,3,4)
    win=np.array([q['win'] for q in rows]).reshape(3,3)
    return h,a,y,ok,win

def dataset(groups):
    with ThreadPoolExecutor(4) as pool:
        return tuple(torch.from_numpy(np.stack(xs)).float() for xs in zip(*pool.map(readgroup,groups)))

class Tactical(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.g=g
        self.local=g in ('D3','E2','E3')
        self.enc=nn.GRU(432,64,batch_first=True)
        self.body=nn.Sequential(nn.Linear(66 if self.local else 132,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.future=nn.Linear(64,32)
        self.head=nn.Linear(96 if g=='E5' else 64,1)
    def forward(self,h,a):
        z=self.enc(h.flatten(0,1))[1][0].reshape(len(h),2,64)
        x=torch.cat((z[:,None,None].expand(-1,3,3,-1,-1),a-h[:,None,None,:,-1,256:258]*10),-1)
        f=self.body(x[:,:,:,0] if self.local else x.flatten(-2))
        pred=self.future(f)
        if self.g=='E5':f=torch.cat((f,pred),-1)
        return self.head(f).squeeze(-1),pred.reshape(len(h),3,3,4,4,2)

def loss(net,data):
    h,a,y,mask,win=data
    q,pred=net(h,a)
    rel=y-h[:,None,None,None,0,-1,None,256:258]*10
    err=F.smooth_l1_loss(pred,rel,reduction='none').mean((-1,-2))
    forecast=(err*mask).sum()/mask.sum().clamp_min(1)
    if net.g.startswith('D'):return forecast
    if net.g=='E3':
        diff=win.mean(-1)
        return F.mse_loss(q[:,:2,0]-q[:,1:,0],diff[:,:2]-diff[:,1:])+F.mse_loss(q[:,0,0]-q[:,2,0],diff[:,0]-diff[:,2])
    return F.binary_cross_entropy_with_logits(q,win)+(forecast if net.g=='E5' else 0.)

def orient(rows):
    h,a,y,mask,win=rows
    return [torch.cat([x,z]) for x,z in zip(rows,(h.flip(1),a.transpose(1,2).flip(3),y.transpose(1,2)[:,:,:,:,[1,0,2,3]],mask.transpose(1,2),win.transpose(1,2)))]

def train(g,s,tr,va,folder):
    folder=folder/g;folder.mkdir(exist_ok=True,parents=True)
    if (folder/f'{s}.json').exists():return
    torch.manual_seed(s)
    net=Tactical(g);opt=torch.optim.AdamW(net.parameters(),lr=.0006)
    best=float('inf')
    for it in range(1,1501):
        i=torch.randint(len(tr[0]),(24,))
        v=loss(net,[x[i] for x in tr]);step(net,opt,v)
        if it==1 or it%50==0:
            with torch.no_grad():
                score=float(loss(net,va))
                assert np.isfinite(score)
                if score>=best:continue
                best=score
                metrics=dict(loss=score,iteration=it,validation_states=len(va[0])//2)
                if g.startswith('E'):
                    q,_=net(*va[:2]);win=va[-1]
                    selected=win.gather(1,q.argmax(1)[:,None]).squeeze(1)
                    metrics.update(paired_success=float(selected.mean()),original=float(win[:,0].mean()))
                e.chunks.atomic(dict(net=net.state_dict(),**metrics),folder/f'{s}.pt')
    e.save(folder/f'{s}.json',metrics)
    print(time.ctime(),g,s,metrics)

def run():
    # Train on each completed stage only. Test ids can share a textual prefix
    # with train ids, so only explicit train/valid manifests are permitted.
    groups=[]
    for stage in (0,1):
        manifest=ROOT/f'stage{stage}.json'
        while not manifest.exists():time.sleep(60)
        groups+=e.read(manifest)['eligible']
        tr,va=[orient(dataset([j for j in groups if j[0] in {x['case'] for x in cases(split)}])) for split in ('train','valid')]
        assert len(tr[0])+len(va[0])==2*len(groups)
        for g in TASKS:
            for s in SEEDS:train(g,s,tr,va,OUT/f'team{stage}')
if __name__=='__main__':
    if sys.argv[1:2]==['check']:
        name,t=sys.argv[2:]
        x=orient(dataset([(name,int(t))]))
        for g in TASKS:
            net=Tactical(g)
            v=loss(net,x);v.backward()
            assert v.isfinite()
            print(g,float(v.detach()))
    else:run()
