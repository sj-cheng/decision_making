"""Matched E85/E86 four-second regression with shared prefixes and separate selection."""
import sys,time,os,hashlib
from pathlib import Path
import numpy as np

_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

import torch
import e86_fit as orig
import e85_offline as prior
from e87_r_maps import OUT,read,write,sha
from e87_r_cache import CACHE,episode

SEEDS=(771,772,773)
# name -> network, games, iterations, validation interval
PLAN={'R6':('B1',5000,30000,500),'R1':('A4',5000,100000,1000),
      'R2':('A4',20000,100000,1000),'R3':('A4',50000,100000,1000),
      'R4':('A4',50000,300000,1000),'R5':('A7',50000,300000,1000)}
GROUPS={'R1':['R6','R1'],'R2':['R2'],'R4':['R3','R4'],'R5':['R5']}
EXPORT=OUT/'exports'

def save(p,v):
    t=p.with_suffix('.writing')
    torch.save(v,t)
    t.replace(p)

def status(tag,**more):
    write(OUT/'status'/(tag+'.json'),dict(time=time.time(),**more))

def part(key):
    m=read(CACHE/f'{key}.json')
    assert m['run']==sha(OUT/'teacher.json')
    a=np.memmap(CACHE/f'{key}.bin',mode='c',dtype='f',shape=(m['rows'],434))
    assert hashlib.sha256(a).hexdigest()==m['sha']
    return torch.from_numpy(a)

class Buffer:
    def __init__(self,x,device):
        self.eligible=torch.where(x[:,433]>=4)[0]
        self.x=x.to(device)
        self.lag=torch.arange(3,-1,-1,device=device)
    def batch(self,i):
        i=i.to(self.x.device)
        t=self.x[i,432].long()
        j=i[:,None]-2*self.lag*(t[:,None]>=self.lag)
        h=self.x[j,:432]
        y=(self.x[i+8,256:258]-h[:,-1,256:258])*10
        return h.cuda(),y.cuda()

def smoke(seed):
    # Real successful and timed-out games both eligible. Do not use validation data.
    files=[int(p.stem) for p in (OUT/'data').glob('*.npz') if int(p.stem)>=50]
    while len(files)<3:
        time.sleep(8)
        files=[int(p.stem) for p in (OUT/'data').glob('*.npz') if int(p.stem)>=50]
    schedule=read(OUT/'schedule.json')
    x=torch.from_numpy(np.concatenate([episode(i,schedule[i],sha(OUT/'teacher.json')) for i in sorted(files)[:3]]))
    buf=Buffer(x,'cuda')
    i=buf.eligible[torch.arange(256)%len(buf.eligible)]
    h,y=buf.batch(i)
    a,b=orig.sample(x,i,4)
    assert torch.equal(h,a) and torch.equal(y,b)
    torch.manual_seed(seed)
    ref=prior.build('B1')
    torch.manual_seed(seed)
    net=orig.build('A4')
    assert all(torch.equal(t,net.state_dict()[k]) for k,t in ref.state_dict().items())
    ref=ref.cuda()
    opt=torch.optim.AdamW(ref.parameters(),lr=.0004)
    for g in ['A4','A7']:
        torch.manual_seed(seed)
        net=orig.build(g).cuda()
        trainer=torch.optim.AdamW(net.parameters(),lr=.0004)
        for j in range(3):
            v=orig.loss(g,net,h,y)
            orig.step(net,trainer,v)
            if g=='A4':
                v2=prior.loss('B1',ref,h,y[:,None],None)
                orig.step(ref,opt,v2)
                assert torch.equal(v,v2) and all(torch.equal(p,q) for p,q in zip(net.parameters(),ref.parameters()))
        print('probe passed',g,seed,float(v.detach()),torch.cuda.get_device_name())
    status(f'probe{seed}',verified=True,seed=seed,device=torch.cuda.get_device_name(),samples=256)

def fit(group,seed):
    arms=GROUPS[group]
    if all((EXPORT/f'{a}_{seed}.pt').exists() for a in arms): return
    g,n,steps,_=PLAN[group]
    tag=f'{group}_{seed}'
    status(tag,phase='waiting',games=n,steps=steps)
    while not (CACHE/f'{n}.json').exists(): time.sleep(15)
    keys=[k for k in (5000,20000,50000) if k<=n]
    parts=[part(k) for k in keys]
    assert sum(int((x[:,432]==0).sum()) for x in parts)==2*n
    run=sha(OUT/'teacher.json')
    hashes=[read(CACHE/f'{k}.json')['sha'] for k in ['valid']+keys]
    total=sum(x.numel()*4 for x in parts)
    device='cuda' if torch.cuda.mem_get_info()[0]>total+5*1024**3 else 'cpu'
    buffers=[Buffer(x,device) for x in parts]
    bounds=np.cumsum([0]+[len(b.eligible) for b in buffers])
    va=Buffer(part('valid'),'cuda')
    valid=[va.batch(j) for j in va.eligible.split(512)]
    torch.manual_seed(seed)
    net=orig.build(g).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    best={a:None for a in arms}
    start=0
    resume=OUT/(tag+'.resume')
    if resume.exists():
        r=torch.load(resume,map_location='cpu',weights_only=True)
        assert r['run']==run and r['data']==hashes
        net.load_state_dict(r['net'])
        opt.load_state_dict(r['opt'])
        best=r['best']
        torch.set_rng_state(r['rng'])
        torch.cuda.set_rng_state(r['gpu'])
        start=r['it']
    print(time.ctime(),tag,'games',n,'storage',device,'eligible',bounds[-1],'resume',start)
    for it in range(start+1,steps+1):
        r=torch.randint(int(bounds[-1]),(256,))
        batches=[b.batch(b.eligible[r[(r>=l)&(r<u)]-l]) for b,l,u in zip(buffers,bounds,bounds[1:])]
        h,y=[torch.cat(xs) for xs in zip(*batches)]
        assert len(h)==256
        net.train()
        v=orig.loss(g,net,h,y)
        orig.step(net,opt,v)
        due=[a for a in arms if it<=PLAN[a][2] and (it==1 or it%PLAN[a][3]==0)]
        if not due: continue
        net.eval()
        with torch.no_grad():
            val=sum(len(x)*float(orig.loss(g,net,x,z)) for x,z in valid)/len(va.eligible)
        assert np.isfinite(val)
        for a in due:
            if best[a] is None or val<best[a]['val']:
                best[a]=dict(it=it,val=val,net={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
            if it==PLAN[a][2]:
                checkpoint=dict(best[a],arm=a,seed=seed,games=n,steps=it,model=PLAN[a][0],run=run,data=hashes)
                p=EXPORT/f'{a}_{seed}.pt'
                if not p.exists(): save(p,checkpoint)
        if it%5000==0:
            save(resume,dict(net=net.state_dict(),opt=opt.state_dict(),it=it,best=best,rng=torch.get_rng_state(),
                             gpu=torch.cuda.get_rng_state(),data=hashes,run=run))
        status(tag,phase='complete' if it==steps else 'training',games=n,step=it,steps=steps,
               valid=val,best={k:t['it'] for k,t in best.items()})
        print(time.ctime(),tag,it,float(v.detach()),val)
    resume.unlink(missing_ok=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    s=int(sys.argv[1])
    assert s in SEEDS and torch.cuda.is_available()
    for group in sys.argv[2:]:
        if group=='probe': smoke(s)
        else: fit(group,s)
        torch.cuda.empty_cache()
