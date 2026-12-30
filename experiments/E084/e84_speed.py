"""Distil executed opponent displacements on training maps only, compare closed-loop cost separately."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e84_actor import *
from e84_data import opponent_examples,archive
from e83_models import step,gpu
import subprocess
root=OUT/'H'
def label(c,smoke=False):
    p=root/'teacher'/(c['case']+'.npz')
    if p.exists() and not smoke:return
    tr,_=play(c,'A',771,0,False,5 if smoke else 80)
    a=opponent_examples(e.read(Path(c['path'])),tr)
    if not smoke:archive(p,xy=a,ms=np.array([r['evader_search']['search_ms'] for r in tr['logs']]))
def train():
    dev=gpu()
    def data(cs):
        a=[]
        for c in cs:
            with np.load(root/'teacher'/(c['case']+'.npz')) as f:a.append(f['xy'])
        return torch.tensor(np.concatenate(a),device=dev)
    tr=data(cases('train'));va=data(cases('valid'))
    for s in SEEDS:
        torch.manual_seed(s)
        net=adv.load(adv.mlp(50,4),adv.OUT/'evader.pt').to(dev).train()
        opt=torch.optim.AdamW(net.parameters(),lr=.0002)
        def loss(x):
            w=x[:,54:]
            return ((net(x[:,:50])-x[:,50:54]).square()*w).sum()/w.sum().clamp_min(1)
        best=float('inf')
        for i in range(6001):
            if i:step(net,opt,loss(tr[torch.randint(len(tr),(256,),device=dev)]))
            if i%100==0:
                with torch.no_grad():v=float(loss(va))
                if v<best:
                    best=v;e.chunks.atomic(net.state_dict(),root/f'{s}.pt')
                print('H1',s,i,v,best)
        net.load_state_dict(load(root/f'{s}.pt'));net.eval()
        with torch.no_grad():
            x=va[:1024,:50]
            def infer(bs):
                if dev=='cuda':torch.cuda.synchronize()
                t=time.perf_counter()
                y=torch.cat([net(a) for a in x.split(bs)])
                if dev=='cuda':torch.cuda.synchronize()
                return y,(time.perf_counter()-t)*1000/len(x)
            ref,t=infer(1)
            times={}
            for bs in [1,8,32,128,512]:
                y,ms=infer(bs)
                torch.testing.assert_close(y,ref,atol=1e-4,rtol=1e-4)
                times[bs]=ms
            e.save(root/f'batch{s}.json',dict(valid=best,ms_per_input=times))
def evaluate(job):
    c,s,n=job
    p=root/f'sim{n}_{s}'/(c['case']+'.json')
    if p.exists():return
    old=sim.StudentEvader
    class Student(old):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.hybrid=n>0
            self.simulations=max(1,n)
            if n!=32:self.net.load_state_dict(load(root/f'{s}.pt'))
    sim.StudentEvader=Student
    start=time.perf_counter()
    try:tr,_=play(c,'A',771,0,False)
    finally:sim.StudentEvader=old
    e.save(p,dict(case=c['case'],budget=n,seconds=time.perf_counter()-start,search=[r['evader_search']['search_ms'] for r in tr['logs']],**e.base.geometry.outcome(tr)))
if __name__=='__main__':
    if sys.argv[1:]==['update']:train()
    else:
        verify();assert not IS_TITAN
        with lock('H'),ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
            pool.submit(label,cases('train')[0],True).result()
            print('preflight passed')
            jobs=[pool.submit(label,c) for c in cases('train')+cases('valid')]
            for i,f in enumerate(as_completed(jobs),1):
                f.result()
                if i%5==0:print(time.ctime(),'teacher',i)
            subprocess.run([sys.executable,'-u',__file__,'update'],check=True)
            jobs=[pool.submit(evaluate,(c,s,n)) for c in cases('test') for n in (0,4,32) for s in (SEEDS if n!=32 else (771,))]
            for i,f in enumerate(as_completed(jobs),1):
                f.result()
                if i%10==0:print(time.ctime(),'speed',i)
            e.save(root/'done.json',dict(n=len(jobs)))
