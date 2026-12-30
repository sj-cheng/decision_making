"""Time synchronous opponent inference across concurrent games, against unbatched H1."""
import multiprocessing as mp
import queue
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e84_speed import root
from e84_actor import *
from e84_data import ProcessPoolExecutor

def setup(slots,requests,outputs):
    global slot,inbox,replies
    slot=slots.get(timeout=60);inbox=requests;replies=outputs[slot]
class Proxy:
    def __call__(self,x):
        inbox.put((slot,x.numpy().copy()))
        return torch.from_numpy(replies.get(timeout=120))
def run_one(c,s):
    path=root/f'batch_sim_{s}'/(c['case']+'.json')
    if path.exists():return
    old=sim.StudentEvader
    class Evader(old):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.hybrid=False;self.net=Proxy()
    sim.StudentEvader=Evader
    t=time.perf_counter()
    try:tr,_=play(c,'A',771,0,False)
    finally:sim.StudentEvader=old
    e.save(path,dict(case=c['case'],seconds=time.perf_counter()-t,**e.base.geometry.outcome(tr)))
@torch.inference_mode()
def serve(pool,requests,outputs,s):
    model=adv.load(adv.mlp(50,4),root/f'{s}.pt')
    jobs=[pool.submit(run_one,c,s) for c in cases('test')]
    counts=[]
    start=time.perf_counter()
    while any(not f.done() for f in jobs):
        for f in jobs:
            if f.done():f.result()
        try:items=[requests.get(timeout=.1)]
        except queue.Empty:continue
        deadline=time.perf_counter()+.003
        while len(items)<len(outputs):
            try:items.append(requests.get(timeout=max(0,deadline-time.perf_counter())))
            except queue.Empty:break
        x=torch.from_numpy(np.stack([a for _,a in items]))
        y=model(x)
        if len(counts)<50:torch.testing.assert_close(y,torch.stack([model(a) for a in x]),atol=1e-4,rtol=1e-4)
        counts.append(len(items))
        for (i,_),pred in zip(items,y):outputs[i].put(pred.numpy().copy())
    for f in jobs:f.result()
    assert len(list((root/f'batch_sim_{s}').glob('*.json')))==200
    print(s,'elapsed',time.perf_counter()-start,'inferences',sum(counts),'batches',len(counts))
if __name__=='__main__':
    verify();assert not IS_TITAN
    n=len(os.sched_getaffinity(0))
    ctx=mp.get_context('fork')
    slots=ctx.Queue();requests=ctx.Queue()
    outputs=[ctx.Queue() for _ in range(n)]
    for i in range(n):slots.put(i)
    with lock('H2'),ProcessPoolExecutor(n,mp_context=ctx,initializer=setup,initargs=(slots,requests,outputs)) as pool:
        pool.submit(os.getpid).result()
        for s in SEEDS:serve(pool,requests,outputs,s)
        e.save(root/'batch.done.json',dict(n=600))
