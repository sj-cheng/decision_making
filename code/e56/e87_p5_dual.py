"""Overlap the two local NTE searches with the independent evader search.
No change to the search budget, data order, rewards or optimizer.
"""
import contextlib,inspect,multiprocessing as mp,os,time,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import e87_p4_train as p4
from e87_p4_train import r,torch
from e87_p1.api import local_view
from concurrent.futures import ProcessPoolExecutor,as_completed
from e87_p5_bench import root
ctx=mp.get_context('fork')
sim=r.sim
def worker(child,parent,policies):
    parent.close()
    try:
        while True:
            row=child.recv()
            if row is None:break
            i,view=row
            cmd=policies[i].propose(view)
            child.send((cmd,policies[i].buf[-1]))
    except EOFError:pass
    finally:child.close()

def overlap():
    src=inspect.getsource(sim.play)
    a=src.index('            plans[i], proposals[i+2]')
    b=src.index('        for i, (motion, details)',a)
    c=src.index('        accepted, vetoed',b)
    # Send a copy of each local observation before asking the evader. Join
    # both results before the original common executor and simulator veto.
    launch="""            send_view(i,observations[i],sensed_cars(i+2,poses,boxes))
"""
    join='        for i, car in enumerate(cars):\n'
    ns=dict(vars(sim),send_view=send_view)
    exec(compile(src[:a]+launch+src[b:c]+join+src[a:b]+src[c:],'<overlapped_play>','exec'),ns)
    return ns['play']
def send_view(i,obs,det):
    conn.send((i,local_view(obs,det)))
_play=overlap()
def play(*args,**kwargs):
    ns=_play.__wrapped__.__globals__
    ns.update(vars(sim))
    ns["send_view"]=send_view
    return _play(*args,**kwargs)
def decision(self,view):
    assert view.time==len(self.buf)
    if not conn.poll(30):raise TimeoutError('NTE peer stalled')
    cmd,x=conn.recv()
    self.buf.append(x)
    return cmd
@contextlib.contextmanager
def fast():
    global conn
    with p4.speed.fast():
        conn,other=ctx.Pipe()
        # Start after the speed context has installed the same geometry code.
        proc=ctx.Process(target=worker,args=(other,conn,policies),daemon=True)
        proc.start()
        other.close()
        try:
            with patch.object(sim,'play',play),patch.object(p4.Tree,'propose',decision):
                yield
        finally:
            if proc.is_alive():
                try:conn.send(None)
                except OSError:pass
            conn.close()
            proc.join(2)
            if proc.is_alive():
                proc.terminate()
                proc.join()
def policy(a,n,s,e):
    p=p4.policy('A5F',n,s,e)
    policies.append(p)
    return p
def config(seed):
    global policies
    policies=[]
    r.Policy=policy
    r.SEED=seed
    r.ARM='A5'
    r.fast=fast
    if not hasattr(r,'ACTOR'):r.ACTOR=r.networks('A5')[0].eval()
def check(task):
    seed,j=task
    config(seed)
    folder=root/str(seed)
    ck=folder/'policy_00098.pt'
    meta=r.read(folder/'ready/00098.json')
    filename=f'00098_{j:02}.npz'
    start=time.monotonic()
    with np.load(folder/'data'/filename) as ref,tempfile.TemporaryDirectory(dir='/dev/shm') as d:
        idx=int(ref['idx'])
        r.WORK=Path(d)
        (r.WORK/'data').mkdir()
        (r.WORK/ck.name).symlink_to(ck)
        length,_=r.sample((98,j,idx,worlds[idx],meta['epsilon'],meta['hash']))
        with np.load(r.WORK/'data'/filename) as out:
            diff=[k for k in ref if not np.array_equal(ref[k],out[k])]
    return task,length,round(time.monotonic()-start,3),diff
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    worlds=r.read(r.PREV/'schedule.json')
    with ProcessPoolExecutor(24,mp_context=ctx) as pool:
        tasks=[(s,j) for s in (772,773) for j in range(12)]
        for f in as_completed([pool.submit(check,t) for t in tasks]):print(f.result(),flush=True)
