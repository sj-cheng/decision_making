"""Deterministic set8 episodes. Independent jobs assigned by the main host."""
import sys,time,tempfile,traceback,os,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import deque,Counter
import multiprocessing as mp
import numpy as np
import torch
from e87_r_maps import OUT,HOST,sha,write,read
from e87_r_teacher import play,fast,DIGEST
from e87_body_replay import load_run

DATA=OUT/'data'
SRC=Path(__file__).parent
CODE=['e87_r_teacher.py','e87_r_collect.py','e87_r_maps.py','e87_body.py','e87_body_batch.py',
      'e87_body_replay.py','e87_body_motion.py','../solvers/disc_geometry.py','e86_accel.py',
      'e87_link.py','e87_base.py','e79_comm.py','e76_networks.py','e68_belief.py','e74b_transfer.py']
def manifest():
    return dict(teacher=DIGEST,schedule=sha(OUT/'schedule.json'),files={f:sha(SRC/f) for f in CODE},
                communication_hz=5,sensing_hz=10,decision_hz=1,adjusted=sha(OUT/'e85u10000_458_s06.json'))

def collect(i):
    start=time.monotonic()
    c=CASES[i]
    dest=DATA/f'{i:05}.npz'
    if dest.exists():
        with np.load(dest) as a:
            s=json.loads(str(a['meta']))
            assert s['host']==HOST and s['case']==c['case'] and s['run']==STAMP
            assert hashlib.sha256(a['x'].tobytes()).hexdigest()==s['features']
    else:
        x,s,logs,arrays=play(c)
        assert s['cycles']==80 or len(s['events'])==2
        assert x.dtype==np.float32 and s['checkpoint_sha256']==DIGEST
        s.update(host=HOST,index=i,run=STAMP,features=hashlib.sha256(x.tobytes()).hexdigest())
        with tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
            p=Path(temp)
            np.savez(p/'motion.npz',**arrays)
            write(p/'run.json',dict(summary=s,logs=logs))
            load_run(p)
        s.update(seconds=round(time.monotonic()-start,3))
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f,x=x,meta=json.dumps(s,allow_nan=False))
        tmp.replace(dest)
    return len(s['events'])==2,s['cycles']


def main(workers):
    global CASES,STAMP
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg=manifest()
    p=OUT/'teacher.json'
    if p.exists(): assert read(p)==cfg
    else: write(p,cfg)
    STAMP=sha(p)
    CASES=read(OUT/'schedule.json')
    DATA.mkdir(exist_ok=True)
    status=OUT/f'{HOST}.json'
    queue=OUT/f'{HOST}_queue.json'
    started=time.time()
    assigned=[]
    ready=deque()
    pending={}
    attempts=Counter()
    done=cycles=wins=0
    failed=[]
    final=False
    def progress():
        write(status,dict(host=HOST,workers=workers,started=started,time=time.time(),run=STAMP,
              assigned=len(assigned),completed=done,cycles=cycles,wins=wins,failed=failed,
              complete=final and done==len(assigned) and not failed))
    progress()
    with fast():
        play(CASES[50],2)
        with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
            while True:
                if len(ready)<workers and not final and queue.exists():
                    plan=read(queue)
                    assert plan['run']==STAMP and plan['ids'][:len(assigned)]==assigned
                    ready.extend(plan['ids'][len(assigned):])
                    assigned=plan['ids']
                    final=plan['final']
                while ready and len(pending)<workers+6:
                    i=ready.popleft()
                    pending[pool.submit(collect,i)]=i
                if not pending:
                    if final: break
                    time.sleep(3)
                    continue
                for f in wait(pending,timeout=10,return_when=FIRST_COMPLETED)[0]:
                    i=pending.pop(f)
                    try:
                        win,n=f.result()
                        wins+=win
                        cycles+=n
                        done+=1
                    except Exception:
                        traceback.print_exc()
                        attempts[i]+=1
                        if attempts[i]<2: ready.appendleft(i)
                        else: failed.append(i)
                        if len(failed)>3:
                            progress()
                            raise
                progress()
    progress()
    assert not failed and done==len(assigned)
if __name__=='__main__':
    main(int(sys.argv[1]))
