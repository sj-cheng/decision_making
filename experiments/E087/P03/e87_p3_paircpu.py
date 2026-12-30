"""Use a second CPU per E87 game for independent evader candidate lists."""
from pathlib import Path
import os, contextlib, multiprocessing as mp, sys, time
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

# Older modules still read their source lists relative to the runtime directory.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

import e87_p3_speed as speed
from e87_p3_speed import acc, roll, torch

base=speed.fast
ctx=mp.get_context('fork')

# Shared memory holds only the current node. Consumers copy it before
# releasing the other process to work on the next node.
labels=(*acc.ev.OPTIONS,'cruise')
def put(out,entries):
    for row,(delta,option,track) in zip(out,entries,strict=False):
        row[:2]=delta
        row[2]=labels.index(option)
        row[3]=track is not None
        if track is not None:
            row[4:16]=track['coefficients'].ravel()
            row[16:218]=track['positions'].ravel()
            row[218:420]=track['velocities'].ravel()
            row[420:]=track['accelerations'].ravel()
    assert 0<len(entries)<=len(out)
    return bytes([len(entries)])

def get(out,n):
    items=[]
    for row in out[:n].copy():
        track=None
        if row[3]:
            track=dict(feasible=True,coefficients=row[4:16].reshape(2,6),
                       positions=row[16:218].reshape(101,2),velocities=row[218:420].reshape(101,2),
                       accelerations=row[420:].reshape(101,2))
        items.append((row[:2],labels[int(row[2])],track))
    return items

def compute_right(link,parent,ref,model,data,out):
    parent.close()
    node=SimpleNamespace(evaders=data[0],pursuers=data[1],velocity=data[2],acceleration=data[3],
                         active_p=np.ones(2,bool),active_e=np.array([False,True]))
    try:
        while link.recv_bytes():
            node.active_p[:]=data[4,0]
            link.send_bytes(put(out,ref(model,node)[1]))
    except (EOFError,BrokenPipeError):
        pass
    finally:
        link.close()

@contextlib.contextmanager
def parallel():
    with base():
        ref=acc.cls._action_candidates
        buf=ctx.RawArray('d',20)
        data=np.frombuffer(buf).reshape(5,2,2)
        output=ctx.RawArray('d',16*622)
        out=np.frombuffer(output).reshape(16,622)
        parent,child=ctx.Pipe()
        worker=None
        owner=None
        left=SimpleNamespace(active_e=np.array([True,False]))
        def both(model,node):
            nonlocal worker, owner
            if not node.active_e.all():
                return ref(model,node)
            if worker is None:
                # Warm up numba before the first fork.
                first=ref(model,node)
                owner=model
                worker=ctx.Process(target=compute_right,args=(child,parent,ref,model,data,out),daemon=True)
                worker.start()
                child.close()
                return first
            if model is not owner or not worker.is_alive():
                return ref(model,node)
            left.evaders,left.pursuers,left.velocity,left.acceleration,left.active_p=(
                node.evaders,node.pursuers,node.velocity,node.acceleration,node.active_p)
            data[0]=node.evaders
            data[1]=node.pursuers
            data[2]=node.velocity
            data[3]=node.acceleration
            data[4,0]=node.active_p
            try:
                parent.send_bytes(b'x')
                one=ref(model,left)[0]
                if not parent.poll(5):
                    worker.terminate()
                    worker.join()
                    return ref(model,node)
                return [one,get(out,parent.recv_bytes()[0])]
            except (EOFError,BrokenPipeError,ConnectionError):
                return ref(model,node)
        try:
            with patch.object(acc.cls,'_action_candidates',both):
                yield
        finally:
            parent.close()
            child.close()
            if worker is not None:
                worker.join(timeout=2)
                if worker.is_alive():
                    worker.terminate()
                    worker.join()

def replay(job):
    mode,arm,b,j,src=job
    with patch.object(speed,'fast',parallel if mode=='pair' else base):
        return mode,speed.verify((arm,b,j,src))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    speed.worlds=roll.read(roll.PREV/'schedule.json')
    arm,b=sys.argv[1],int(sys.argv[2])
    src,=[p.parent.parent for p in (roll.ROOT/'assist'/arm).glob(f'run-*/{arm}/771/data/{b:05}_00.npz')]
    jobs=[(mode,arm,b,j,src) for j in range(8) for mode in ('pair','base')]
    with ProcessPoolExecutor(len(jobs),mp_context=ctx) as pool:
        for f in as_completed([pool.submit(replay,j) for j in jobs]):
            print(time.ctime(),f.result(),flush=True)
