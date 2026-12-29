"""Opt-in, per-rollout memoization for E87. The learner and the search budget stay fixed."""
import contextlib, os, time, sys, tempfile, shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import e87_ext_roll as roll
import e86_accel as acc
import e85_fast
import e87_body_batch as batch
from numba import njit

original_fast=roll.fast
original_lidar=roll.sim.lidar_target_visibility
original_endpoint=acc.endpoint
angles=np.arange(256)*(2*np.pi/256)
dirs=np.column_stack((np.cos(angles),np.sin(angles)))

@njit(cache=True,fastmath=False)
def first_return(sensor,targets,obstacle,rays,radius,limit):
    visible=np.zeros(len(targets),np.bool_)
    roots=np.empty(len(targets))
    for k,d in enumerate(rays):
        best=np.inf
        for j,t in enumerate(targets):
            x=t[0]-sensor[0]
            y=t[1]-sensor[1]
            along=x*d[0]+y*d[1]
            perp2=x*x+y*y-along*along
            # Use the original BLAS dot product in ambiguous boundary cases.
            if abs(along+radius)<1e-9 or abs(perp2-radius**2)<1e-9:
                return visible,True
            roots[j]=np.inf
            if along>=-radius and perp2<=radius**2:
                root=max(0.,along-np.sqrt(max(0.,radius**2-perp2)))
                if abs(root-limit-1e-9)<1e-8 or abs(root-obstacle[k]-1e-6)<1e-8:
                    return visible,True
                if root<=limit+1e-9:
                    roots[j]=root
                    best=min(root,best)
        if np.isfinite(best):
            for j,root in enumerate(roots):
                if abs(root-best-1e-6)<1e-8:
                    return visible,True
                if root<=best+1e-6 and root<=obstacle[k]+1e-6:
                    visible[j]=True
    return visible,False

def lidar(sensors,targets,boxes,*,num_rays,target_radius,max_range):
    assert sensors.shape==(1,2) and targets.shape==(3,2) and num_rays==256
    assert np.isfinite(sensors).all() and np.isfinite(targets).all() and np.isfinite(boxes).all()
    obstacle=batch.distances(sensors[0],boxes,dirs,np.inf)
    seen,ambiguous=first_return(sensors[0],targets,obstacle,dirs,target_radius,max_range)
    if ambiguous:
        return original_lidar(sensors,targets,boxes,num_rays=num_rays,target_radius=target_radius,max_range=max_range)
    return seen[None]

def pairs(self,node):
    # First occurrence of each rounded joint action is the product of the two
    # ordered sets of first occurrences. Keep the shuffle and its RNG intact.
    def unique(entries):
        keep={}
        for a in entries:
            keep.setdefault(tuple(np.round(a[0],5)),a)
        return list(keep.values())
    left,right=map(unique,self._action_candidates(node))
    rows=[(np.array([a[0],b[0]]),(a[1],b[1]),a[2],b[2]) for a in left for b in right]
    self._rng.shuffle(rows)
    return rows[:64]

@contextlib.contextmanager
def fast():
    cache={}
    def endpoint(p,q,**kw):
        w=kw.get('terminal_velocity')
        key=(p.tobytes(),q.tobytes(),kw['start_velocity'].tobytes(),kw['start_acceleration'].tobytes(),
             None if w is None else w.tobytes(),kw['max_speed'],kw['max_acceleration'],kw['duration'])
        if key not in cache:
            if len(cache)>=2048:cache.clear()
            cache[key]=original_endpoint(p,q,**kw)
        return cache[key]
    with patch.object(acc,'endpoint',endpoint),patch.object(acc.ev,'evaluate_minco_endpoint',e85_fast.compiled), \
            patch.object(roll.sim,'lidar_target_visibility',lidar),patch.object(acc.cls,'_candidates',pairs),original_fast():
        yield

def verify(job):
    arm,b,j,src=job
    started=time.monotonic()
    meta=roll.read(src/'ready'/f'{b:05}.json')
    stem=f'{b:05}_{j:02}.npz'
    with np.load(src/'data'/stem) as ref:
        idx=int(ref['idx'])
        roll.ARM,roll.SEED=arm,771
        roll.ACTOR=roll.networks(arm)[0].eval()
        with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
            roll.WORK=Path(tmp)
            (roll.WORK/'data').mkdir()
            w=f'policy_{b:05}.pt'
            (roll.WORK/w).symlink_to(src/w)
            with patch.object(roll,'fast',fast):
                roll.sample((b,j,idx,worlds[idx],meta['epsilon'],meta['hash']))
            with np.load(roll.WORK/'data'/stem) as test:
                for k in ref.files:
                    assert np.array_equal(test[k],ref[k]),(arm,b,j,k)
    return arm,b,j,round(time.monotonic()-started,2)

if __name__=='__main__':
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor,as_completed
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    worlds=roll.read(roll.PREV/'schedule.json')
    jobs=[]
    for spec in sys.argv[2:]:
        a,b,n=spec.split(':')
        src=roll.ROOT/a/'771'
        if not (src/'data'/f'{int(b):05}_00.npz').exists():
            src=next((roll.ROOT/'assist'/a).glob('run-*/'+a+'/771'))
        jobs.extend((a,int(b),j,src) for j in range(int(n)))
    with ProcessPoolExecutor(int(sys.argv[1]),mp_context=mp.get_context('fork')) as pool:
        for f in as_completed([pool.submit(verify,j) for j in jobs]):
            print(time.ctime(),'exact replay',f.result())
