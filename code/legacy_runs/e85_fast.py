"""CPU fast path for E85 evader search. No relaxed floating-point arithmetic."""
from contextlib import contextmanager
from functools import lru_cache
from types import FunctionType
from unittest.mock import patch
import time,sys
from solvers import e53_evader_hmcts as ev
from solvers import e50_distributed_geometry as geom
import numpy as np
from numba import njit

@njit(cache=True,fastmath=False)
def safe(p,boxes):
    for i in range(len(p)):
        if abs(p[i,0])>9. or abs(p[i,1])>9.:return False
    counter=np.zeros(1,np.int64)
    for i in range(1,len(p)):
        if not ev.clear(p[i-1],p[i],boxes,counter):return False
    return True

@lru_cache(8)
def basis(duration,dt):
    t=np.linspace(0.,duration,max(2,int(np.ceil(duration/dt))+1))[:,None]
    return np.stack([np.hstack([t**k for k in range(6)]),
                     np.hstack([k*t**(k-1) for k in range(1,6)]+[0*t]),
                     np.hstack([k*(k-1)*t**(k-2) for k in range(2,6)]+[0*t,0*t])])

@njit(cache=True,fastmath=False)
def sampled(c,b):
    out=np.empty((3,b.shape[1],2))
    for i in range(3):
        for j in range(b.shape[1]):
            for a in range(2):
                v=0.
                for k in range(6-i):v+=b[i,j,k]*c[a,k+i]
                out[i,j,a]=v
    return out

def sample(c,duration,dt):
    if c.shape!=(2,6):return geom.sample_quintic(c,duration,dt)
    if not np.isfinite(c).all():raise ValueError('non-finite coefficients')
    return tuple(sampled(c,basis(duration,dt)))

@njit(cache=True,fastmath=False)
def coeff2(p,q,t,v,w,a,b):
    c=np.empty((1,2,6))
    for i in range(2):
        start=p[0,i]
        u=v[0,i]
        acc=a[0,i]
        c[0,i,0]=start
        c[0,i,1]=u
        c[0,i,2]=acc/2.
        dp=q[0,i]-(start+u*t+.5*acc*t*t)
        dv=w[0,i]-(u+acc*t)
        da=b[0,i]-acc
        c[0,i,3]=10*dp/t**3-4*dv/t**2+.5*da/t
        c[0,i,4]=-15*dp/t**4+7*dv/t**3-da/t**2
        c[0,i,5]=6*dp/t**5-3*dv/t**4+.5*da/t**3
    return c

def coeff(p,q,t,v,w,a,b):
    if t==2. and p.shape==(1,2):return coeff2(p,q,t,v,w,a,b)
    return geom.quintic_coefficients(p,q,t,v,w,a,b)

def clone(fn,**kw):
    return FunctionType(fn.__code__,dict(fn.__globals__,**kw),fn.__name__,fn.__defaults__,fn.__closure__)

# Only the evader calls the specialized sampler. Retain NumPy continuous extrema.
baseline=ev.evaluate_minco_endpoint
compiled=clone(baseline,sample_quintic=sample,quintic_coefficients=coeff)
compiled.__kwdefaults__=baseline.__kwdefaults__
original_safe=ev.EvaderHMCTS._path_safe

@contextmanager
def optimized(audit=False,record=None):
    cache={}
    counts=[0,0,0]
    def evaluate(p,q,**kw):
        key=(p.tobytes(),q.tobytes(),tuple((k,v.tobytes() if isinstance(v,np.ndarray) else v) for k,v in kw.items()))
        counts[0]+=1
        if key not in cache:
            if len(cache)>=1024:cache.clear()
            cache[key]=compiled(p,q,**kw)
        else:counts[1]+=1
        track=cache[key]
        if audit:
            ref=baseline(p,q,**kw)
            for k,value in ref.items():
                assert np.asarray(value).tobytes()==np.asarray(track[k]).tobytes(),k
        if record is not None and len(record)<4096:
            record.append(track['coefficients'].copy())
        return track
    def path(self,points):
        counts[2]+=1
        value=safe(points,self.public.boxes)
        if audit:assert value==original_safe(self,points)
        return value
    with patch.object(ev,'evaluate_minco_endpoint',evaluate),patch.object(ev.EvaderHMCTS,'_path_safe',path):
        yield counts

_active=None

def enable():
    """Opt in before forking workers. Keep one bounded, private cache per process."""
    global _active
    if _active is not None:return
    from types import SimpleNamespace
    import os
    # Warm JIT once and check the exact operations on this host before dispatch.
    with optimized(audit=True):
        p=np.array([.125,.5])
        v=np.array([.4,-.13])
        boxes=np.array([[[.32,.38],[.2,.6]]])
        world=SimpleNamespace(public=SimpleNamespace(boxes=boxes))
        for cruise in (False,True):
            kw=dict(terminal_velocity=v) if cruise else dict(pass_through=True,proxy=None)
            track=ev.evaluate_minco_endpoint(p,np.array([1.,.1]),duration=2.,start_velocity=v,
                start_acceleration=-v,max_speed=1.5,max_acceleration=1.5,
                continuous_speed=True,continuous_acceleration=True,**kw)
            ev.EvaderHMCTS._path_safe(world,track['positions'])
    _active=optimized()
    _active.__enter__()
    print(time.ctime(),'E85 fast CPU enabled, exact warmup passed',os.getpid(),flush=True)

def trial(c,n):
    import e85_data as d
    start=time.perf_counter(),time.process_time()
    ps={i:d.m.planner(c) for i in (0,1)}
    tr=d.m.run(c,2,ps,n)
    times=time.perf_counter()-start[0],time.process_time()-start[1]
    return tr,d.m.records(ps),times

def equal(a,b):
    u,x,_=a
    v,y,_=b
    assert u['captures']==v['captures'] and len(x)==len(y)
    for left,right in zip(x,y):
        for i,j in zip(left,right):
            assert np.array_equal(i,j)
    for r,s in zip(u['logs'],v['logs'],strict=True):
        for k in ('targets','pursuers','captures','plans','pursuer_collision','peer_ages'):assert r[k]==s[k]
        for field in ('minco','evader_minco'):
            assert r[field].keys()==s[field].keys()
            for i,z in r[field].items():
                for k in (('executed_positions',) if field=='minco' else ('positions','velocities','accelerations')):
                    assert np.array_equal(z[k],s[field][i][k]),(field,i,k)

def check(case,reverse):
    import e85_data as d
    rows=d.e.read(d.OUT/'10000/extra/cases.json')
    c=next(c for c in rows if c['case']==case)
    with optimized() as _:
        trial(c,1)
    print(time.ctime(),'warm',case)
    for use in (reverse,not reverse):
        if use:
            with optimized() as counts:b=trial(c,80)
            print('fast',b[-1],counts)
        else:
            a=trial(c,80)
            print('base',a[-1])
    equal(a,b)
    print('exact',case,len(a[0]['logs']),a[2][0]/b[2][0],a[2][1]/b[2][1])

if __name__=='__main__':check(sys.argv[1],bool(int(sys.argv[2])))
