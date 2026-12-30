"""Experimental CUDA route sampler. Run only in an isolated single game process."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from unittest.mock import patch
import numpy as np
from e85_gpu_check import engine
import e85_data as d
from e85_fast import ev,geom,clone,coeff,optimized,trial,equal,baseline

def coefficients(p,q,kw):
    v,a=kw['start_velocity'],kw['start_acceleration']
    t=kw['duration']
    assert t==2. and kw['pass_through'] and kw['proxy'] is None
    w=(15.*(q-p)/t-7.*v-t*a)/8.
    speed=np.linalg.norm(w)
    if speed>kw['max_speed']:w*=kw['max_speed']/speed
    return coeff(p[None],q[None],t,v[None],w[None],a[None],np.zeros((1,2)))[0]

# Same CPU continuous extrema, applied to the GPU samples without resampling.
def accept(c,tracks,kw):
    _,v,a=tracks
    speed=float(np.max(np.linalg.norm(v,axis=1)))
    accel=max(float(np.max(np.linalg.norm(a,axis=1))),geom._continuous_acceleration_peak(c,2.))
    if speed+accel/(len(v)-1)>=kw['max_speed']:
        poly=c[:,1:]*np.arange(1,6)*2.**np.arange(5)
        speed=max(speed,geom._vector_polynomial_peak(poly))
    return speed<=kw['max_speed']+1.e-9 and accel<=kw['max_acceleration']+1.e-9

def builder(lib,stats,audit):
    orig=ev.EvaderHMCTS._action_candidates
    source=None
    def grouped(self,node):
        nonlocal source,src,out,bad,gpu
        if source is not self.public:
            source=self.public
            inp,y,z,gpu=engine(lib,source.boxes,32)
            src,out,bad=inp.numpy(),y.numpy(),z.numpy()
        pending=[]
        ids={}
        def collect(p,q,**kw):
            i=0 if np.shares_memory(p,node.evaders[0]) else 1
            key=i,q.tobytes()
            if key not in ids:
                ids[key]=len(pending)
                src[len(pending)]=coefficients(p,q,kw)
                pending.append((p,q,kw))
            # Keep the source enumerator's ordering. Resolve validity below.
            return dict(feasible=True,positions=None,request=ids[key])
        from copy import copy
        proxy=copy(self)
        proxy._path_safe=lambda points:True if points is None else self._path_safe(points)
        rows=clone(orig,evaluate_minco_endpoint=collect)(proxy,node)
        if not pending:return rows
        stats.append(len(pending))
        gpu(len(pending))
        saved=[]
        for j,(p,q,kw) in enumerate(pending):
            good=not bad[j] and accept(src[j],out[j],kw)
            if audit:
                ref=baseline(p,q,**kw)
                assert good==(ref['feasible'] and self._path_safe(ref['positions']))
                for k,a in enumerate(('positions','velocities','accelerations')):
                    assert ref[a].tobytes()==out[j,k].tobytes()
            # Search stores references beyond this launch; do not alias the staging buffer.
            if good:
                positions,velocities,accelerations=out[j].copy()
                saved.append(dict(positions=positions,velocities=velocities,accelerations=accelerations))
            else:saved.append(None)
        final=[]
        for items in rows:
            assert len(items)<16
            result=[]
            for move,opt,track in items:
                if track is not None and 'request' in track:
                    track=saved[track['request']]
                    if track is None:continue
                result.append((move,opt,track))
            final.append(result or [(np.zeros(2),'recover',None)])
        return final
    src=out=bad=gpu=None
    return grouped

def archive_check(lib,case,kind):
    """Reproduce a complete training example into scratch. Never touch production files."""
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from time import perf_counter
    assert kind in ('R','C','G')
    root=d.OUT/'10000'
    c=next(c for c in d.e.read(root/'extra/cases.json') if c['case']==case)
    rel=d.Path('extra/menus')/(case+'.npz')
    with ExitStack() as stack:
        scratch=d.Path(stack.enter_context(TemporaryDirectory(dir=d.os.getenv('DM_SIM_SCRATCH'))))
        if kind in ('C','G'):stack.enter_context(optimized())
        if kind=='G':
            stack.enter_context(patch.object(ev.EvaderHMCTS,'_action_candidates',builder(lib,[],False)))
        trial(c,1)
        start=perf_counter()
        d.teacher((scratch,c,False))
        elapsed=perf_counter()-start
        with np.load(root/rel) as ref,np.load(scratch/rel) as got:
            assert set(ref.files)==set(got.files)
            for field in ref.files:
                x,y=ref[field],got[field]
                assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),field
            print('archive exact',case,kind,len(ref['h'])//2,elapsed)

def run(lib,case,order):
    if order in ('R','C','G'):return archive_check(lib,case,order)
    assert sorted(order)==['C','G','R']
    c=next(c for c in d.e.read(d.OUT/'10000/extra/cases.json') if c['case']==case)
    stats=[]
    with optimized(),patch.object(ev.EvaderHMCTS,'_action_candidates',builder(lib,stats,True)):
        trial(c,1)
    print('warm audit',len(stats))
    stats.clear()
    results={}
    for kind in order:
        if kind=='R':r=trial(c,80)
        if kind=='G':
            with optimized(),patch.object(ev.EvaderHMCTS,'_action_candidates',builder(lib,stats,False)):
                r=trial(c,80)
        if kind=='C':
            with optimized():r=trial(c,80)
        print(kind,case,r[2],flush=True)
        results[kind]=r
    equal(results['R'],results['C'])
    equal(results['R'],results['G'])
    print('exact',case,len(results['R'][0]['logs']),len(stats),np.mean(stats))

if __name__=='__main__':run(*sys.argv[2:])
