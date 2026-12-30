"""Opt-in E86 search optimizations. Patch only the simulated opponent's tree."""
import math
from copy import copy
from collections import deque
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
from pathlib import Path
import numpy as np
from numba import njit
from e85_fast import ev,clone,coeff,sampled,basis
from solvers.e50_camera import segment_clear,wrap_angle,CameraGimbalTracker

@njit(cache=True,fastmath=False)
def certify(c,v,a,speed,acc):
    # For a vector polynomial f, linear interpolation error in norm is
    # <= h^2/8 * sup ||f''||. Bound jerk and snap on [0,2] by triangle inequality.
    # 0 means fall back to exact continuous extrema, +1 accepted, -1 rejected.
    vs=0.;ac=0.
    for i in range(len(v)):
        vs=max(vs,v[i,0]**2+v[i,1]**2)
        ac=max(ac,a[i,0]**2+a[i,1]**2)
    if vs>(speed+1e-7)**2 or ac>(acc+1e-7)**2:return -1
    jerk=0.;snap=0.
    for j in range(2):
        jerk+=6*abs(c[j,3])+48*abs(c[j,4])+240*abs(c[j,5])
        snap+=24*abs(c[j,4])+240*abs(c[j,5])
    err=.5/(len(v)-1)**2
    if math.sqrt(vs)+err*jerk<speed-1e-7 and math.sqrt(ac)+err*snap<acc-1e-7:
        return 1
    return 0

def decide(c,tracks,kw):
    _,v,a=tracks
    return certify(c,v,a,kw['max_speed'],kw['max_acceleration'])

def endpoint(p,q,**kw):
    if kw['duration']!=2. or kw.get('proxy') is not None or 'sample_dt' in kw:
        return ev.evaluate_minco_endpoint(p,q,**kw)
    v=kw['start_velocity'];a=kw['start_acceleration']
    if 'terminal_velocity' in kw:w=kw['terminal_velocity']
    else:
        assert kw['pass_through']
        w=(15.*(q-p)/2.-7.*v-2.*a)/8.
        speed=np.linalg.norm(w)
        if speed>kw['max_speed']:w*=kw['max_speed']/speed
    c=coeff(p[None],q[None],2.,v[None],w[None],a[None],np.zeros((1,2)))[0]
    tracks=sampled(c,basis(2.,.02))
    result=decide(c,tracks,kw)
    if not result:return ev.evaluate_minco_endpoint(p,q,**kw)
    return dict(feasible=result>0,coefficients=c,positions=tracks[0],velocities=tracks[1],accelerations=tracks[2])

def visibility(camera,pos,targets,live,active,heading,boxes):
    # During a tree edge the 20 camera ticks share all positions. Only visibility,
    # yaw, sweep direction and lock enter future tree states, never noisy reports.
    seen=np.zeros(2,bool)
    if not live:
        camera.locked[0]=None;camera.state[0]='INACTIVE'
        return seen
    valid={}
    for j in range(2):
        if not active[j]:continue
        d=targets[j]-pos
        dist=float(np.linalg.norm(d))
        bearing=wrap_angle(math.atan2(d[1],d[0])-heading)
        if dist<=camera.max_range and segment_clear(pos,targets[j],boxes):
            valid[j]=dist,bearing
    fov=camera.fov/2.+1e-9
    lock=camera.locked[0]
    if lock is not None and not active[lock]:lock=None
    for tick in range(20):
        if lock is None:
            camera.state[0]='SEARCH'
            matches=[(r,j) for j,(r,b) in valid.items() if r>1e-9 and abs(wrap_angle(b-camera.yaw[0]))<=fov]
            if matches:
                lock=min(matches)[1];camera.state[0]='TRACK'
            else:
                camera._advance_search(0,.05);continue
        if lock not in valid or abs(valid[lock][1])>camera.limit+camera.fov/2.+1e-9:
            lock=None;camera.state[0]='SEARCH';camera._advance_search(0,.05);continue
        angle=valid[lock][1]
        old=camera.yaw[0]
        camera._aim(0,angle,.05)
        if camera.yaw[0]==old or tick==19:
            seen[lock]=abs(wrap_angle(angle-camera.yaw[0]))<=fov
            break
    camera.locked[0]=lock
    return seen

def advance(self,parent,child):
    if any(type(c) is not CameraGimbalTracker or len(c.yaw)!=1 for c in parent.cameras):
        return original_advance(self,parent,child)
    child.cameras=[]
    child.headings=parent.headings.copy()
    child.visibility=np.zeros((2,2),bool)
    for i,c in enumerate(parent.cameras):
        cam=copy(c)
        for key in ('locked','state','direction','yaw'):setattr(cam,key,getattr(c,key).copy())
        child.cameras.append(cam)
        d=child.pursuers[i]-parent.pursuers[i]
        if np.linalg.norm(d)>1e-6:child.headings[i]=math.atan2(d[1],d[0])
        child.visibility[i]=visibility(cam,child.pursuers[i],child.evaders,child.active_p[i],
                                        child.active_e,child.headings[i],self.public.boxes)

cls=ev.EvaderHMCTS
original_advance=cls._advance_camera
original_candidates=cls._action_candidates
original_cruise=cls.cruise_track

@contextmanager
def enable(mode='cpu',audit=False):
    assert mode in ('cpu','gpu')
    with ExitStack() as ctx:
        if mode=='gpu':
            import e85_gpu_play as gpu
            exact=gpu.accept
            def accept(c,tracks,kw):
                flag=decide(c,tracks,kw)
                return flag>0 if flag else exact(c,tracks,kw)
            ctx.enter_context(patch.object(gpu,'accept',accept))
            candidates=gpu.builder(str(Path(__file__).with_name('e86_probe_sample.so')),deque(maxlen=1),False)
        else:
            candidates=clone(original_candidates,evaluate_minco_endpoint=endpoint)
        cruise=clone(original_cruise,evaluate_minco_endpoint=endpoint)
        ctx.enter_context(patch.object(cls,'cruise_track',cruise))
        counts=[0,0]
        def checked(self,node):
            got=candidates(self,node)
            with patch.object(cls,'cruise_track',original_cruise):
                ref=original_candidates(self,node)
            for g,h in zip(got,ref,strict=True):
                for (a,b,c),(x,y,z) in zip(g,h,strict=True):
                    assert np.array_equal(a,x) and b==y and (c is None)==(z is None)
                    if c is not None:
                        for k in ('positions','velocities','accelerations')+(('coefficients',) if b=='cruise' else ()):
                            assert c[k].tobytes()==z[k].tobytes(),k
            counts[0]+=1
            return got
        def check_camera(self,parent,child):
            other=copy(child)
            original_advance(self,parent,other)
            advance(self,parent,child)
            for k in ('headings','visibility'):assert np.array_equal(getattr(child,k),getattr(other,k)),k
            for a,b in zip(child.cameras,other.cameras,strict=True):
                for k in ('locked','state','yaw','direction'):assert np.array_equal(getattr(a,k),getattr(b,k)),k
            counts[1]+=1
        ctx.enter_context(patch.object(cls,'_action_candidates',checked if audit else candidates))
        ctx.enter_context(patch.object(cls,'_advance_camera',check_camera if audit else advance))
        yield counts
