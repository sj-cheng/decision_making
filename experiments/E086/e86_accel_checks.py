"""Standalone correctness checks, run from code/legacy_runs with E85_FAST_CPU=1."""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e86_data  # sets up simulator imports and fast CPU path
from e86_accel import CameraGimbalTracker,visibility,endpoint,ev
def check():
    rng=np.random.default_rng(86)
    for i in range(1000):
        active=rng.random(2)>.1
        pos=rng.uniform(-8,8,2)
        targets=rng.uniform(-8,8,(2,2))
        heading=rng.uniform(-np.pi,np.pi)
        boxes=np.sort(rng.uniform(-8,8,(3,2,2)),axis=2)
        ref=CameraGimbalTracker(1,seed=i)
        ref.yaw[0]=rng.uniform(-ref.limit,ref.limit)
        ref.direction[0]=rng.choice([-1.,1.])
        if i%3:
            ref.locked[0]=i%2
            ref.state[0]='TRACK'
        from copy import deepcopy
        other=deepcopy(ref)
        actual=visibility(other,pos,targets,i%7!=0,active,heading,boxes)
        expected=ref.step([pos],targets,[i%7!=0],active,[heading],boxes).visible[0]
        np.testing.assert_array_equal(expected,actual)
        for key in ('yaw','state','locked','direction'):
            np.testing.assert_array_equal(getattr(ref,key),getattr(other,key))
    print('1000 camera state transitions exact')
    for i in range(3000):
        p=rng.uniform(-9,9,2)
        q=p+rng.uniform(-2,2,2)
        v,a=rng.uniform(-1.3,1.3,(2,2))
        kw=dict(duration=2.,start_velocity=v,start_acceleration=a,max_speed=1.5,max_acceleration=1.5,
                continuous_speed=True,continuous_acceleration=True)
        if i%2:kw['terminal_velocity']=rng.uniform(-1,1,2)
        else:kw['pass_through']=True
        expected=ev.evaluate_minco_endpoint(p,q,**kw)
        actual=endpoint(p,q,**kw)
        assert expected['feasible']==actual['feasible']
        for key in ('positions','velocities','accelerations','coefficients'):
            assert actual[key].tobytes()==expected[key].tobytes()
    print('3000 continuous constraint decisions and sampled trajectories exact')
if __name__=='__main__':check()
