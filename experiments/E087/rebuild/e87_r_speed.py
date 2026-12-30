"""Enable the exact camera fast path for the teacher and memoize deterministic choices."""
import sys,time,hashlib
from unittest.mock import patch
from contextlib import contextmanager
import numpy as np
import e87_r_collect as jobs
import e87_r_teacher as teacher
import e86_accel as accel
from e87_r_maps import OUT,read,write,sha,Path

@contextmanager
def optimized():
    with teacher.fast(),patch.object(accel,'CameraGimbalTracker',teacher.Camera):
        reference=accel.cls._action_candidates
        def cached(self,node):
            if not hasattr(self,'_r_memo') or len(self._r_memo)>512:
                self._r_memo={}
            key=tuple(x.tobytes() for x in (node.evaders,node.pursuers,node.active_e,
                                            node.active_p,node.velocity,node.acceleration))
            if key not in self._r_memo:
                self._r_memo[key]=reference(self,node)
            return self._r_memo[key]
        with patch.object(accel.cls,'_action_candidates',cached):
            yield

def check():
    cases=read(OUT/'schedule.json')
    for i,n in [(50,3),(9636,2),(0,4)]:
        results=[]
        for context in [teacher.fast,optimized]:
            with context():
                t=time.monotonic()
                x,s,log,arrays=teacher.play(cases[i],n)
                print(i,n,context.__name__,time.monotonic()-t,hashlib.sha256(x.tobytes()).hexdigest())
                results.append((x,s,log,arrays))
        x,s,log,a=results[0]
        y,u,log2,b=results[1]
        assert s==u and log==log2
        for key in a: np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_array_equal(x,y)
    write(OUT/'speed.json',dict(sha=sha(Path(__file__)),run=sha(OUT/'teacher.json')))
    print('exact match')

if __name__=='__main__':
    if sys.argv[1]=='check':
        check()
    else:
        assert read(OUT/'speed.json')==dict(sha=sha(Path(__file__)),run=sha(OUT/'teacher.json'))
        jobs.fast=optimized
        jobs.main(int(sys.argv[1]))
