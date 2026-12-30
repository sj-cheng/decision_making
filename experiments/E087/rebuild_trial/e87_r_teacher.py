"""Original local set8 rollouts with the E87 B2 disc motion and veto."""
from unittest.mock import patch
from contextlib import contextmanager
import numpy as np
from e87_r_maps import OUT, BASE, read, sha, write
import e79_comm as old
import e87_body_batch as batch
from e87_body_batch import sim
from e87_body_motion import Request, local_proposal, SPEED, BUFFER
from solvers.disc_geometry import static_gap
from solvers.e50_distributed_runtime import PeerBus, PeerMailbox, make_peer_message

MODEL=old.e.b.a.OUT/f'set_1.0_300_{old.e.b.SEED}.pt'
DIGEST=sha(MODEL)
assert DIGEST=='24eba79f89f86f237ed4bcc256c9745c97d602c343f5ceff457718b434755955'


def resolve(c):
    p=BASE/c['path']
    assert sha(p)==c['sha']
    if c['case']=='e85u10000_458_s06':
        # This one spawn misses the chord guard by 5.81 micrometres.
        d=read(p)
        b=np.array(d['map'],float)
        init=d['worlds'][0]['initial']
        poses=np.asarray(init[:8],float).reshape(4,2)
        for j,pos in enumerate(poses):
            if static_gap(pos[None],b)<BUFFER:
                delta=pos-np.clip(pos,b[:,:,0],b[:,:,1])
                v=delta[np.argmin(np.linalg.norm(delta,axis=1))]
                assert .30<np.linalg.norm(v)<.30+BUFFER
                init[2*j:2*j+2]=(pos+v/np.linalg.norm(v)*.00001).tolist()
        p=OUT/(c['case']+'.json')
        if not p.exists(): write(p,d)
        assert read(p)==d
    return dict(c,path=str(p))


class Link:
    def __init__(self,*args):
        self.bus=PeerBus()
        self.box={i:PeerMailbox(i) for i in (0,1)}
        self.sent=0

    def deliver(self,t):
        n=self.bus.deliver(t,self.box)
        assert n==2*(t%2)
        return n

    def receive(self,i,t):
        return self.box[i].valid(t)

    def advance(self,t,p,q,active,events,obs,plans,trackers,beliefs,maps,boxes,rays):
        if t%2: return
        for i,o in obs.items():
            self.bus.publish(make_peer_message(i,t//2+1,t,float(t),o.pose,o.velocity,o.heading,
                beliefs=o.belief.payload(),intent=plans[i].endpoint,ttl=4,
                captured=tuple(sorted(o.belief.captured)),
                map_delta=tuple(map(tuple,maps[i].free_space_endpoints(max_candidates=4)))))
            self.sent+=1

    def check(self,n):
        assert self.sent==2*((n+1)//2)
        return dict(packets=self.sent,period=2)


class Camera(sim.CameraGimbalTracker):
    def step(self,*args,**kwargs):
        kwargs['dt']=1.
        return super().step(*args,**kwargs)


class Teacher(sim.Pursuer):
    def __init__(self,i,case,net):
        super().__init__(i,case,net)
        net[i]=self.planner

    def propose(self,o,detections):
        self.planner.driver.current_captured=len(o.belief.captured)
        plans,_=self.planner({self.i:o},{self.i:self.controller},None)
        plan=plans[self.i]
        self.action=plan.action
        def backup():
            rows=self.controller.last_search['root']
            for j in sorted(range(len(rows)),key=lambda k:-rows[k]['value']):
                if j!=plan.candidate_id:
                    r=rows[j]
                    yield Request(np.asarray(r['endpoint']),r['duration'],r['pass_through'])
        boxes=np.repeat(o.local_map.points[:,:,None],2,axis=2)
        motion,info=local_proposal(np.stack((o.pose,o.velocity,o.acceleration)),
            Request(plan.endpoint,plan.duration,plan.pass_through),SPEED[self.i+2],plan.endpoint,boxes,
            sim.neighbours(detections,o.peer_messages,o.timestamp,o.belief.tracks.values()),backup())
        return plan,motion,info

    def executed(self,path):
        super().executed(path)
        self.previous=self.action


@contextmanager
def fast():
    with sim.enable('cpu'),patch.object(batch.lidar,'raycast_lidar',batch.fast_scan):
        yield


def play(c,cycles=80):
    ps={}
    with patch.object(sim,'RoutePlanner',lambda case,*args: old.planner(case)), \
         patch.object(sim,'CameraGimbalTracker',Camera),patch.object(sim,'Pursuer',Teacher), \
         patch.object(sim,'Experiment',Link),patch.object(sim,'actor',lambda seed:(ps,DIGEST)):
        s,logs,arrays=sim.play(resolve(c),771,cycles)
    h=np.stack([r[0] for r in old.records(ps)])
    n=s['cycles']
    assert h.shape==(2*n,4,432) and np.isfinite(h).all()
    x=h[:,-1].copy()
    assert (x[:,277]==np.arange(2*n)%2).all()
    np.testing.assert_allclose(x[:,275]*80,np.arange(2*n)//2,atol=1e-4)
    np.testing.assert_allclose(x[:,256:258]*10,arrays['history'][:-1:100,2:,0].reshape(-1,2),rtol=0,atol=3e-6)
    t=np.arange(2*n)[:,None]
    lag=np.arange(3,-1,-1)
    np.testing.assert_array_equal(h,x[t-2*lag*(t>=2*lag)])
    assert s['min_centre_distance']>=.6 and s['min_static_gap']>=BUFFER
    s.update(protocol='E87-R-set8-disc-v1')
    return x,s,logs,arrays


if __name__=='__main__':
    import time, hashlib
    rows=read(OUT/'schedule.json')
    for k,n in [(9636,2),(50,3),(50,80)]:
        start=time.time()
        with fast():
            x,s,_,a=play(rows[k],n)
        print(k,n,time.time()-start,s['events'],hashlib.sha256(x.tobytes()).hexdigest(),s['cycles'])
