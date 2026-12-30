"""Ablate local signals only. No switching on capture events or number of targets."""
import numpy as np
from e87_p0 import measured_edges,sim,ACCEL,SPEED,BUFFER,HZ,Request,alternatives,reserve,static_gap,pair_gap,RADIUS

def choose(arm,start,primary,speed,goal,boxes,near,menu):
    dynamic=arm in ('S6','S9')
    rank=arm in ('S7','S8','S9')
    velocity=np.linalg.norm(start[1])
    requested={'S3':.02,'S4':.05,'S5':min(.05,.01+.09*velocity**2/(2*ACCEL)),
               'S9':min(.05,.01+.09*velocity**2/(2*ACCEL))}.get(arm,BUFFER)
    margin=float(np.clip(static_gap(start[:1],boxes)-1e-7,BUFFER,requested))
    rejected=dict(static=0,vehicles=0,dynamics=0)
    def proposals():
        yield 'policy',primary
        for item in menu:yield 'search',item
        for item in alternatives(start,primary,speed,goal):yield 'avoid',item
    best=None
    for index,(label,opt) in enumerate(proposals()):
        if label=='avoid' and best is not None:break
        tr=reserve(start,opt,speed)
        if tr is None:
            rejected['dynamics']+=1
            continue
        path=tr[:,0]
        gap=static_gap(path,boxes)
        if gap<margin or np.abs(path).max()>9.:
            rejected['static']+=1
            continue
        times=np.arange(len(path))[:,None]/HZ
        dt=np.minimum(times,1.)
        closest=100.
        blocked=False
        for p,v in near:
            vel=np.linalg.norm(v)
            g=pair_gap(path,p+dt*v)
            if vel>1.e-6:
                tau=vel/ACCEL
                t=np.minimum(dt,tau)
                g=min(g,pair_gap(path,p+(t-.5*t*t/tau)*v))
                if dynamic:
                    g=min(g,pair_gap(path,p+times*v))
            if velocity<.05 and vel<.05:
                g=min(g,pair_gap(path,p-(path-path[0])))
            pad=BUFFER if not dynamic else np.clip(np.linalg.norm(p-start[0])-2*RADIUS-1e-7,BUFFER,.05)
            if g<pad:
                blocked=True
                break
            closest=min(g,closest)
        if blocked:
            rejected['vehicles']+=1
            continue
        # Preserve the original order outside the soft clearance bands.
        penalty=3.*max(0.,.06-gap)+1.5*max(0.,.08-closest)
        score=.055*index+penalty
        if best is None or score<best[0]:
            best=(score,label,tr,index)
        if not rank or (arm=='S8' and label=='policy') or label=='avoid' or best[0]<=.055*(index+1):
            break
    _,label,tr,idx=best if best is not None else (None,'reserve',None,-1)
    return tr,dict(choice=label,rejected=rejected,margin=margin,selected_index=idx)

class SafetyCar(sim.Pursuer):
    def __init__(self,*args,arm):
        super().__init__(*args)
        self.arm=arm
    def propose(self,o,detections):
        self.planner.driver.current_captured=len(o.belief.captured)
        plans,_=self.planner({self.i:o},{self.i:self.controller},None)
        plan=plans[self.i]
        req=Request(plan.endpoint,plan.duration,plan.pass_through)
        boxes=measured_edges(o) if self.arm in ('S2','S3','S4','S5','S9') else np.repeat(o.local_map.points[:,:,None],2,axis=2)
        near=sim.neighbours(detections,o.peer_messages,o.timestamp,o.belief.tracks.values())
        start=np.stack([o.pose,o.velocity,o.acceleration])
        motion,info=choose(self.arm,start,req,SPEED[self.i+2],self.planner.goal,boxes,near,sim.backups(plan,self.planner,self.controller,o))
        info.update(goal=self.planner.goal.tolist(),requested=plan.endpoint.tolist(),camera=list(o.camera_visible_ids),detections=len(detections))
        return plan,motion,info
