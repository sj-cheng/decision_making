"""E87 centralized training expert. Select a pair of safe reservations before the opponent plans."""
from functools import partial
from itertools import product
from unittest.mock import patch

import numpy as np
from scipy.sparse.csgraph import floyd_warshall

from e87_follow import P0Car, sim
from e87_body_motion import HZ, SPEED, ACCEL, BUFFER, Request, reserve, hold, remainder
from solvers.disc_geometry import RADIUS, pair_gap, static_clear, static_gap
from solvers.e50_distributed_geometry import reachable_waypoint
from e49_rules import segment_interval


def unit(v):
    return v/max(float(np.linalg.norm(v)),1e-8)


class Routes:
    """Visibility graph around inflated corners, only for the privileged teacher."""
    def __init__(self,boxes):
        self.boxes=boxes
        corners=[]
        for box in boxes:
            for side in product((0,1),repeat=2):
                p=box[np.arange(2),side]+(2*np.array(side)-1)*.38
                if max(abs(p))<=9 and static_clear(p[None],boxes,.04):
                    corners.append(p)
        self.nodes=np.array(corners).reshape(-1,2)
        graph=np.zeros((len(corners),len(corners)))
        for i,p in enumerate(corners):
            for j,q in enumerate(corners[:i]):
                if static_clear(np.array([p,q]),boxes,.035):
                    graph[i,j]=graph[j,i]=np.linalg.norm(p-q)
        self.paths=floyd_warshall(graph,directed=False) if corners else graph

    def connections(self,p):
        distance=np.linalg.norm(self.nodes-p,axis=1)
        route=np.full(len(distance),np.inf)
        for i in np.argsort(distance):
            if static_clear(np.array([p,self.nodes[i]]),self.boxes,BUFFER):
                route[i]=distance[i]
                if np.count_nonzero(np.isfinite(route))==6:
                    break
        return route

    def waypoint(self,p,target):
        if not len(self.nodes) or static_clear(np.array([p,target]),self.boxes,.015):
            return target,float(np.linalg.norm(target-p))
        a,b=self.connections(p),self.connections(target)
        cost=a[:,None]+self.paths+b[None,:]
        if not np.isfinite(cost).any():
            return target,float(np.linalg.norm(target-p))
        i,j=np.unravel_index(cost.argmin(),cost.shape)
        q=self.nodes[i]
        if a[i]<.22:
            nxt=np.linalg.norm(self.nodes-q,axis=1)+self.paths[:,j]
            for k in np.argsort(nxt):
                if k!=i and static_clear(np.array([p,self.nodes[k]]),self.boxes,BUFFER):
                    q=self.nodes[k]
                    break
        return q,float(cost[i,j])


def project(start,goal):
    p,v,_=start
    return Request(reachable_waypoint(p,goal,v,2.,SPEED[2],ACCEL),through=True)


def ranking(left,right,predicted,active,boxes):
    """Progress toward two assigned targets or a press and flank on the last one."""
    def values(items):
        return np.array([row[2] for row in items]),np.array([row[3] for row in items])
    a,x=values(left)
    b,y=values(right)
    if len(active)==2:
        score=np.minimum(a[:,0,None]+b[None,:,1],a[:,1,None]+b[None,:,0])
    else:
        target=predicted[active[0]]
        dirs=lambda z:(z-target)/np.maximum(.1,np.linalg.norm(z-target,axis=1))[:,None]
        alignment=dirs(x)@dirs(y).T
        score=.52*(a[:,0,None]+b[None,:,0])+.48*np.minimum(a[:,0,None],b[None,:,0])
        score+=.42*alignment
    score+=np.array([r[4] for r in left])[:,None]+np.array([r[4] for r in right])[None,:]
    return score


def choose_pair(left,right,score):
    gap0=np.linalg.norm(left[0][0][0,0]-right[0][0][0,0])-.60
    pad=max(BUFFER,min(.05,gap0-1e-7))
    # If every soft-margin option fails, keep the original hard clearance.
    feasible=[]
    for flat in np.argsort(score.ravel(),kind='stable'):
        i,j=divmod(int(flat),len(right))
        gap=pair_gap(left[i][0][:,0],right[j][0][:,0])
        if gap>=pad:
            return i,j,gap
        if gap>=BUFFER:
            feasible.append((i,j,gap))
    if not feasible:
        raise RuntimeError('previous joint brake disappeared')
    return feasible[0]


class Car(P0Car):
    def __init__(self,i,case,net,*,expert):
        super().__init__(i,case,net,arm='safe05')
        self.expert=expert

    def propose(self,obs,detections):
        plan,local,info=super().propose(obs,detections)
        assert len(self.expert.rows)==2*obs.cycle+self.i
        self.expert.rows.append(self.planner.memory[self.i].sequence(obs.cycle).copy())
        extras=list(sim.backups(plan,self.planner,self.controller,obs))[:4]
        self.expert.local[self.i]=(local,info,extras)
        return plan,local,info


class Expert:
    def __init__(self):
        self.rows=[]
        self.local={}
        self.graph=None
        self.previous=None
        self.pending=None
        self.opponent=sim.propose_evaders
        self.guard=sim.simulator_veto

    def menu(self,i,start,active,predicted,boxes):
        p,v,_=start[i+2]
        local,info,extra=self.local[i]
        old=self.previous[i+2]
        candidates=[]
        if local is not None:
            candidates.append(('local',local))
        paths=[self.graph.waypoint(p,predicted[j]) for j in active]
        requests=[('menu',req) for req in extra]
        for idx,j in enumerate(active):
            waypoint,d=paths[idx]
            requests.append(('route',project(start[i+2],waypoint)))
            if d<2.7:
                requests.append(('approach',project(start[i+2],start[j,0]+.4*start[j,1])))
            if len(active)==1 and d>1.6:
                forward=unit(start[j,1]) if np.linalg.norm(start[j,1])>.20 else unit(predicted[j]-p)
                perp=np.array([-forward[1],forward[0]])
                for sign in (-1.,1.):
                    side=predicted[j]+forward*.65+perp*sign*1.15
                    requests.append(('flank',project(start[i+2],np.clip(side,-9.,9.))))
        for tag,req in requests:
            track=reserve(start[i+2],req,SPEED[i+2])
            if track is not None:
                candidates.append((tag,track))
        candidates.append(('brake',old))
        pad=max(BUFFER,min(.05,static_gap(p[None],boxes)-1e-7))
        result=[]
        for tag,t in candidates:
            path=t[:,0]
            brake=tag=='brake'
            if not brake and (np.abs(path).max()>9. or not static_clear(path,boxes,pad)):
                continue
            risk=0.
            for j in (0,1):
                if j not in active:
                    gap=pair_gap(path,self.previous[j][:,0])
                    if gap<BUFFER:
                        risk=np.inf
                    continue
                dt=np.minimum(np.arange(len(path))[:,None]/HZ,1.)
                forecast=start[j,0]+dt*start[j,1]
                gap=pair_gap(path,forecast)
                if gap<BUFFER and not brake:
                    risk=np.inf
                risk+=max(0.,.055-gap)*3.
            if not np.isfinite(risk):
                continue
            q=path[HZ]
            costs=[]
            for j,(goal,d) in zip(active,paths):
                progress=np.linalg.norm(p-goal)-np.linalg.norm(q-goal)
                heading=unit(goal-q)@t[HZ,1]
                distance=np.linalg.norm(q-predicted[j])
                hit=(.61<=distance<.995 and not any(
                     segment_interval(q,predicted[j],box) is not None for box in boxes))
                costs.append(d-progress-.32*heading-1.1*hit)
            penalty=risk+.11*(tag!='local')+.20*brake
            result.append((t,tag,costs,q,penalty))
        assert result and result[-1][1]=='brake'
        return result

    def before_evaders(self,opponent,env,state,start,active,trackers,obs,visible,boxes):
        # Inputs stop at the current decision. No future evader command enters the ranking.
        assert self.pending is None
        if self.graph is None:
            self.graph=Routes(boxes)
            self.previous=[hold(p) for p in start[:,0]]
        targets=list(np.flatnonzero(active))
        predicted=np.clip(start[:2,0]+start[:2,1],-9.,9.)
        for j in targets:
            if not static_clear(np.array([start[j,0],predicted[j]]),boxes,BUFFER):
                predicted[j]=start[j,0]
        a,b=[self.menu(i,start,targets,predicted,boxes) for i in (0,1)]
        score=ranking(a,b,predicted,targets,boxes)
        x,y,gap=choose_pair(a,b,score)
        self.pending=[]
        for i,items,k in ((0,a,x),(1,b,y)):
            track,tag,_,q,_=items[k]
            info=self.local[i][1]
            info.update(local_choice=info['choice'],choice='joint_'+tag,joint_candidates=len(items),
                        joint_peer_gap=float(gap),joint_position=q.tolist(),live_targets=len(targets))
            self.pending.append(track if tag!='brake' else None)
        return self.opponent(opponent,env,state,start,active,trackers,obs,visible,boxes)

    def submit(self,previous,proposals,boxes,cycle):
        assert self.pending is not None
        proposals[2:]=self.pending
        self.pending=None
        accepted,veto=self.guard(previous,proposals,boxes,cycle)
        self.previous=[remainder(t) for t in accepted]
        return accepted,veto

    def play(self,c,seed,cycles=80):
        with patch.object(sim,'Pursuer',partial(Car,expert=self)), \
                patch.object(sim,'propose_evaders',self.before_evaders), \
                patch.object(sim,'simulator_veto',self.submit):
            summary,logs,arrays=sim.play(c,seed,cycles)
        return summary,logs,arrays,np.stack(self.rows)
