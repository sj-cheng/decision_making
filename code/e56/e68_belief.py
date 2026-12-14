"""Occluded target forecasts from causal local observations and full action imitation."""
import argparse
import copy
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import e65_student as geometry
import e66_advantage as previous
from e59_imitation import DIRECT, GEOM, observation, dump_rows
from e59_search import read, save
from solvers.e50_distributed_runtime import LocalPlan
from solvers.e50_lidar_map import raycast_scan
from solvers.e52_hmcts import Node, LocalSnapshot

OUT = previous.OUT.parents[1] / "e68" / previous.OUT.name
TRAIN = previous.TRAIN
VALID = previous.VALID
HISTORY = 4
HORIZONS = np.array([0, 1, 2, 4])
TTL = 12
STATE_DIM = geometry.D + 4
INPUT_DIM = STATE_DIM + 6
ARMS = ("geometry", "memory_cv", "forecast", "student_fixed", "student_full")


def play(case, **kwargs):
    with TemporaryDirectory(dir=OUT) as tmp:
        return geometry.old.play_with_opponent(case, Path(tmp), **kwargs)


def settings():
    cfg = geometry.config()
    cfg.update(e52_mode="none", nar_override=None)
    return cfg


def local_input(obs, scan, captured):
    intent = np.zeros(4)
    if obs.peer_messages:
        msg = obs.peer_messages[0]
        if msg.intent is not None:
            intent = np.r_[(msg.intent-obs.pose)/10, (obs.cycle-msg.cycle)/12, 1.]
    return np.r_[observation(obs, scan, captured), intent].astype("float32")


class Memory:
    def __init__(self):
        self.tracks = {}
        self.frames = {}

    def add(self, x, cycle, captured_ids):
        pose = x[256:258] * 10
        for tid in captured_ids:
            self.tracks.pop(tid, None)
        for tid in range(2):
            record = x[263+6*tid:269+6*tid]
            if record[-1] and tid not in captured_ids:
                stamp = cycle-record[4]*80
                old = self.tracks.get(tid)
                if old is None or stamp >= old[2]:
                    self.tracks[tid] = (pose+record[:2]*10, record[2:4].copy(), stamp)
        self.tracks = {tid:track for tid,track in self.tracks.items() if cycle-track[2] <= TTL}
        self.frames[cycle] = x.copy()
        self.frames = {t:v for t,v in self.frames.items() if cycle-t < HISTORY}
        return pose

    def sequence(self, cycle):
        current = self.frames[cycle]
        return np.stack([self.frames.get(cycle-lag, current) for lag in reversed(range(HISTORY))])

    def target_input(self, cycle, tid):
        pos, vel, stamp = self.tracks[tid]
        current = self.frames[cycle]
        rows = []
        for lag in reversed(range(HISTORY)):
            t = cycle-lag
            x = self.frames.get(t, current)
            # The same last-known track is already available at the decision time.
            aux = np.r_[(pos-x[256:258]*10)/10, vel, (cycle-stamp)/TTL, 1.]
            rows.append(np.r_[x, aux])
        pose = current[256:258]*10
        cv = np.clip(pos+(cycle-stamp+HORIZONS[:,None])*vel,-9.,9.)-pose
        return np.asarray(rows,np.float32), cv.astype("float32"), cycle-stamp


def pack(case, trace, x, y, steps, dest):
    initial = np.array(read(Path(case["path"]))["worlds"][0]["initial"][:4]).reshape(2,2)
    truth = np.concatenate((initial[None],np.array([r["targets"] for r in trace["logs"]])))
    memories = [Memory(), Memory()]
    px=[];pc=[];py=[];pm=[];pa=[];sx=[]
    valid_actions=[]
    capture_time = {c["target"]:c["time"] for c in trace["captures"]}
    for row, (cycle, agent) in enumerate(steps):
        cycle,agent=int(cycle),int(agent)
        captured=[tid for tid,t in capture_time.items() if t<=cycle]
        memory=memories[agent]
        pose=memory.add(x[row],cycle,captured)
        sx.append(memory.sequence(cycle))
        valid_actions.append(y[row])
        for tid in memory.tracks:
            xx,cv,age=memory.target_input(cycle,tid)
            target=[];mask=[]
            for h in HORIZONS:
                t=cycle+int(h)
                ok=t<len(truth) and t<capture_time.get(tid,float("inf"))
                mask.append(ok)
                target.append(truth[t,tid]-pose if ok else np.zeros(2))
            if any(mask):
                px.append(xx);pc.append(cv);py.append(target);pm.append(mask);pa.append(age)
    dump_rows(dest, forecast_x=np.asarray(px,np.float32).reshape(-1,HISTORY,INPUT_DIM),
        cv=np.asarray(pc,np.float32).reshape(-1,4,2), target=np.asarray(py,np.float32).reshape(-1,4,2),
        mask=np.asarray(pm,bool).reshape(-1,4), age=np.asarray(pa,np.float32),
        action_x=np.asarray(sx,np.float32), action_y=np.asarray(valid_actions,np.float32),
        case=np.array(case["case"]))


def archive(case):
    dest=OUT/"archive"/(case["case"]+".npz")
    if dest.exists():return
    trace=read(GEOM/"teacher"/case["case"]/"trace.json")
    with np.load(DIRECT/"offline"/(case["case"]+".npz")) as f:
        x=f["x"].copy();steps=f["step"].copy()
    rows=[];indices=[]
    for j,(cycle,agent) in enumerate(steps):
        log=trace["logs"][int(cycle)];plan=log["plans"][str(agent)]
        candidates=log["search"][str(agent)]["root"]
        idx=plan["candidate_id"]
        if idx<0 or idx>=len(candidates):continue
        candidate=candidates[idx]
        if "pass_through" not in candidate:continue
        if not np.allclose(candidate["endpoint"],plan["endpoint"]):continue
        rows.append([*plan["action"],plan["duration"],float(candidate["pass_through"])])
        indices.append(j)
    xx=np.column_stack((x[indices],np.zeros((len(indices),4)))).astype("float32")
    pack(case,trace,xx,np.array(rows),steps[indices],dest)


def collect(case):
    dest=OUT/"current"/(case["case"]+".npz")
    if dest.exists():return
    boxes=read(Path(case["path"]))["map"]
    chooser=geometry.root_planner("geom_reward")
    rows=[];labels=[];steps=[]
    driver=SimpleNamespace(measure_team_latency=True,record_capture_count=True)
    def plan(obs,controllers,world):
        plans,stats=chooser(obs,controllers,world)
        for i,o in obs.items():
            scan=raycast_scan(o.pose,boxes,stamp=float(o.cycle),num_rays=256,max_range=10.)
            p=plans[i]
            rows.append(local_input(o,scan,driver.current_captured))
            labels.append([*p.action,p.duration,float(p.pass_through)])
            steps.append((o.cycle,i))
        return plans,stats
    cfg=settings();cfg.update(team_planner=plan,search_experiment=driver)
    trace=play(case,**cfg)
    pack(case,trace,np.array(rows),np.array(labels),steps,dest)
    save(OUT/"current_metrics"/(case["case"]+".json"),geometry.outcome(trace))


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(INPUT_DIM,128),nn.LayerNorm(128),nn.SiLU())
        self.memory=nn.GRU(128,96,batch_first=True)
        self.head=nn.Linear(96,5+5*4*3)

    def forward(self,x,cv):
        h,_=self.memory(self.embed(x))
        out=self.head(h[:,-1])
        components=out[:,5:].reshape(-1,5,4,3)
        means=cv[:,None]+8*components[...,:2].tanh()
        sigma=.15+3*components[...,2].sigmoid()
        return out[:,:5].log_softmax(-1),means,sigma


def prediction_loss(model,x,cv,y,mask,age):
    logp,mu,sigma=model(x,cv)
    logdensity=-.5*((y[:,None]-mu)/sigma[...,None]).square().sum(-1)-2*sigma.log()-math.log(2*math.pi)
    joint=(logdensity*mask[:,None]).sum(-1)
    nll=-torch.logsumexp(logp+joint,-1)/mask.sum(-1).clamp_min(1)
    weights=torch.where(age>.1,2.,1.)
    return (nll*weights).sum()/weights.sum()


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(STATE_DIM,128),nn.LayerNorm(128),nn.SiLU())
        self.memory=nn.GRU(128,96,batch_first=True)
        self.head=nn.Linear(96,4)

    def forward(self,x):
        h,_=self.memory(self.embed(x));out=self.head(h[:,-1])
        return 2.5*out[:,:2].tanh(), .14+1.86*out[:,2].sigmoid(), out[:,3]


def action_loss(model,x,y,full):
    a,d,p=model(x)
    loss=F.smooth_l1_loss(a,y[:,:2])
    if full:loss=loss+F.smooth_l1_loss(d,y[:,2])+F.binary_cross_entropy_with_logits(p,y[:,3])
    return loss


def tensors(cases,folder,forecast):
    keys=("forecast_x","cv","target","mask","age") if forecast else ("action_x","action_y")
    result={k:[] for k in keys}
    for c in cases:
        with np.load(OUT/folder/(c["case"]+".npz")) as f:
            for k in keys:result[k].append(f[k])
    return [torch.from_numpy(np.concatenate(result[k])) for k in keys]


def train(kind):
    torch.manual_seed(68)
    forecast=kind=="forecast"
    model=(Forecast() if forecast else Actor()).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0004)
    best=float("inf")
    folder=OUT/"models"/kind;folder.mkdir(parents=True,exist_ok=True)
    if (folder/"done.json").exists():return
    # Prediction pretraining reuses old-opponent archives; adaptation uses current opponent.
    phases=[("archive",12),("current",36)] if forecast else [("current",48)]
    valid=tensors(VALID,"current",forecast)
    history=[]
    for source,epochs in phases:
        tr=tensors(TRAIN,source,forecast)
        for epoch in range(epochs):
            model.train()
            for ix in torch.randperm(len(tr[0])).split(256):
                batch=[v[ix].cuda() for v in tr]
                loss=prediction_loss(model,*batch) if forecast else action_loss(model,*batch,kind=="student_full")
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            model.eval()
            total=0.
            with torch.no_grad():
                for ix in torch.arange(len(valid[0])).split(512):
                    batch=[v[ix].cuda() for v in valid]
                    l=prediction_loss(model,*batch) if forecast else action_loss(model,*batch,kind=="student_full")
                    total+=len(ix)*float(l)
            metric=total/len(valid[0])
            history.append(dict(source=source,epoch=epoch+1,validation=metric))
            if source=="current" and metric<best:
                best=metric
                torch.save(model.state_dict(),folder/"best.tmp")
                (folder/"best.tmp").replace(folder/"best.pt")
            save(folder/"progress.json",dict(history=history,best=best))
    save(folder/"done.json",dict(best=best,history=history))


def load_model(kind):
    net=Forecast() if kind=="forecast" else Actor()
    net.load_state_dict(torch.load(OUT/"models"/kind/"best.pt",map_location="cpu",weights_only=True))
    return net.eval()


@torch.inference_mode()
def prediction_report():
    model=load_model("forecast")
    x,cv,y,mask,age=tensors(VALID,"current",True)
    sums={}
    for name,select in (("all",torch.ones(len(x),dtype=torch.bool)),("stale",age>.1),("over_five_seconds",age>5)):
        ids=torch.where(select)[0]
        accum={"rows":len(ids),"count":[0]*4,"mean_error":[0.]*4,"cv_error":[0.]*4,
               "top_mode_within_1m":[0.]*4,"cv_within_1m":[0.]*4,"any_mode_within_1m":[0.]*4}
        for ix in ids.split(512):
            logp,mu,sigma=model(x[ix],cv[ix])
            weights=logp.exp()
            point=(weights[:,:,None,None]*mu).sum(1)
            top=mu[torch.arange(len(ix)),weights.argmax(1)]
            mean_error=(point-y[ix]).norm(dim=-1)
            cv_error=(cv[ix]-y[ix]).norm(dim=-1)
            top_hit=(top-y[ix]).norm(dim=-1)<=1
            any_hit=(mu-y[ix,None]).norm(dim=-1).amin(1)<=1
            for h in range(4):
                valid=mask[ix,h]
                accum["count"][h]+=int(valid.sum())
                for k,v in (("mean_error",mean_error),("cv_error",cv_error),("top_mode_within_1m",top_hit),
                            ("cv_within_1m",cv_error<=1),("any_mode_within_1m",any_hit)):
                    accum[k][h]+=float(v[:,h][valid].sum())
        for k in list(accum)[2:]:
            accum[k]=[v/max(1,n) for v,n in zip(accum[k],accum["count"])]
        sums[name]=accum
    save(OUT/"reports"/"prediction_validation.json",dict(horizons=HORIZONS.tolist(),metrics=sums))


class DirectActor:
    def __init__(self,kind):
        self.kind=kind
        self.model=load_model(kind)
        self.memory=[Memory(),Memory()]
        self.audit=[]

    @torch.inference_mode()
    def act(self,obs,scan,captured):
        memory=self.memory[obs.agent_id]
        x=local_input(obs,scan,captured)
        memory.add(x,obs.cycle,obs.belief.captured)
        a,d,p=self.model(torch.from_numpy(memory.sequence(obs.cycle))[None])
        duration=float(d[0]) if self.kind=="student_full" else 2.
        through=bool(p[0]>=0) if self.kind=="student_full" else True
        delta=a[0].numpy()
        self.audit.append(dict(duration=duration,pass_through=through))
        return LocalPlan(obs.agent_id,obs.pose+delta,delta,0.,0,-1,True,duration,through)


class ForecastPlanner:
    def __init__(self,kind,boxes):
        self.kind=kind
        # The full map is used exclusively to reproduce the simulator's LiDAR scan.
        self.sensor_boxes=boxes
        self.memory=[Memory(),Memory()]
        self.driver=SimpleNamespace(measure_team_latency=True,record_capture_count=True)
        self.model=load_model("forecast") if kind=="forecast" else None
        self.history=[]

    @torch.inference_mode()
    def forecast(self,memory,obs,tid):
        x,cv,age=memory.target_input(obs.cycle,tid)
        if self.model is None:
            return cv[None],np.ones(1),age
        logp,mean,sigma=self.model(torch.from_numpy(x)[None],torch.from_numpy(cv)[None])
        # Quadrature integrates each mode's uncertainty instead of chasing its mean only.
        offsets=torch.tensor([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        samples=mean[0,:,None]+sigma[0,:,None,:,None]*offsets[None,:,None]
        weights=logp[0].exp()[:,None]*torch.tensor([.4,.15,.15,.15,.15])[None]
        return samples.reshape(-1,4,2).numpy(),weights.flatten().numpy(),age

    def observation_scan(self, obs):
        return raycast_scan(obs.pose,self.sensor_boxes,stamp=float(obs.cycle),num_rays=256,max_range=10.)

    def visible_from(self, local_map, origin, targets):
        return np.array([local_map.segment_safe(origin, point) for point in targets])

    def view_bonus(self, root, child, tid, points, weights, age):
        return 0.

    def __call__(self,observations,controllers,world):
        states={}
        elapsed={}
        for i,obs in observations.items():
            start=time.perf_counter()
            scan=self.observation_scan(obs)
            self.memory[i].add(local_input(obs,scan,self.driver.current_captured),obs.cycle,obs.belief.captured)
            belief=copy.deepcopy(obs.belief)
            from solvers.e52_belief import TargetTrack
            belief.ttl=TTL
            for tid,(position,velocity,stamp) in self.memory[i].tracks.items():
                belief.tracks[tid]=TargetTrack(tid,position.copy(),velocity.copy(),np.eye(2)*.04,stamp,1.,i)
            states[i]=replace(obs,belief=belief)
            elapsed[i]=time.perf_counter()-start
        plans=[];searches=[];audit=[]
        for i,obs in states.items():
            start=time.perf_counter()
            ctrl=controllers[i]
            ctrl.midpoint=50;ctrl.evaluations=0;ctrl.nae_queries=0
            root=Node(replace(obs,local_map=LocalSnapshot(obs.local_map)))
            ctrl._expand(root,None)
            forecasts=[]
            for tid in self.memory[i].tracks:
                samples,weights,age=self.forecast(self.memory[i],obs,tid)
                absolute=np.clip(samples+obs.pose,-9.,9.)
                forecasts.append((tid,absolute,weights,age))
            rows=[]
            for child in root.children:
                value=child.reward
                if forecasts:
                    rewards=[]
                    for tid,points,weights,age in forecasts:
                        prior_distance=np.linalg.norm(points[:,0]-obs.pose,axis=1)
                        future_distance=np.linalg.norm(points[:,1]-child.obs.pose,axis=1)
                        visible=self.visible_from(root.obs.local_map,child.obs.pose,points[:,1])
                        old_visible=self.visible_from(root.obs.local_map,obs.pose,points[:,0])
                        # Geometric reward units retained, with expectations over possible target positions.
                        reward=prior_distance-future_distance+4*(future_distance<1.)*visible
                        reward+=.5*(visible & ~old_visible)
                        rewards.append(float(weights@reward) + self.view_bonus(root, child, tid, points, weights, age))
                    move=np.linalg.norm(child.obs.pose-obs.pose)
                    value=.08*move-.05+max(rewards)
                    if child.option==2:value+=.1*move
                    for peer in obs.peer_messages:
                        if peer.intent is not None:value-=.2*np.exp(-np.linalg.norm(child.endpoint-peer.intent))
                rows.append(dict(endpoint=child.endpoint.tolist(),value=float(value),visits=1,
                                 duration=child.duration,pass_through=bool(child.pass_through)))
            if rows:
                score_feasible = getattr(self, "score_feasible", None)
                if score_feasible is not None:
                    score_feasible(root, rows)
                j=max(range(len(rows)),key=lambda k:rows[k]["value"])
                child=root.children[j]
                plan=LocalPlan(i,child.endpoint,child.endpoint-obs.pose,rows[j]["value"],1,j,True,child.duration,child.pass_through)
            else:
                plan=LocalPlan(i,obs.pose,np.zeros(2),0.,0,-1,False)
            plans.append(plan);searches.append(dict(root=rows))
            ctrl.last_search=dict(root=rows,evaluations=ctrl.evaluations,simulations=0)
            audit.append(dict(tracks=len(forecasts),old_tracks=int(sum(a>5 for _,_,_,a in forecasts))))
            elapsed[i]+=time.perf_counter()-start
        start=time.perf_counter()
        if getattr(self, 'independent_actions', False) or getattr(self, 'local_only', False):
            coordinated,stats=plans,dict(mode='local',changed=False)
        else:
            coordinated,stats=geometry.coordinate(plans,searches,[states[i].belief for i in range(2)])
        coordination=time.perf_counter()-start
        stats["agent_planning_ms"]={str(i):1000*(seconds+coordination) for i,seconds in elapsed.items()}
        self.history.append(audit)
        return dict(zip(states, coordinated)),stats


def evaluation(task):
    arm,case=task
    dest=OUT/"eval"/arm/(case["case"]+".json")
    if dest.exists():return
    cfg=settings()
    planner=None
    if arm=="geometry":
        cfg.update(team_planner=geometry.root_planner("geom_reward"))
    elif arm in ("forecast","memory_cv"):
        planner=ForecastPlanner(arm,read(Path(case["path"]))["map"])
        cfg.update(team_planner=planner,search_experiment=planner.driver)
    else:
        cfg.update(pursuer_structure="local",direct_policy=DirectActor(arm))
        cfg.pop("search_experiment")
    trace=play(case,**cfg)
    records=[r for l in trace["logs"] for r in l["minco"].values()]
    # Visibility is used here only for evaluation, after the controller has finished.
    unseen=0;losses=0;recovered=[];last_seen=False
    for log in trace["logs"]:
        visible=sum(s["visible_targets"] for s in log["sensor_stats"].values())>0
        if last_seen and not visible:losses+=1
        if visible and unseen:recovered.append(unseen)
        unseen=unseen+1 if not visible else 0
        last_seen=visible
    save(dest,dict(case=case["case"],seed=case["seed"],opponent=OUT.name,**geometry.outcome(trace),
        decisions=len(records),infeasible=sum(not r["feasible"] for r in records),
        duration_mean=float(np.mean([r["duration"] for r in records])),
        pass_fraction=float(np.mean([r["pass_through"] for r in records])),
        team_ms=[l["coordination"]["team_decision_ms"] for l in trace["logs"]],
        visibility_losses=losses,recovery_seconds=recovered,final_unseen_seconds=unseen,
        memory=planner.history if planner else []))


def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"cases.json"
    if path.exists():return
    from run_1000_cruise import _legal
    rng=np.random.default_rng(68001)
    cases=[]
    for i,source in enumerate(previous.manifest()):
        world=read(Path(source["path"]))
        points=[]
        while len(points)<4:
            point=rng.uniform(-8.7,8.7,2)
            if _legal(point,np.array(world["map"])) and all(
                np.linalg.norm(point-p)>=(3 if j<2<=len(points) else 2) for j,p in enumerate(points)
            ):
                points.append(point)
        world["worlds"][0]["initial"][:8]=np.ravel(points).tolist()
        name=f"e68_{i:03}";dest=OUT/"worlds"/(name+".json");save(dest,world)
        cases.append(dict(case=name,path=str(dest),seed=int(rng.integers(2**30))))
    save(path,cases)
    save(OUT/"protocol.json",dict(primary_question="Does multi-modal hidden-target prediction improve reacquisition and capture?",
        train_cases=[c["case"] for c in TRAIN],valid_cases=[c["case"] for c in VALID],arms=ARMS,
        history=HISTORY,horizons=HORIZONS.tolist(),memory_ttl=TTL,
        forecast_training="old-opponent archives followed by current-opponent adaptation",
        actor_training="matched same complete teacher actions, identical model and training count",
        disclosure="memory_cv and forecast share retained tracks and expected geometric scoring; compare forecast to memory_cv for neural effect",
        limits=["forecast trained on observed policy trajectories, not causal action-response labels",
                "full action duration decoder covers .14 to 2 seconds; labels checked before training",
                "recovery metric uses team visibility of any target; target-specific accuracy evaluated offline"]))


def data_audit():
    counts={}
    for folder in ("archive","current"):
        shapes=[]
        for c in TRAIN+VALID:
            with np.load(OUT/folder/(c["case"]+".npz")) as f:
                for k in ("forecast_x","cv","target","age","action_x","action_y"):
                    assert np.isfinite(f[k]).all(),(c["case"],k)
                y=f["action_y"]
                assert np.all((y[:,2]>=.14-1e-5)&(y[:,2]<=2+1e-5)),(c["case"],y[:,2].min(),y[:,2].max())
                shapes.append((len(f["forecast_x"]),len(y),int((y[:,2]<1.99).sum()),int((y[:,3]==0).sum())))
        counts[folder]=dict(forecast_rows=sum(r[0] for r in shapes),action_rows=sum(r[1] for r in shapes),
                           shorter_actions=sum(r[2] for r in shapes),stopped_end_actions=sum(r[3] for r in shapes))
    save(OUT/"reports"/"data_audit.json",counts)


def report():
    from e59_search import paired
    cases=read(OUT/"cases.json")
    rows={a:[read(OUT/"eval"/a/(c["case"]+".json")) for c in cases] for a in ARMS}
    refs={"geometry":"geometry","memory_cv":"geometry","forecast":"memory_cv",
          "student_fixed":"geometry","student_full":"student_fixed"}
    stats={}
    for a,rs in rows.items():
        stats[a]=dict(reference=refs[a],**paired(rs,rows[refs[a]]),episodes=len(rs),
             double=sum(r["captures"]==2 for r in rs),first=sum(r["captures"]>0 for r in rs),
             collisions=sum(r["collisions"] for r in rs),
             bad_fraction=sum(r["infeasible"] for r in rs)/sum(r["decisions"] for r in rs),
             capped_seconds=float(np.mean([r["double"] for r in rs])),
             team_p95=float(np.percentile(np.concatenate([r["team_ms"] for r in rs]),95)))
    save(OUT/"reports"/"paired.json",stats)
