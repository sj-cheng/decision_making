"""E65 waypoint imitation and root-only geometry control under E64 conditions."""
import argparse
import copy
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("experiments/E062", "experiments/E064")]

import e62_followup as old
from e59_imitation import DIRECT, FEATURES, EXTRA, dump_rows, observation
from e59_search import parallel, paired, read, save
from e64_coordination import OUT as E64, coordinate, root_states
from network_search_positions import outcome
from solvers.e50_lidar_map import raycast_scan
from solvers.e52_hmcts import Node, LocalSnapshot
from solvers.e50_distributed_runtime import LocalPlan

from experiment_paths import output as experiment_output

OUT = experiment_output("E065")
D = FEATURES+EXTRA
ARMS = ("frame_point","hist_point","frame_modes","hist_modes","local_teacher","pooled_teacher")


def config():
    net=old.motion.load(old.motion.Attention(64,2),old.motion.model_folder("expanded","small",52)/"best.pt")
    return dict(e52_mode="nar",e52_budget=16,e52_depth=8,e52_time_ms=None,nar_override=net,
                pursuer_structure="coordinated",search_experiment=SimpleNamespace(measure_team_latency=True))


def collect(case):
    dest=OUT/"paired_labels"/(case["case"]+".npz")
    if dest.exists():
        return
    boxes=read(Path(case["path"]))["map"]
    xs=[];ys=[];steps=[]
    def label(obs,ctrls,world):
        pooled=root_states(obs,None)
        targets=[]
        for states in (pooled,obs):
            plans=[ctrls[i].act(states[i]) for i in range(2)]
            chosen,stats=coordinate(plans,[ctrls[i].last_search for i in range(2)],
                                    [obs[i].belief for i in range(2)])
            targets.append([p.action for p in chosen])
        for i,o in obs.items():
            scan=raycast_scan(o.pose,boxes,stamp=float(o.cycle),num_rays=256,max_range=10.)
            xs.append(observation(o,scan,0))
            ys.append([targets[1][i],targets[0][i]])
            steps.append((o.cycle,i))
        return dict(enumerate(chosen)),stats
    trace=old.play(case,team_planner=label,**config())
    for x,(cycle,i) in zip(xs,steps):
        x[FEATURES-2]=len(trace["logs"][cycle-1]["captures"]) if cycle else 0
    dump_rows(dest,x=np.asarray(xs),y=np.asarray(ys),step=steps)


def history(x,steps):
    index={tuple(k):j for j,k in enumerate(steps)}
    return np.stack([[x[index.get((t-lag,i),j)] for lag in (2,1,0)] for j,(t,i) in enumerate(steps)])


def dataset(cases,arm):
    xx=[];yy=[]
    paired_data=arm.endswith("teacher")
    for c in cases:
        folder=OUT/"paired_labels" if paired_data else DIRECT/"offline"
        with np.load(folder/(c["case"]+".npz")) as d:
            xx.append(history(d["x"],d["step"]))
            yy.append(d["y"][:,int(arm=="pooled_teacher")] if paired_data else d["y"])
    return [torch.as_tensor(np.concatenate(a),dtype=torch.float32,device="cuda") for a in (xx,yy)]


class Student(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.history=not arm.startswith("frame")
        self.modes=arm.endswith("modes") or arm.endswith("teacher")
        self.encode=nn.Sequential(nn.Linear(D,256),nn.LayerNorm(256),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(768,256),nn.SiLU(),nn.Linear(256,25))
    def forward(self,x):
        if not self.history:
            x=x[:,-1:].expand(-1,3,-1)
        h=self.head(self.encode(x).flatten(1))
        idx=torch.arange(8,device=x.device)*math.pi/4
        theta=idx+h[:,8:16].tanh()*math.pi/8
        length=F.softplus(h[:,16:24])
        vectors=torch.stack((theta.cos(),theta.sin()),-1)*length[:,:,None]
        return h[:,:2],h[:,:8],vectors
    def loss(self,x,y):
        point,logits,vectors=self(x)
        if not self.modes:return F.smooth_l1_loss(point,y)
        ids=(torch.atan2(y[:,1],y[:,0])/(math.pi/4)).round().long()%8
        return F.cross_entropy(logits,ids)+F.smooth_l1_loss(vectors[torch.arange(len(y),device=y.device),ids],y)


def train(arm):
    torch.manual_seed(65)
    folder=OUT/"models"/arm
    folder.mkdir(parents=True,exist_ok=True)
    tr,va=old.TRAIN,old.VALID
    if arm.endswith("teacher"):tr,va=tr[:48],va[:12]
    x,y=dataset(tr,arm);vx,vy=dataset(va,arm)
    net=Student(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    best=float("inf")
    for epoch in range(60):
        for ix in torch.randperm(len(x),device="cuda").split(256):
            loss=net.loss(x[ix],y[ix])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            val=sum(float(net.loss(vx[ix],vy[ix]))*len(ix) for ix in torch.arange(len(vx),device="cuda").split(256))/len(vx)
        if val<best:
            best=val
            torch.save(net.state_dict(),folder/"best.pt")
        save(folder/"progress.json",dict(epoch=epoch+1,validation=val,best=best))


class Direct:
    def __init__(self,arm):
        self.model=old.motion.load(Student(arm),OUT/"models"/arm/"best.pt")
        self.frames={}
    @torch.inference_mode()
    def act(self,obs,scan,captured):
        x=observation(obs,scan,captured)
        self.frames[(obs.cycle,obs.agent_id)]=x
        xs=[self.frames.get((obs.cycle-l,obs.agent_id),x) for l in (2,1,0)]
        p,z,v=self.model(torch.from_numpy(np.stack(xs))[None])
        a=(v[0,z[0].argmax()] if self.model.modes else p[0]).numpy()
        return LocalPlan(obs.agent_id,obs.pose+a,a,0.,0,-1,True,old.motion.DURATION,True)


def root_planner(arm):
    def choose(obs,ctrls,world):
        plans=[];searches=[]
        for i,o in obs.items():
            ctrl=ctrls[i]
            ctrl.midpoint=50;ctrl.evaluations=0;ctrl.nae_queries=0
            root=Node(replace(o,local_map=LocalSnapshot(o.local_map)))
            ctrl._expand(root,None)
            choices=[]
            for m in root.children:
                value=float(m.prior if arm=="geom_net" else m.reward)
                choices.append(dict(endpoint=m.endpoint.tolist(),value=value,visits=1,
                                    duration=m.duration,pass_through=m.pass_through))
            searches.append(dict(root=choices))
            if choices:
                j=max(range(len(choices)),key=lambda j:choices[j]["value"])
                m=root.children[j]
                plans.append(LocalPlan(i,m.endpoint,m.endpoint-o.pose,choices[j]["value"],1,j,True,m.duration,m.pass_through))
            else:
                plans.append(LocalPlan(i,o.pose,np.zeros(2),0.,0,-1,False))
            ctrl.last_search=dict(root=choices,evaluations=ctrl.evaluations,simulations=0)
        output,stats=coordinate(plans,searches,[obs[i].belief for i in range(2)])
        return dict(enumerate(output)),stats
    return choose


def evaluate(task):
    arm,c=task
    dest=OUT/"eval"/arm/(c["case"]+".json")
    if dest.exists():return
    cfg=config()
    if arm.startswith("geom"):
        if arm=="geom_reward":cfg.update(e52_mode="none",nar_override=None)
        cfg["team_planner"]=root_planner(arm)
    else:
        cfg.update(e52_mode="none",nar_override=None,pursuer_structure="local",direct_policy=Direct(arm))
        cfg.pop("search_experiment")
    trace=old.play(c,**cfg)
    save(dest,dict(case=c["case"],seed=c["seed"],opponent=E64.name,**outcome(trace),
        team_ms=[l["coordination"]["team_decision_ms"] for l in trace["logs"]]))


if __name__=="__main__":
    import sys
    arm=sys.argv[1]
    torch.set_num_threads(1)
    if arm=="labels":
        parallel(collect,old.TRAIN[:48]+old.VALID[:12])
    else:
        if arm in ARMS:train(arm)
        cases=old.cases()
        parallel(evaluate,[(arm,c) for c in cases])
        rows=[read(OUT/"eval"/arm/(c["case"]+".json")) for c in cases]
        ref=[read(E64/"distributed"/(c["case"]+".json")) for c in cases]
        save(OUT/"reports"/(arm+".json"),dict(double=sum(r["captures"]==2 for r in rows),
             first=sum(r["captures"]>0 for r in rows),collisions=sum(r["collisions"] for r in rows),
             team_p95=float(np.percentile(np.concatenate([r["team_ms"] for r in rows]),95)),
             vs_distributed=paired(rows,ref)))
