"""Counterfactual geometric waypoint returns and a direct geometric-teacher student."""
import sys
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e65_student as prev

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("experiments/E059", "experiments/E062")]

from e62_students import events
from e59_holdout import M
from e62_followup import _legal
from e59_search import paired, parallel, read, save

from experiment_paths import output as experiment_output

OUT = experiment_output("E066", historical=True)
TRAIN=prev.old.TRAIN[:80]
VALID=prev.old.VALID[:16]
MODES=("frame","history","intent")


def manifest():
    path=OUT/"manifest.json"
    if path.exists():return read(path)
    from e59_search import DEV
    known={str(read(Path(c["path"]))["map"]) for c in prev.old.TRAIN+prev.old.VALID+prev.old.cases()+DEV}
    layouts={}
    for c in M["formal"]:
        w=read(Path(c["path"]));key=str(w["map"])
        if key not in known: layouts[key]=w
    assert layouts
    rng=np.random.default_rng(6601);cs=[]
    for i in range(48):
        w=list(layouts.values())[i%len(layouts)]
        ps=[]
        while len(ps)<4:
            p=rng.uniform(-8.7,8.7,2)
            if _legal(p,np.array(w["map"])) and all(np.linalg.norm(p-q)>=(3 if j<2<=len(ps) else 2) for j,q in enumerate(ps)):ps.append(p)
        w["worlds"][0]["initial"][:8]=np.ravel(ps).tolist()
        name=f"e66_{i:03}";file=OUT/"worlds"/(name+".json");save(file,w)
        cs.append(dict(case=name,path=str(file),seed=int(rng.integers(2**30))))
    save(path,cs);return cs


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(3*prev.D+4,64),nn.LayerNorm(64),nn.SiLU())
        self.action=nn.Sequential(nn.Linear(64+7,48),nn.SiLU(),nn.Linear(48,2))
    def forward(self,x,a):
        return self.action(torch.cat((self.state(x).expand(len(a),-1),a),1))


def inputs(x,mode):
    v=x.copy()
    if mode=="frame":v[:2*prev.D]=0
    if mode!="intent":v[-4:]=0
    return torch.from_numpy(v)


def geometry(case,mode="base",net=None,target=None,forced=None,log_demo=False):
    boxes=read(Path(case["path"]))["map"]
    chooser=prev.root_planner("geom_reward")
    hist={};snap={};demo=[];labels=[];steps=[];changes=[]
    def choose(obs,ctrls,world):
        plans,stats=chooser(obs,ctrls,world)
        for i,o in obs.items():
            # Capture count is supplied by the simulator before both local decisions.
            scan=prev.raycast_scan(o.pose,boxes,stamp=float(o.cycle),num_rays=256,max_range=10.)
            x=prev.observation(o,scan,driver.captured)
            hist[o.cycle,i]=x
            if log_demo:
                demo.append(x);labels.append(plans[i].action);steps.append((o.cycle,i))
        i=o.cycle%2;o=obs[i];t=o.cycle
        if mode=="base" and (target is None or t not in target):return plans,stats
        p=plans[i];rows=ctrls[i].last_search["root"]
        if p.candidate_id<0:return plans,stats
        order=[p.candidate_id]+[j for j in sorted(range(len(rows)),key=lambda j:-rows[j]["value"]) if j!=p.candidate_id]
        order=order[:4]
        peer=next(iter(o.peer_messages),None)
        intent=np.zeros(4)
        if peer is not None and peer.intent is not None:intent=np.r_[peer.intent-o.pose,t-peer.cycle,1.]
        state=np.r_[*[hist.get((t-l,i),hist[t,i]) for l in (2,1,0)],intent].astype("float32")
        acts=[]
        for j in order:
            r=rows[j]
            acts.append(np.r_[np.array(r["endpoint"])-o.pose,r["duration"],r["value"],r["pass_through"],
                              j==p.candidate_id,np.linalg.norm(np.array(r["endpoint"])-o.pose)])
        # The teammate plan stays fixed, and only information from its received message
        # is used in neural inputs. A current coordinator endpoint is not observable.
        # Preserve the feature convention used by the launched collection.
        for a in acts:a[-1]=0
        a=np.array(acts,dtype="float32")
        pick=0
        if target is not None and t in target:
            snap[t]=dict(x=state.tolist(),a=a.tolist(),ids=order,peer=plans[1-i].endpoint.tolist())
            if forced is not None:
                idx,ref=forced
                np.testing.assert_allclose(a,ref["a"],atol=1e-6)
                np.testing.assert_allclose(plans[1-i].endpoint,ref["peer"],atol=1e-6)
                pick=idx
        elif net is not None:
            with torch.no_grad():
                scores=net(inputs(state,mode),torch.from_numpy(a))
            best=int(scores[:,0].argmax())
            if best and scores[best,1]>0 and scores[best,0]>scores[0,0]:pick=best
        if pick:
            j=order[pick];r=rows[j];point=np.asarray(r["endpoint"])
            plans[i]=replace(p,endpoint=point,action=point-o.pose,value=r["value"],candidate_id=j,
                             duration=r["duration"],pass_through=r["pass_through"])
            changes.append(t)
        return plans,stats
    driver=SimpleNamespace(captured=0,measure_team_latency=True,record_capture_count=True)
    def planner(obs,ctrls,world):
        driver.captured=driver.current_captured
        return choose(obs,ctrls,world)
    cfg=prev.config();cfg.update(e52_mode="none",nar_override=None,team_planner=planner,search_experiment=driver)
    trace=prev.old.play(case,**cfg)
    return trace,snap,(demo,labels,steps),changes


def collect(c):
    dest=OUT/"branches"/(c["case"]+".json")
    if dest.exists():return
    base,_,demo,_=geometry(c,log_demo=True)
    prev.dump_rows(OUT/"demo"/(c["case"]+".npz"),x=np.asarray(demo[0]),y=np.asarray(demo[1]),step=demo[2])
    ts=events(base["logs"]);ts["ordinary"]=min(4,len(base["logs"])-1)
    _,ss,_,_=geometry(c,target=set(ts.values()))
    result=[]
    for t,rec in ss.items():
        ys=[prev.outcome(base)]
        for j in range(1,len(rec["ids"])):
            tr,*_=geometry(c,target={t},forced=(j,rec));ys.append(prev.outcome(tr))
        result.append(dict(**rec,events=[k for k,v in ts.items() if v==t],outcomes=ys))
    save(dest,result)


def dataset(cases,mode):
    out=[]
    for c in cases:
        for r in read(OUT/"branches"/(c["case"]+".json")):
            # Prespecified utility for ranking; advantage head targets double capture only.
            y=torch.tensor([v["captures"]+.25*(80-v["double"])/80 for v in r["outcomes"]])
            if len(y)>1:
                d=torch.tensor([float(v["captures"]==2) for v in r["outcomes"]])
                out.append((inputs(np.array(r["x"],np.float32),mode).cuda(),torch.tensor(r["a"]).cuda(),y.cuda(),(d-d[0]).cuda()))
    return out


def fit(mode):
    torch.manual_seed(66);rng=np.random.default_rng(66)
    net=Heads().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    train,valid=[dataset(cs,mode) for cs in (TRAIN,VALID)]
    def objective(row):
        x,a,y,d=row;z=net(x,a)
        mask=y[:,None]>y[None,:]
        rank=F.softplus(-(z[:,0,None]-z[:,0][None,:])[mask]).mean() if mask.any() else z.sum()*0
        return rank+F.mse_loss(z[:,1],d)
    best=float("inf")
    for epoch in range(24):
        for ids in np.array_split(rng.permutation(len(train)),max(1,len(train)//16)):
            loss=torch.stack([objective(train[i]) for i in ids]).mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():v=torch.stack([objective(r) for r in valid]).mean().item()
        if v<best:
            best=v;torch.save(net.state_dict(),OUT/(mode+".pt"))
    save(OUT/(mode+".json"),dict(train_states=len(train),validation_states=len(valid),validation_loss=best))


class Projected(prev.old.motion.DirectMenu):
    def __init__(self,arm):
        super().__init__("control_menu")
        self.student=prev.Direct(arm)
    def propose(self,obs,scan,captured):
        return self.student.act(obs,scan,captured).action,None


def eval_one(task):
    arm,c=task;dest=OUT/"eval"/arm/(c["case"]+".json")
    if dest.exists():return
    changes=[]
    if arm=="base" or arm in MODES:
        net=None if arm=="base" else prev.old.motion.load(Heads(),OUT/(arm+".pt"))
        tr,_,_,changes=geometry(c,arm,net)
    else:
        student=arm.split("-")[0]
        policy=Projected(student) if arm.endswith("-project") else prev.Direct(student)
        tr=prev.old.play(c,e52_mode="none",pursuer_structure="local",direct_policy=policy)
    save(dest,dict(case=c["case"],seed=c["seed"],opponent=prev.E64.name,**prev.outcome(tr),
        changes=len(changes),infeasible=sum(not r["feasible"] for l in tr["logs"] for r in l["minco"].values()),
        team_ms=[l["coordination"]["team_decision_ms"] for l in tr["logs"]]))


def evaluate(arms):
    cs=manifest()
    parallel(eval_one,[(a,c) for c in cs for a in arms])
    for a in arms:
        rows=[read(OUT/"eval"/a/(c["case"]+".json")) for c in cs]
        save(OUT/"reports"/(a+".json"),dict(episodes=len(rows),double=sum(r["captures"]==2 for r in rows),
           first=sum(r["captures"]>0 for r in rows),infeasible=sum(r["infeasible"] for r in rows),
           team_p95=float(np.percentile(np.concatenate([r["team_ms"] for r in rows]),95))))


def final_report():
    cases=manifest()
    arms=["base",*MODES,"frame_modes","frame_modes-project","hist_modes","hist_modes-project",
          "hist_modes-new","hist_modes-new-project"]
    rows={a:[read(OUT/"eval"/a/(c["case"]+".json")) for c in cases] for a in arms}
    stats={}
    for arm,records in rows.items():
        reference=arm.removesuffix("-project") if arm.endswith("-project") else "base"
        stats[arm]=dict(reference=reference,**paired(records,rows[reference]),
                        **read(OUT/"reports"/(arm+".json")))
    opportunity={}
    for split,cs in (("train",TRAIN),("validation",VALID)):
        groups=[g for c in cs for g in read(OUT/"branches"/(c["case"]+".json"))]
        for event in ("all","ordinary","before_contact","lost_contact","after_first"):
            subset=[g["outcomes"] for g in groups if event=="all" or event in g["events"]]
            opportunity[split+"_"+event]=dict(states=len(subset),rescues=sum(
                rs[0]["captures"]<2 and any(r["captures"]==2 for r in rs[1:]) for rs in subset),
                harmful_alternative=sum(rs[0]["captures"]==2 and any(r["captures"]<2 for r in rs[1:]) for rs in subset))
    save(OUT/"reports"/"paired_summary.json",dict(opportunity=opportunity,results=stats))


if __name__=="__main__":
    phase=sys.argv[1];torch.set_num_threads(1);OUT.mkdir(exist_ok=True,parents=True)
    if phase=="init":manifest()
    elif phase=="report":final_report()
    elif phase=="labels":parallel(collect,TRAIN+VALID)
    elif phase=="direct":evaluate(["frame_modes","frame_modes-project","hist_modes","hist_modes-project"])
    elif phase=="base":evaluate(["base"])
    elif phase=="student":
        # Train on the very same geometry teacher trajectories as the counterfactual data.
        prev.DIRECT=OUT;prev.old.TRAIN=TRAIN;prev.old.VALID=VALID
        (OUT/"offline").symlink_to(OUT/"demo",target_is_directory=True) if not (OUT/"offline").exists() else None
        prev.OUT=OUT;prev.train("hist_modes");evaluate(["hist_modes-new-project","hist_modes-new"])
    else:fit(phase);evaluate([phase])
