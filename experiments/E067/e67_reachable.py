"""E67 paired trials of one-shot reachable actions and calibrated geometric overrides."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e66_advantage as last
from e59_search import paired, parallel, read, save

prev = last.prev
motion = prev.old.motion
from experiment_paths import output as experiment_output

OUT = experiment_output("E067")
GEOM = ("base", "frame", "frame_gate", "intent", "intent_gate")
DIRECT = ("raw", "clip", "menu", "trained_clip", "continued_clip")
WEIGHTS = last.OUT / "models/hist_modes/best.pt"


def initialize():
    from run_1000_cruise import _legal
    path = OUT / "cases.json"
    if path.exists():
        return
    rng = np.random.default_rng(6701)
    layouts = {}
    for case in last.manifest():
        world = read(Path(case["path"]))
        layouts[str(world["map"])] = world
    cases = []
    for i in range(96):
        world = list(layouts.values())[i % len(layouts)]
        points = []
        while len(points) < 4:
            p = rng.uniform(-8.7, 8.7, 2)
            if _legal(p, np.array(world["map"])) and all(
                np.linalg.norm(p-q) >= (3 if j < 2 <= len(points) else 2) for j,q in enumerate(points)
            ):
                points.append(p)
        world["worlds"][0]["initial"][:8] = np.ravel(points).tolist()
        name = f"e67_{i:03}"
        dest = OUT / "worlds" / (name + ".json")
        save(dest, world)
        cases.append(dict(case=name, path=str(dest), seed=int(rng.integers(2**30))))
    save(path, cases)


LIMITED = ("frame_limited","intent_limited")


def frozen(mode):
    return motion.load(last.Heads(), last.OUT / (mode + ".pt"))


@torch.inference_mode()
def calibrate(mode):
    # Select before testing. Abstain if no positive validation gain is supported.
    model = frozen(mode)
    rows = []
    for c in last.VALID:
        for group in read(last.OUT / "branches" / (c["case"] + ".json")):
            a = torch.tensor(group["a"])
            scores = model(last.inputs(np.array(group["x"], np.float32), mode), a)
            j = int(scores[:,0].argmax())
            if j and scores[j,0] > scores[0,0]:
                y = group["outcomes"]
                rows.append((float(scores[j,1]), int(y[j]["captures"]==2)-int(y[0]["captures"]==2)))
    thresholds = [0., .1, .2, .35, .5, 1.e6]
    outcomes = [dict(threshold=t, accepted=sum(v>t for v,_ in rows),
                     gain=sum(g for v,g in rows if v>t)) for t in thresholds]
    best = max(outcomes, key=lambda r:(r["gain"],-r["accepted"],r["threshold"]))
    positive = [v for v,_ in rows if v>0]
    save(OUT / (mode+"_calibration.json"),dict(selected=best, grid=outcomes,
        limited_threshold=float(np.median(positive)) if positive else 1.e6))


class Gated(torch.nn.Module):
    def __init__(self, mode, threshold):
        super().__init__()
        self.network = frozen(mode)
        self.threshold = threshold

    def forward(self, x, a):
        scores = self.network(x, a)
        scores[:,1] -= self.threshold
        return scores


def constrain(delta, velocity):
    length = delta.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    forward = ((delta/length)*velocity).sum(-1,keepdim=True).clamp_min(0)
    t = motion.DURATION
    radius = min(motion.ACC*t*t*math.sqrt(3)/10, motion.SPEED*t/1.875)
    return delta * ((radius+.5*t*forward)*.96/length).clamp(max=1)


def training_loss(model, x, y, reachable):
    _, logits, vectors = model(x)
    ids = (torch.atan2(y[:,1],y[:,0])/(math.pi/4)).round().long()%8
    pred = vectors[torch.arange(len(y),device=y.device),ids]
    if reachable:
        velocity=x[:,-1,prev.FEATURES:prev.FEATURES+2]
        target=constrain(y,velocity)
        # Include the raw output error so overshooting the radial envelope has a gradient.
        return F.cross_entropy(logits,ids) + .5*(F.smooth_l1_loss(pred,target)+F.smooth_l1_loss(constrain(pred,velocity),target))
    return F.cross_entropy(logits,ids) + F.smooth_l1_loss(pred,y)


def fit(arm):
    torch.manual_seed(67)
    model=motion.load(prev.Student("hist_modes"), WEIGHTS).cuda()
    opt=torch.optim.AdamW(model.parameters(), lr=.0001)
    def data(cs):
        xx=[]; yy=[]
        for c in cs:
            with np.load(last.OUT/"demo"/(c["case"]+".npz")) as f:
                xx.append(prev.history(f["x"],f["step"])); yy.append(f["y"])
        return [torch.as_tensor(np.concatenate(v),device="cuda").float() for v in (xx,yy)]
    x,y=data(last.TRAIN);vx,vy=data(last.VALID)
    best=float("inf")
    for epoch in range(30):
        for ix in torch.randperm(len(x)).split(256):
            loss=training_loss(model,x[ix],y[ix],arm=="trained_clip")
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            val=sum(float(training_loss(model,vx[ix],vy[ix],arm=="trained_clip"))*len(ix)
                    for ix in torch.arange(len(vx)).split(256))/len(vx)
        if val<best:
            best=val
            torch.save(model.state_dict(), OUT/(arm+".pt"))
        save(OUT/(arm+"_train.json"),dict(epoch=epoch+1,best=best))


class Student(prev.Direct):
    def __init__(self,arm):
        self.arm=arm
        path=OUT/(arm+".pt") if arm in DIRECT[-2:] else WEIGHTS
        self.model=motion.load(prev.Student("hist_modes"),path)
        self.frames={}
    def act(self,obs,scan,captured):
        from dataclasses import replace
        plan=super().act(obs,scan,captured)
        if self.arm=="raw":return plan
        point=motion.reachable_waypoint(obs.pose,plan.endpoint,obs.velocity,motion.DURATION,motion.SPEED,motion.ACC)
        return replace(plan,endpoint=point,action=point-obs.pose)


def episode(task):
    arm,c,split=task
    dest=OUT/split/arm/(c["case"]+".json")
    if dest.exists():return
    changes=[]
    if arm in GEOM+LIMITED:
        mode=arm.split("_")[0]
        net=None
        if mode!="base":
            calibration=read(OUT/(mode+"_calibration.json"))
            threshold=calibration["limited_threshold"] if arm in LIMITED else calibration["selected"]["threshold"]
            net=frozen(mode) if arm==mode else Gated(mode,threshold)
        tr,_,_,changes=last.geometry(c,mode,net)
    else:
        if arm=="menu":
            policy=last.Projected("hist_modes")
            policy.student=Student("raw")
        else:
            policy=Student(arm)
        tr=prev.old.play(c,e52_mode="none",pursuer_structure="local",direct_policy=policy)
    records=[r for l in tr["logs"] for r in l["minco"].values()]
    save(dest,dict(case=c["case"],seed=c["seed"],opponent=last.OUT.name,**prev.outcome(tr),
         changes=len(changes),decisions=len(records),infeasible=sum(not r["feasible"] for r in records),
         team_ms=[l["coordination"]["team_decision_ms"] for l in tr["logs"]]))


def run(arms,split="eval"):
    cs=read(OUT/"cases.json")
    if split=="timing":
        cs=cs[:8]
        for i,c in enumerate(cs):
            for arm in arms[i%len(arms):]+arms[:i%len(arms)]: episode((arm,c,split))
    else:
        parallel(episode,[(a,c,split) for c in cs for a in arms])
    for a in arms:
        rows=[read(OUT/split/a/(c["case"]+".json")) for c in cs]
        save(OUT/"reports"/(split+"_"+a+".json"),dict(n=len(cs),first=sum(r["captures"]>0 for r in rows),
            double=sum(r["captures"]==2 for r in rows),bad_fraction=sum(r["infeasible"] for r in rows)/sum(r["decisions"] for r in rows),
            changes=sum(r["changes"] for r in rows),early_first=sum(r["captures"]>0 and r["first"]<=40 for r in rows),
            early_double=sum(r["captures"]==2 and r["first"]<=40 for r in rows),
            team_p95=float(np.percentile(np.concatenate([r["team_ms"] for r in rows]),95))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase")
    phase=parser.parse_args().phase;torch.set_num_threads(1)
    if phase=="init":
        initialize()
        for m in ("frame","intent"): calibrate(m)
    elif phase=="geometry":run(GEOM)
    elif phase=="limited":run(LIMITED)
    elif phase=="execution":run(DIRECT[:3])
    elif phase=="timing":run(("base","frame","intent")+LIMITED+DIRECT,"timing")
    elif phase=="report":
        import time
        while not all((OUT/"reports"/("eval_"+a+".json")).exists() for a in LIMITED):
            time.sleep(15)
        cs=read(OUT/"cases.json")
        def rows(a):return [read(OUT/"eval"/a/(c["case"]+".json")) for c in cs]
        save(OUT/"reports"/"paired.json",{a:{b:paired(rows(a),rows(b)) for b in refs}
             for a,refs in {"frame_limited":["frame","base"],"intent_limited":["intent","base"],"frame":["base"],"frame_gate":["frame","base"],"intent":["base"],
             "intent_gate":["intent","base"],"clip":["raw","menu"],"trained_clip":["clip","continued_clip","menu"]}.items()})
    else:
        assert phase in DIRECT[-2:]
        fit(phase);run((phase,))
