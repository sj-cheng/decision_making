"""Learn to select the frozen student's feasible waypoints."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E062"))

import e62_followup as old
import e62_students as student
from e59_search import parallel, metrics, paired, summary, read, save
from network_geometry_experiment import encode

from experiment_paths import output as experiment_output

OUT = experiment_output("E063")
motion = old.motion
TRAIN = old.TRAIN[:96]


def features(obs, point, idx, captured):
    peer = next(iter(obs.peer_messages), None)
    peer_vector = np.zeros(5) if peer is None else np.r_[peer.pose-obs.pose, peer.velocity, 1.]
    return np.r_[encode(obs,point,0), point-obs.pose, obs.velocity, obs.acceleration,
                 peer_vector, captured, obs.cycle/80, np.eye(4)[idx]].astype("float32")


def model():
    return nn.Sequential(nn.Linear(51,64),nn.Tanh(),nn.Linear(64,1))


def data(case):
    dest=OUT/"features"/(case["case"]+".json")
    if dest.exists():
        return
    source=old.OUT/"diagnosis"/case["case"]/"result.json"
    if not source.exists():
        student.diagnose(case)
    events=read(source)
    rows=[]
    class Capture(student.Inspect):
        def propose(self,obs,scan,captured):
            output=super().propose(obs,scan,captured)
            if obs.agent_id==0:
                for event,r in events.items():
                    if r["cycle"]!=obs.cycle:
                        continue
                    choices=[]
                    for i,p in enumerate(self.points):
                        key=f"candidate{i}"
                        if key not in r["options"]:
                            continue
                        np.testing.assert_allclose(p,r["options"][key],atol=1e-6)
                        o=r["outcomes"][key]
                        choices.append(dict(x=features(obs,p,i,captured).tolist(),captures=o["captures"],double=o["double"]))
                    rows.append(dict(event=event,choices=choices))
            return output
    student.direct(case,Capture("control_menu"))
    save(dest,rows)


def supervised():
    torch.manual_seed(63)
    net=model().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005)
    def pairs(cs):
        a,b=[],[]
        for c in cs:
            for r in read(OUT/"features"/(c["case"]+".json")):
                for i in r["choices"]:
                    for j in r["choices"]:
                        if (i["captures"],-i["double"])>(j["captures"],-j["double"]):
                            a.append(i["x"]);b.append(j["x"])
        return [torch.tensor(v,device="cuda") for v in (a,b)]
    a,b=pairs(TRAIN[:-16]);va,vb=pairs(TRAIN[-16:])
    best=float("inf")
    for epoch in range(40):
        for ix in torch.randperm(len(a)).split(64):
            loss=F.softplus(net(b[ix])-net(a[ix])).mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            val=F.softplus(net(vb)-net(va)).mean().item() if len(va) else loss.item()
        if val<best:
            best=val
            torch.save(net.cpu().state_dict(),OUT/"supervised.pt");net.cuda()
    save(OUT/"supervised.json",dict(train_pairs=len(a),valid_pairs=len(va),loss=best))


class Select(student.Inspect):
    def __init__(self,path,sample=False,targeted=False):
        super().__init__("control_menu")
        self.net=model().eval()
        if path:
            self.net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        else:
            nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.sample=sample
        self.active=not targeted
        self.rows=[]

    @torch.inference_mode()
    def act(self,obs,scan,captured):
        if captured==1 and obs.cycle<=65:
            self.active=True
        if not self.active:
            return super().act(obs,scan,captured)
        delta,_=self.propose(obs,scan,captured)
        nominal=obs.pose+delta
        pts=motion.menu_waypoints(obs,nominal)
        x=np.stack([features(obs,p,i,captured) for i,p in enumerate(pts)])
        seen=set();mask=[]
        for p in pts:
            mask.append(tuple(p) not in seen and student.feasible(obs,p))
            seen.add(tuple(p))
        endpoint=nominal
        if any(mask):
            logits=self.net(torch.from_numpy(x)).flatten().masked_fill(~torch.tensor(mask),-1e9)
            dist=torch.distributions.Categorical(logits=logits)
            idx=dist.sample() if self.sample else logits.argmax()
            endpoint=pts[int(idx)]
            if self.sample and sum(mask)>1:
                self.rows.append((x,mask,int(idx),dist.log_prob(idx).item(),obs.cycle))
        return motion.LocalPlan(obs.agent_id,endpoint,endpoint-obs.pose,0.,0,-1,True,motion.DURATION,True)


def rollout(task):
    c,path,seed,targeted=task
    policy=Select(path,True,targeted)
    torch.manual_seed(seed)
    trace=student.direct(c,policy)
    logs=trace["logs"]
    r=np.diff([0]+[len(l["captures"]) for l in logs]).astype(float)
    r[-1]+=float(len(logs[-1]["captures"])==2)
    for i in reversed(range(len(r)-1)):
        r[i]+=.99*r[i+1]
    return [(x,m,i,lp,r[t]) for x,m,i,lp,t in policy.rows]


def ppo(seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=model().cuda()
    nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
    opt=torch.optim.Adam(net.parameters(),lr=.0004)
    path=None
    for epoch in range(8):
        tasks=[(old.TRAIN[j],path,seed*1000+epoch*24+i,i%2==1)
               for i,j in enumerate(rng.choice(len(old.TRAIN),24,replace=False))]
        with ProcessPoolExecutor(min(16,len(os.sched_getaffinity(0))),mp_context=get_context("fork")) as pool:
            rows=[r for batch in pool.map(rollout,tasks) for r in batch]
        x,m,i,lp,ret=[torch.as_tensor(np.array(v),device="cuda") for v in zip(*rows)]
        adv=(ret-ret.mean())/ret.std().clamp_min(.001)
        for _ in range(3):
            for ix in torch.randperm(len(x)).split(128):
                dist=torch.distributions.Categorical(logits=net(x[ix]).squeeze(-1).masked_fill(~m[ix],-1e9))
                ratio=(dist.log_prob(i[ix])-lp[ix]).exp()
                loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()-.005*dist.entropy().mean()
                opt.zero_grad();loss.backward();opt.step()
        path=OUT/f"ppo{seed}.pt";torch.save(net.cpu().state_dict(),path);net.cuda()
        save(OUT/f"ppo{seed}.json",dict(round=epoch+1,branch_decisions=len(rows)))


def evaluate(task):
    arm,c=task
    result=OUT/"eval"/arm/(c["case"]+".json")
    if result.exists():return
    trace=student.direct(c,Select(OUT/(arm+".pt")))
    save(result,summary(trace,c,arm))


def divergence(c):
    records={}
    for arm in ("none16","small16"):
        cfg=dict(e52_mode="none",e52_budget=16,search_experiment=motion.Shortlist("base32"))
        if arm=="small16":
            cfg.update(e52_mode="nar",nar_override=motion.load(motion.Attention(64,2),motion.model_folder("expanded","small",52)/"best.pt"))
        records[arm]=old.play(c,**cfg)
    left,right=[v["logs"] for v in records.values()]
    result=dict(winner="small16" if len(right[-1]["captures"])==2 else "none16", divergence=None)
    for i,(a,b) in enumerate(zip(left,right)):
        if any(not np.allclose(a["plans"][k]["endpoint"],b["plans"][k]["endpoint"]) for k in ("0","1")):
            result["divergence"]=dict(cycle=i,visible=a["sensor_stats"],prior_poses=left[i-1]["pursuers"] if i else read(Path(c["path"]))["worlds"][0]["initial"][4:8],
                plans=[s["plans"] for s in (a,b)],peer_ages=a["peer_ages"])
            break
    save(OUT/"divergence"/(c["case"]+".json"),result)


def evaluate_arm(arm):
    cs=old.cases()
    parallel(evaluate,[(arm,c) for c in cs])
    rows=[read(OUT/"eval"/arm/(c["case"]+".json")) for c in cs]
    ref=[read(old.OUT/"student"/"frozen"/c["case"]/"result.json") for c in cs]
    def conversion(rs):
        early=[r for r in rs if r["captures"] and r["first"]<=40]
        return dict(first_by_40=len(early),early_double=sum(r["captures"]==2 for r in early))
    save(OUT/"reports"/(arm+".json"),dict(**metrics(rows),**paired(rows,ref),**conversion(rows),reference=dict(**metrics(ref),**conversion(ref))))


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    phase=sys.argv[1]
    if phase=="labels":
        parallel(data,TRAIN)
        supervised();evaluate_arm("supervised")
    elif phase=="divergence":
        cs=[c for c in old.cases() if len({read(old.OUT/"search"/a/c["case"]/"result.json")["captures"]==2 for a in ("none16","small16")})==2]
        parallel(divergence,cs)
    else:
        ppo(int(phase[3:]));evaluate_arm(phase)
