"""Student-state action comparisons and PPO against supervised continuation."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
import torch
from torch.nn import functional as F

from e62_followup import (
    OUT, TRAIN, VALID, WEIGHTS, SEEDS, N_ROUNDS, motion, Clone, DIRECT, arrays, cases,
    evaluate, observation, parallel, play, read, report, save, summary,
)


def direct(case, policy, hook=None):
    return play(case, e52_mode="none", pursuer_structure="local",
                direct_policy=policy, decision_hook=hook)


def events(logs):
    result = {}
    seen = False
    last = False
    for i, log in enumerate(logs):
        visible = log["sensor_stats"]["0"]["visible_targets"] > 0
        if not seen and not visible and i >= 1:
            result.setdefault("before_contact", i)
        if last and not visible and (i == 0 or not logs[i-1]["captures"]):
            result.setdefault("lost_contact", i)
        if i and len(logs[i-1]["captures"]) == 1 and i <= 65:
            result.setdefault("after_first", i)
        seen |= visible
        last = visible
    return result


class Inspect(motion.DirectMenu):
    def propose(self, obs, scan, captured):
        delta, mix = super().propose(obs, scan, captured)
        if obs.agent_id == 0:
            self.points = motion.menu_waypoints(obs, obs.pose + delta)
        return delta, mix


def feasible(obs, p):
    track = motion.evaluate_minco_endpoint(obs.pose,p,duration=motion.DURATION,
        start_velocity=obs.velocity,start_acceleration=obs.acceleration,max_speed=motion.SPEED,
        max_acceleration=motion.ACC,proxy=obs.local_map,continuous_speed=True,
        continuous_acceleration=True,pass_through=True)
    return track["feasible"] and motion.LocalSnapshot(obs.local_map).path_safe(track["positions"])


def diagnose(case):
    dest=OUT/"diagnosis"/case["case"]
    done=dest/"result.json"
    if done.exists():
        return
    base=direct(case, Inspect("control_menu"))
    result={}
    for event,t in events(base["logs"]).items():
        policy=Inspect("control_menu")
        options={}
        def inspect(cycle, observations, controllers, plans):
            if cycle != t:
                return
            obs=observations[0]
            for j,p in enumerate(policy.points):
                if feasible(obs,p):
                    options[f"candidate{j}"]=p.tolist()
            teacher=controllers[0].act(obs)
            if feasible(obs,teacher.endpoint):
                options["teacher"]=teacher.endpoint.tolist()
        direct(case,policy,inspect)
        baseline=base["logs"][t]["plans"]["0"]["endpoint"]
        outcomes={"student":summary(base,case,"student")}
        by_point={tuple(baseline):"student"}
        for label,p in options.items():
            if tuple(p) in by_point:
                outcomes[label]=outcomes[by_point[tuple(p)]]
                continue
            def change(cycle, observations, controllers, plans):
                if cycle == t:
                    np.testing.assert_allclose(plans[0].endpoint,baseline,atol=1e-6)
                    plans[0]=replace(plans[0],endpoint=np.asarray(p),action=p-observations[0].pose)
            trace=direct(case,Inspect("control_menu"),change)
            outcomes[label]=summary(trace,case,label)
            by_point[tuple(p)]=label
        result[event]=dict(cycle=t,options=options,baseline=baseline,
            outcomes={k:{m:v[m] for m in ("captures","first","double","collisions")} for k,v in outcomes.items()})
    save(done,result)


class Policy(motion.DirectMenu):
    def __init__(self,path,seed,targeted):
        super().__init__("control_menu")
        self.frozen=self.model
        self.model=motion.load(Clone("context_ordinary"),path)
        self.rng=torch.Generator().manual_seed(seed)
        self.targeted=targeted
        self.rows=[]
        self.active=not targeted

    def propose(self, obs, scan, captured):
        x=torch.from_numpy(observation(obs,scan,captured))[None]
        if self.targeted and captured==1 and obs.cycle<=65:
            self.active=True
        model=self.model if self.active else self.frozen
        mean,_=model.policy(x)
        if not self.active:
            return mean[0].numpy(),None
        dist=torch.distributions.Normal(mean,0.20)
        action=mean+torch.randn(mean.shape,generator=self.rng)*0.20
        self.rows.append(dict(x=x[0].numpy(),u=action[0].numpy(),lp=dist.log_prob(action).sum().item(),
                              cycle=obs.cycle,agent=obs.agent_id))
        return action[0].numpy(),None
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

def collect(task):
    case,seed,epoch,idx,path=task
    dest=OUT/"rollouts"/str(seed)/str(epoch)/(str(idx)+".npz")
    if dest.exists():
        return str(dest)
    policy=Policy(path,seed*100000+epoch*100+idx,idx%2==1)
    def label(cycle,observations,controllers,plans):
        if policy.active and cycle%5==idx%5:
            for row in policy.rows[-2:]:
                i=row["agent"]
                row["teacher"]=controllers[i].act(observations[i]).action.copy()
    trace=direct(case,policy,label)
    logs=trace["logs"]
    rewards=np.diff([0]+[len(l["captures"]) for l in logs]).astype(float)
    if len(logs[-1]["captures"])==2:
        rewards[-1]+=1
    returns=np.zeros(len(rewards));future=0.
    for i in reversed(range(len(rewards))):
        future=rewards[i]+.99*future
        returns[i]=future
    data={}
    if policy.rows:
        for key in ("x","u","lp","cycle","agent"):
            data[key]=np.array([r[key] for r in policy.rows])
        data["ret"]=returns[data["cycle"]]
        data["teacher"]=np.array([r.get("teacher",[np.nan,np.nan]) for r in policy.rows])
        data["selected"]=np.array([logs[r["cycle"]]["plans"][str(r["agent"])]["endpoint"] for r in policy.rows])
        data["executed"]=np.array([logs[r["cycle"]]["minco"][str(r["agent"])]["executed_positions"][-1] for r in policy.rows])
    from e59_imitation import dump_rows
    dump_rows(dest,**data,case=case["case"],targeted=policy.targeted,cycles=len(logs))
    return str(dest)


def fit(seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    names=[f"ppo{seed}",f"bc{seed}"]
    folders=[OUT/"models"/n for n in names]
    for d in folders:
        d.mkdir(parents=True,exist_ok=True)
    agents=[motion.load(Clone("context_ordinary"),WEIGHTS).cuda() for _ in names]
    opts=[torch.optim.AdamW(a.parameters(),lr=1e-5) for a in agents]
    value=torch.nn.Linear(len(observation_sample()),1).cuda()
    vopt=torch.optim.Adam(value.parameters(),lr=.0003)
    xx,yy=arrays(DIRECT/"offline"/(c["case"]+".npz") for c in TRAIN)
    xx,yy=torch.tensor(xx,device="cuda"),torch.tensor(yy,device="cuda")
    import os
    for epoch in range(N_ROUNDS):
        path=WEIGHTS if not epoch else folders[0]/f"{epoch}.pt"
        chosen=rng.choice(len(TRAIN),24,replace=False)
        tasks=[(TRAIN[j],seed,epoch,i,path) for i,j in enumerate(chosen)]
        # Worker processes are created before accessing any CUDA state in them.
        with ProcessPoolExecutor(min(12,len(os.sched_getaffinity(0))),mp_context=get_context("fork")) as pool:
            paths=list(pool.map(collect,tasks))
        pieces=[]
        for file in paths:
            with np.load(file) as data:
                if "x" in data:
                    pieces.append({k:data[k].copy() for k in ("x","u","lp","ret","teacher")})
        x,u,lp,ret,teacher=[torch.tensor(np.concatenate([r[k] for r in pieces]),device="cuda").float()
                             for k in ("x","u","lp","ret","teacher")]
        with torch.no_grad():
            adv=ret-value(x).flatten()
            adv=(adv-adv.mean())/adv.std().clamp_min(1e-5)
        labeled=torch.where(torch.isfinite(teacher[:,0]))[0]
        for _ in range(3):
            for ix in torch.randperm(len(x),device="cuda").split(128):
                ii=torch.randint(len(xx),(len(ix),),device="cuda")
                for i,(a,opt) in enumerate(zip(agents,opts)):
                    anchor=a.objective(xx[ii],yy[ii])[0]
                    if i==0:
                        mu,_=a.policy(x[ix])
                        logp=torch.distributions.Normal(mu,.20).log_prob(u[ix]).sum(1)
                        ratio=(logp-lp[ix]).exp()
                        loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()+.5*anchor
                    else:
                        jj=labeled[torch.randint(len(labeled),(len(ix),),device="cuda")]
                        loss=a.objective(x[jj],teacher[jj])[0]+.5*anchor
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(a.parameters(),.5);opt.step()
                vl=F.mse_loss(value(x[ix]).flatten(),ret[ix])
                vopt.zero_grad();vl.backward();vopt.step()
        for a,d in zip(agents,folders):
            torch.save(a.state_dict(),d/f"{epoch+1}.pt")
            save(d/"progress.json",dict(round=epoch+1,active_agent_steps=len(x),shared_teacher_labels=len(labeled)))
    for a,d in zip(agents,folders):
        torch.save(a.state_dict(),d/"final.pt")
    for n in names:
        parallel(evaluate,[(n,c,"student") for c in cases()])


def observation_sample():
    with np.load(DIRECT/"offline"/(TRAIN[0]["case"]+".npz")) as data:
        return data["x"][0]


def dispatch(phase):
    if phase=="diagnosis":
        parallel(diagnose,TRAIN[:36])
    elif phase=="frozen":
        parallel(evaluate,[("frozen",c,"student") for c in cases()])
    elif phase.startswith("fit"):
        fit(int(phase[3:]))
    elif phase=="report":
        arms = ["frozen"] + [f"{a}{s}" for s in SEEDS for a in ("bc","ppo")]
        report("student", arms, cases())
        stratified = {}
        for arm in arms:
            rows = [read(OUT/"student"/arm/c["case"]/"result.json") for c in cases()]
            bins = {}
            for low, high in [(0, 15), (15, 40), (40, 81)]:
                group = [r for r in rows if r["captures"] and low <= 80-r["first"] < high]
                bins[f"remaining_{low}_{high}"] = dict(first=len(group),
                    double=sum(r["captures"] == 2 for r in group))
            stratified[arm] = bins
        save(OUT/"reports"/"first_capture_remaining.json", stratified)
