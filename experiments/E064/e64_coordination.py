"""Paired decomposition of sensor information and joint search at matched caps."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sys

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E062")]

from e62_followup import cases, motion, play
from e59_search import parallel, read, save, paired
from network_search_positions import outcome
from solvers.e54_joint_search import joint_plans, root_states
from solvers.e54_pursuer_coordination import coordinate

from experiment_paths import output as experiment_output

OUT = experiment_output("E064")
ARMS = ("distributed","pooled_local","pooled_joint","oracle_joint")


class Planner:
    def __init__(self, arm):
        self.arm = arm
        self.audit = []

    def __call__(self, obs, ctrls, world):
        roots = {}
        for i, ctrl in ctrls.items():
            expand = ctrl._expand
            def record(node, deadline, *, keep_prefix=False, original=expand, agent=i):
                original(node, deadline, keep_prefix=keep_prefix)
                if node.depth == 0:
                    roots[agent] = [(c.endpoint.tolist(), c.duration, bool(c.pass_through), int(c.option))
                                    for c in node.children]
            ctrl._expand = record
        try:
            if self.arm.endswith("joint"):
                plans, stats = joint_plans(obs,ctrls,world,team_visits=32)
                depth = max((i for i,n in enumerate(stats["nodes_per_depth"]) if n),default=0)
                visits = stats["simulations"]
            else:
                states = root_states(obs,None) if self.arm=="pooled_local" else obs
                local = [ctrls[i].act(states[i]) for i in range(2)]
                output,stats = coordinate(local,[ctrls[i].last_search for i in range(2)],
                    [obs[i].belief for i in range(2)],mode="belief")
                plans = dict(enumerate(output))
                visits = sum(c.last_search["simulations"] for c in ctrls.values())
                depth = max(c.last_search["max_depth"] for c in ctrls.values())
            evaluations = sum(c.evaluations for c in ctrls.values())
            assert evaluations <= 32 and visits <= 32
            self.audit.append(dict(root_hash=hashlib.sha256(json.dumps(roots,sort_keys=True).encode()).hexdigest(),
                                   roots=[len(roots.get(i,())) for i in range(2)],
                                   visits=visits,evaluations=evaluations,depth=depth))
            return plans,stats
        finally:
            for ctrl in ctrls.values():
                del ctrl._expand


def run(task):
    arm, case = task
    dest = OUT/arm/(case["case"]+".json")
    if dest.exists():
        return
    planner=Planner(arm)
    net=motion.load(motion.Attention(64,2),motion.model_folder("expanded","small",52)/"best.pt")
    trace=play(case,e52_mode="nar",e52_budget=16,e52_depth=8,e52_time_ms=None,nar_override=net,
               pursuer_structure="joint_global" if arm=="oracle_joint" else "coordinated",
               team_planner=planner,search_experiment=SimpleNamespace(measure_team_latency=True))
    save(dest,dict(case=case["case"],seed=case["seed"],opponent=motion.OUT.name,**outcome(trace),
        audit=planner.audit,team_ms=[l["coordination"]["team_decision_ms"] for l in trace["logs"]]))


if __name__=="__main__":
    cs=cases()
    parallel(run,[(a,c) for c in cs for a in ARMS])
    rows={a:[read(OUT/a/(c["case"]+".json")) for c in cs] for a in ARMS}
    matched=sum(l["audit"][0]["root_hash"]==r["audit"][0]["root_hash"]
                for l,r in zip(rows["pooled_local"],rows["pooled_joint"]))
    stats={}
    for arm,ref in zip(ARMS,("distributed","distributed","pooled_local","pooled_joint")):
        rs=rows[arm]
        stats[arm]=dict(reference=ref,**paired(rs,rows[ref]),double=sum(r["captures"]==2 for r in rs),
            first=sum(r["captures"]>0 for r in rs),collisions=sum(r["collisions"] for r in rs),
            capped_seconds=float(np.mean([r["double"] for r in rs])),
            team_p95_ms=float(np.percentile(np.concatenate([r["team_ms"] for r in rs]),95)))
    save(OUT/"report.json",dict(episodes_per_arm=len(cs),matched_first_root_sets=matched,results=stats))
