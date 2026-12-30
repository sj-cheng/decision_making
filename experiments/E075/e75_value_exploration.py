"""E75: independent-layout evaluation of feasible-action value and shortlist exploration."""
import fcntl
import os
from pathlib import Path

import numpy as np
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E074"))

import e74b_value_campaign as campaign

b = campaign.b
a = b.a
from experiment_paths import output as experiment_output

OUT = experiment_output("E075")
ARMS = ('feas','feas_random','feas_uncertain','set','intermediate')


def evaluate(task):
    c, arm, strength = task
    if arm in ('feas','feas_random','feas_uncertain','set'):
        b.evaluate(c,(arm,8 if arm=='set' else 12,b.SEED),directory=OUT)
        return
    dest = OUT/'eval'/arm/(c['case']+'.json')
    if dest.exists():
        return
    stage = 'intermediate' if arm=='intermediate' else 'full'
    p = campaign.Planner(c,'critic',strength=strength,checkpoint=stage)
    tr = b.play(c,p)
    a.save(dest,dict(case=c['case'],layout=c['layout'],seed=c['seed'],opponent=a.base.OUT.name,
                     **a.base.geometry.outcome(tr),eligible=p.compared,local_top_changed=p.changed,strength=strength))


def records(cs,arm):
    folder=({'set':'set_8_741', **{k:f'{k}_12_741' for k in ARMS[:3]}}).get(arm,arm)
    return [b.paired_record(OUT/'eval'/folder/(c['case']+'.json'),c) for c in cs]


def summary(cs,arm,reference):
    rs=records(cs,arm)
    ref=records(cs,reference)
    per_map=[sum(int(r['captures']==2)-int(v['captures']==2)
                 for r,v in zip(rs,ref) if r['layout']==i) for i in range(12)]
    rng=np.random.default_rng(75002)
    # Resample whole layouts; all eight matched spawns stay together.
    ci=np.quantile(rng.choice(np.array(per_map)/8,size=(10000,12)).mean(axis=1),[.025,.975])
    return dict(n=len(rs),double=sum(r['captures']==2 for r in rs),first=sum(r['captures']>0 for r in rs),
                collisions=sum(r['collisions'] for r in rs),reference=reference,paired=a.paired(rs,ref),
                net_doubles_per_map=per_map,map_bootstrap_difference_95=ci.tolist())


class Round:
    def __init__(self):
        seen={c['map_hash'] for c in b.cases()}
        self.cases=b.cases(OUT,75001,12,'e75_m',seen)
        assert len({c['map_hash'] for c in self.cases})==12
        assert not seen.intersection(c['map_hash'] for c in self.cases)
        assert len({(c['case'],c['seed']) for c in self.cases})==96
        a.save(OUT/'protocol.json',dict(layouts=12,starts=96,spawn_seed=75001,opponent=b.OUT.name,horizon=80,
            independent_of='E74_b layouts, development and training cases',cpu=sorted(os.sched_getaffinity(0)),
            parallel_controls=ARMS,control_games=480,final_games=96,search_budget={'set':8,'critics':8,'feasibility':12},
            comparison='same set-8 geometry baseline vs intermediate and fully trained post-MINCO critic',
            intermediate_strength=.3,full_strength='frozen by E74b development stage',
            exploration='top two feasibility candidates fixed; compare third-most-feasible, closest to predicted p=0.5, or uniformly sampled from the remaining indices',
            seed=b.SEED,primary='paired 80s double capture and layout-level paired interval',
            full_training=str(campaign.OUT/'protocol.json')))

    def controls(self,pool,cores):
        def slots():
            status=a.read(campaign.OUT/'status.json')['stage']
            if status in ('full_fit','complete'):
                return cores
            return max(1,cores-2*cores//3)
        tasks=[(c,ARMS[(j+i)%len(ARMS)],.3) for i,c in enumerate(self.cases) for j in range(len(ARMS))]
        campaign.batch(pool,evaluate,tasks,'controls',slots,OUT)
        results={k:summary(self.cases,k,'feas' if k.startswith('feas') else 'set') for k in ARMS}
        results['uncertain_vs_random']=summary(self.cases,'feas_uncertain','feas_random')
        a.save(OUT/'control_report.json',results)

    def finish(self,pool,winner):
        campaign.batch(pool,evaluate,[(c,'trained',winner) for c in self.cases],'trained',directory=OUT)
        report=a.read(OUT/'control_report.json')
        report['trained']=summary(self.cases,'trained','set')
        report['trained_vs_intermediate']=summary(self.cases,'trained','intermediate')
        a.save(OUT/'report.json',report)


if __name__=='__main__':
    campaign.torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with (campaign.OUT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        side=Round()
        # Exercise both new decision paths before releasing the whole pool.
        c=side.cases[0]
        b.play(c,b.Planner(('feas_random',12,b.SEED),c),cycles=2)
        p=campaign.Planner(c,'critic',strength=.3,checkpoint='intermediate')
        b.play(c,p,cycles=2)
        assert p.compared>0
        a.save(OUT/'smoke.json',dict(eligible=p.compared,local_top_changed=p.changed))
        campaign.run(side)
