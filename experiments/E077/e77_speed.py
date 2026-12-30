"""E77 matched compute-budget interventions using frozen E76 policies."""
import argparse
import fcntl
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e76_followup as f

e = f.e
from experiment_paths import output as experiment_output

OUT = experiment_output("E077")
ARMS = ('speed_fixed8', 'speed_fixed4', 'speed_random', 'speed_learned')


class AuditedDriver(f.BudgetDriver):
    def __init__(self, case, arm):
        super().__init__(case, arm)
        self.caps = {}
        self.shortlist_ms = {}

    def select(self, obs, pools):
        start = time.perf_counter()
        shortlist = super().select(obs, pools)
        key = (obs.cycle, obs.agent_id)
        if key in self.caps:
            raise ValueError(f'duplicate local root {key}')
        self.caps[key] = self.decision_budgets[self.ctrls[obs.agent_id]]
        self.shortlist_ms[key] = 1000 * (time.perf_counter() - start)
        return shortlist


def episode(stage, arm, case):
    dest = OUT / 'speed' / stage / arm / (case['case'] + '.json')
    if dest.exists():
        e.b.paired_record(dest, case)
        return
    torch.manual_seed(case['seed'])
    policy = AuditedDriver(case, arm)
    tr = e.simulate(case, policy)
    decisions = []
    for step in tr['logs']:
        for aid, motion in step['minco'].items():
            key = (step['cycle'], int(aid))
            cap = policy.caps[key]
            search = step['search'][aid]
            checks = search['evaluations']
            if not (cap in (4, 8) and len(search['root']) <= checks <= cap):
                raise ValueError(f'budget mismatch {case["case"]} {arm} {key} {cap} {checks}')
            if arm in ARMS[:2] and cap != (8 if arm == ARMS[0] else 4):
                raise ValueError(f'fixed policy selected {cap} for {arm}')
            sensor = step['sensor_stats'][aid]
            plan = step['plans'][aid]
            planning = step['coordination']['agent_planning_ms'][aid]
            total = sensor['local_decision_ms'] + planning + sensor['message_ms'] + motion['executor_ms']
            decisions.append(dict(cycle=key[0], agent=key[1], requested=cap, checked=checks,
                viable=len(search['root']), chosen=plan['candidate_id'], endpoint=plan['endpoint'],
                executed_position=step['pursuers'][int(aid)], sense_ms=sensor['local_decision_ms'],
                planning_ms=planning, shortlist_with_gate_ms=policy.shortlist_ms[key],
                messaging_ms=sensor['message_ms'], executor_ms=motion['executor_ms'], total_ms=total))
    if len(decisions) != len(policy.caps) or not decisions:
        raise ValueError(f'incomplete budget audit for {case["case"]}')
    e.save(dest, dict(case=case['case'], layout=case['layout'], seed=case['seed'],
        opponent=e.b.OUT.name, arm=arm, affinity=sorted(os.sched_getaffinity(0)),
        **e.base.geometry.outcome(tr), decisions=decisions))


def batch(task):
    stage, cases, core = task
    os.sched_setaffinity(0, {core})
    torch.set_num_threads(1)
    for index, case in cases:
        order = ARMS[index % len(ARMS):] + ARMS[:index % len(ARMS)]
        for arm in order:
            episode(stage, arm, case)


def report(stage, cases):
    stats = {}
    for arm in ARMS:
        rows = [e.b.paired_record(OUT/'speed'/stage/arm/(case['case']+'.json'), case) for case in cases]
        ds = [d for row in rows for d in row['decisions']]
        elapsed = {k:float(np.percentile([d[k] for d in ds],95)) for k in ds[0] if k.endswith('_ms')}
        stats[arm] = dict(episodes=len(rows), doubles=sum(r['captures']==2 for r in rows),
                          first=sum(r['captures']>0 for r in rows),
                          average_checked=float(np.mean([d['checked'] for d in ds])),
                          high_fraction=float(np.mean([d['requested']==8 for d in ds])), p95=elapsed)
    if not stats[ARMS[0]]['average_checked'] > stats[ARMS[1]]['average_checked']:
        raise ValueError('higher fixed budget failed to increase actual checks')
    e.save(OUT/'speed'/stage/'report.json', stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['smoke','development','blind','timing'])
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args()
    cores = sorted(os.sched_getaffinity(0))
    if not 1 <= args.workers <= 32:
        parser.error('workers must be between 1 and 32')
    split = 'blind' if args.stage in ('blind','timing') else 'development'
    cases = e.read(OUT/split/'cases.json')
    if len(cases) != 200 or len({c['case'] for c in cases}) != 200:
        raise ValueError(f'{split} must contain 200 unique cases')
    if args.stage == 'smoke':
        cases = cases[:2]
    # In timing mode, each case's four methods run sequentially on one core.
    # Comparator order rotates across cases to spread thermal and load effects.
    slots = min(args.workers, len(cores), len(cases))
    indexed = list(enumerate(cases))
    tasks = [(args.stage, indexed[i::slots], cores[i]) for i in range(slots)]
    folder = OUT/'speed'/args.stage
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'run.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if (folder/'report.json').exists():
            return
        with ProcessPoolExecutor(slots) as pool:
            list(pool.map(batch, tasks))
        report(args.stage, cases)


if __name__ == '__main__':
    main()
