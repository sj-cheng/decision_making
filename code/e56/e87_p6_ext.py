"""Independent E87 external evaluations with the common P4 executor and audit."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
from pathlib import Path
import random
import time
from unittest.mock import patch
import torch
import e87_p5_eval as p5
import e87_p4_train as train
import e87_p6_nte as nte
from e87_r_maps import BASE

ev, r = p5.ev, p5.r
ROOT = p5.P4.parent/'parallel6/external'
EV = ROOT/'eval'
PANELS = dict(development=p5.PANELS['development'], holdout=ROOT.parent/'holdout/verified.json')
BUDGETS = dict(A5F16=16, A5F=32, A5F64=64, A5R=32)
OTHERS = ('A1C','A2C','A4M')


def weight(arm, seed):
    if arm in BUDGETS:
        return p5.policy('A5F', seed)
    assert arm in OTHERS and seed == 771
    folder = p5.P4/'titan'
    ck = r.read(folder/f'{arm}_30000.json')
    path = folder/ck['path']
    assert ck['seed'] == seed and ck['previous_steps'] < 30000 <= ck['steps']
    assert ck['sha256'] == r.sha(path)
    assert ck['manifest'] == r.sha(folder/'train'/arm/'manifest.json')
    return path


def setup(ctx, arm, w, digest):
    net = ev.network(arm, w)
    agents = {}
    def factory(i, seed):
        if arm in BUDGETS:
            build = None
            if arm == 'A5R':
                from e87_p6_nte_repair import Factory
                build = Factory()
            agents[i] = nte.Policy(net, seed*1000+i, BUDGETS[arm], build)
        else:
            agents[i] = train.policy(arm, net, seed*1000+i, -1.)
        return agents[i]
    method = r.Method(arm, 'p6', factory, digest)
    class Car(r._cars(ev.sim, method, ev.SEED)):
        def propose(self, obs, detections):
            plan, track, info = super().propose(obs, detections)
            if arm in BUDGETS:
                info['nte'] = agents[self.i].stats
            return plan, track, info
    ctx.enter_context(patch.object(ev.sim, 'actor', lambda seed: (None,digest)))
    ctx.enter_context(patch.object(ev.sim, 'Pursuer', Car))


def one(job):
    with patch.object(ev, 'SEED', job[-1]), patch.object(ev, 'ROOT', ROOT), patch.object(ev, 'setup', setup):
        return ev.run(job[:-1])


def jobs(panel, arms, seeds, plan):
    cases = r.read(PANELS[panel])
    assert len(cases) == len({c['case'] for c in cases}) > 0
    if panel == 'development':
        assert len(cases) == 120
    else:
        assert len(cases) == 10*len({c['map_hash'] for c in cases})
    for c in cases:
        assert r.sha(BASE/c['path']) == c['sha']
    random.Random(876006).shuffle(cases)
    files = p5.script_versions()
    for a in arms:
        files.update(train.sources('A5F' if a in BUDGETS else a))
    for f in ['e87_p6_ext.py','e87_p6_nte.py','../e49/e49_rules.py'] + (
            ['e87_p6_nte_repair.py'] if 'A5R' in arms else []):
        files[f] = r.sha(Path(f))
    schedule = [(panel,seed,a) for seed in seeds for a in arms if seed == 771 or a in BUDGETS]
    assert len(set(schedule)) == len(schedule) > 0
    paths = {k:weight(k[2],k[1]) for k in schedule}
    weights = {p5.name(k):r.sha(w) for k,w in paths.items()}
    rev = p5.fixed(plan, dict(protocol='P4-disc-5Hz', radius=.3, seconds=80, capture_hz=100,
          files=files, panels={panel:r.sha(PANELS[panel])}, matrix=[list(k) for k in schedule],
          counts={p5.name(k):len(cases) for k in schedule}, weights=weights,
          simulations={a:BUDGETS[a] for a in arms if a in BUDGETS}))
    groups = []
    for k,w in paths.items():
        _, seed, a = k
        g = p5.name(k)
        folder = EV/g
        folder.mkdir(exist_ok=True)
        meta = dict(panel=panel,seed=seed,arm=a,weight=weights[g],ranker=None,plan=rev)
        sha = p5.fixed(folder/'manifest.json', meta)
        groups.append((g,a,w,weights[g],sha,seed))
    return [(g,a,c,w,md,sha,seed) for c in cases for g,a,w,md,sha,seed in groups]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag')
    ap.add_argument('panel', choices=PANELS)
    ap.add_argument('arms', nargs='+', choices=(*BUDGETS,*OTHERS))
    ap.add_argument('--seeds', nargs='+', type=int, choices=p5.SEEDS, default=[771])
    ap.add_argument('--workers', type=int, choices=range(1,11), default=10)
    args = ap.parse_args()
    assert args.tag.isidentifier()
    stage = ROOT/args.tag
    stage.mkdir(parents=True, exist_ok=True)
    EV.mkdir(exist_ok=True)
    lock = (ROOT/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks = jobs(args.panel,args.arms,args.seeds,stage/'plan.json')
    counts = Counter(j[0] for j in tasks)
    scores = {g:Counter() for g in counts}
    start = time.time()
    def status():
        r.write(stage/'progress.json', dict(time=time.time(),start=start,total=len(tasks),
              workers=args.workers,completed=sum(s['games'] for s in scores.values()),scores=scores))
    status()
    print(time.ctime(),len(tasks),'games',counts,flush=True)
    nte.base.warmup()
    if 'A5R' in args.arms:
        from e87_p6_nte_repair import warmup
        warmup()
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('fork')) as pool:
        futures = {pool.submit(one,job):job for job in tasks}
        for f in as_completed(futures):
            g,a,*_ = futures[f]
            try:
                arm,out = f.result()
            except Exception:
                for t in futures:
                    t.cancel()
                print('failed',g,futures[f][2]['case'],flush=True)
                raise
            assert a == arm
            scores[g].update(out)
            if scores[g]['games'] == counts[g]:
                r.write(EV/g/'scores.json',{a:scores[g]})
                print(time.ctime(),g,scores[g],flush=True)
            status()
    assert all(scores[g]['games'] == n for g,n in counts.items())
    r.write(stage/'scores.json',scores)
    print(time.ctime(),'complete',len(tasks),flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
