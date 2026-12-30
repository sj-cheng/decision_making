"""E74_b: transfer of early pruning, paired value supervision and fusion ablations."""
import copy
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.ndimage import label
from torch.nn import functional as F
import e74a_dual as a

OUT = a.OUT.parents[1] / 'e74_b' / a.OUT.name
SCRATCH = Path('/tmp') / f'e74b-{os.getuid()}'
SEED = 741
FROZEN = [(arm, budget, SEED) for budget in (8, 12)
          for arm in ('reuse', 'old_rank', 'set', 'feas', 'set_feas')]
FROZEN += [(arm, budget, seed) for arm, budget in [('set', 8), ('feas', 12)] for seed in (742, 743)]
FROZEN += [(arm, 12, SEED) for arm in ('value', 'feas_uncertain', 'feas_value', 'dual')]
NEW = [(arm, 12, SEED) for arm in ('expanded', 'feas_expanded')]
TIMED = [('reuse', 8, SEED), ('set', 8, SEED), ('set_feas', 8, SEED),
         ('old_rank', 12, SEED), ('feas', 12, SEED), ('feas_expanded', 12, SEED)]


def name(spec):
    return '_'.join(map(str, spec))


def map_key(boxes):
    return hashlib.sha256(np.asarray(boxes, dtype='<f8').tobytes()).hexdigest()


def make_layout(rng, template):
    sizes = np.diff(np.array(template), axis=-1)[:, :, 0]
    # Preserve obstacle dimensions; require corridors and connected free space for a disk.
    axis = np.arange(-8.7, 8.71, .3)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1)
    for _ in range(100):
        placed = []
        for size in sizes:
            for _ in range(1000):
                center = rng.uniform(-8.25 + size/2, 8.25 - size/2)
                box = np.stack((center-size/2, center+size/2), axis=-1)
                if all(np.any((box[:, 0] > b[:, 1]+.85) | (box[:, 1] < b[:, 0]-.85)) for b in placed):
                    placed.append(box)
                    break
            else:
                break
        if len(placed) != len(sizes):
            continue
        free = np.ones(grid.shape[:2], bool)
        for b in placed:
            free &= ~np.all((grid >= b[:, 0]-.3) & (grid <= b[:, 1]+.3), axis=-1)
        if label(free)[1] == 1:
            return np.stack(placed)
    raise ValueError('layout generation exhausted')


def cases(directory=OUT, spawn_seed=7402001, n_layouts=8, prefix='m', excluded=(), starts_per_layout=8):
    path = directory/'cases.json'
    if path.exists():
        return a.read(path)
    rng = np.random.default_rng(spawn_seed)
    templates = {}
    for c in a.read(a.OUT/'cases.json'):
        world = a.read(Path(c['path']))
        templates[map_key(world['map'])] = world
    seen = set(templates) | set(excluded)
    for c in a.base.TRAIN + a.base.VALID:
        seen.add(map_key(a.read(Path(c['path']))['map']))
    result = []
    sources = list(templates.values())
    for i in range(n_layouts):
        world = copy.deepcopy(sources[i % len(sources)])
        boxes = make_layout(rng, world['map'])
        key = map_key(boxes)
        assert key not in seen
        seen.add(key)
        world['map'] = boxes.tolist()
        for j in range(starts_per_layout):
            points = []
            while len(points) < 4:
                p = rng.uniform(-8.7, 8.7, 2)
                if a.last.old._legal(p, boxes + np.array([-.3, .3])) and all(
                    np.linalg.norm(p-q) >= (3 if k < 2 <= len(points) else 2) for k,q in enumerate(points)
                ):
                    points.append(p)
            world['worlds'][0]['initial'][:8] = np.ravel(points).tolist()
            case = f'{prefix}{i:02}_s{j:02}'
            dest = directory/'worlds'/(case+'.json')
            a.save(dest, world)
            result.append(dict(case=case, layout=i, map_hash=key, path=str(dest), seed=int(rng.integers(2**30))))
    assert len(result) == starts_per_layout*n_layouts
    a.save(path, result)
    return result


class Planner(a.Planner):
    def __init__(self, spec, case):
        arm, budget, seed = spec
        super().__init__('old_rank' if arm == 'old_rank' else 'reuse', budget, case)
        self.arm_name = arm
        keys = {'set_feas': ('set','feas'), 'feas_uncertain': ('feas',), 'feas_random': ('feas',),
                'feas_value': ('feas','value'), 'dual': ('feas','value'),
                'feas_expanded': ('feas','expanded')}.get(arm, (arm,))
        for key in keys:
            if key in ('reuse', 'old_rank'):
                continue
            width = 34 if key == 'set' else 40
            net = a.Scorer(width, key == 'set')
            file = a.OUT/(f'set_1.0_300_{seed}.pt' if key == 'set' else f'{key}_{seed}.pt')
            if key == 'expanded':
                file = OUT/f'expanded_{seed}.pt'
            net.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
            self.nets[key] = net.eval()
        self.measurements = []

    @torch.inference_mode()
    def select(self, obs, pools):
        if not self.nets:
            return super().select(obs, pools)
        self.ctrls[obs.agent_id].high_simulations = self.budget
        shortlist = []
        for opt, pts in pools:
            if opt == 3 or len(pts) <= 3:
                shortlist.append((opt, pts))
                continue
            x = torch.from_numpy(np.stack([a.features(obs,p,opt,self.ctrls[obs.agent_id].duration) for p in pts]))[None]
            score = torch.zeros(len(pts))
            for key, net in self.nets.items():
                if key == 'feas':
                    chance = net(x)[0].sigmoid()
                    score += chance.clamp_min(.001).log()
                else:
                    score += net(x[:,:,:34] if key == 'set' else x)[0]
            order = score.argsort(descending=True, stable=True).tolist()
            if self.arm_name in ('feas_uncertain','dual'):
                order[2] = min(order[2:], key=lambda i: abs(float(chance[i])-.5))
            elif self.arm_name == 'feas_random':
                order[2] = int(self.rng.choice(order[2:]))
            shortlist.append((opt, [pts[i] for i in order[:3]]))
        return shortlist

    def __call__(self, obs, ctrls, world):
        plans, stats = super().__call__(obs, ctrls, world)
        for ctrl in ctrls.values():
            checked = ctrl.last_search['evaluations']
            viable = len(ctrl.last_search['root'])
            expected = getattr(self, 'decision_budgets', {}).get(ctrl, self.budget)
            assert viable <= checked <= expected and ctrl.high_simulations == expected
            self.measurements.append([checked, viable])
        return plans, stats


def play(case, planner, **extra):
    cfg = a.base.settings()
    cfg.update(team_planner=planner, search_experiment=planner.driver, **extra)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=SCRATCH) as tmp:
        return a.base.geometry.old.play_with_opponent(case, Path(tmp), **cfg)


def evaluate(case, spec, folder='eval', directory=OUT):
    path = directory/folder/name(spec)/(case['case']+'.json')
    if path.exists():
        return
    p = Planner(spec, case)
    tr = play(case, p)
    latency = []
    for step in tr['logs']:
        for i, motion in step['minco'].items():
            s = step['sensor_stats'][i]
            latency.append(s['local_decision_ms'] + s['message_ms'] + motion['executor_ms'] +
                           step['coordination']['agent_planning_ms'][i])
    assert len(latency) == len(p.measurements)
    a.save(path, dict(case=case['case'], seed=case['seed'], opponent=a.base.OUT.name, layout=case['layout'], **a.base.geometry.outcome(tr),
                      checks=p.measurements, latency=latency, core=sorted(os.sched_getaffinity(0))))


def collect(case):
    dest = OUT/'labels'/(case['case']+'.npz')
    if dest.exists():
        return
    sampler = a.Sampler(case)
    sampler.offset = (case['seed']+2) % 5
    trace = play(case, sampler)
    first = a.base.geometry.outcome(trace)['first']
    groups = defaultdict(list)
    for diff, pair in sampler.choices:
        groups[(pair[0]['t'] >= first, diff)].append(pair)
    for group in groups.values():
        sampler.rng.shuffle(group)
    selected = []
    cycles = set()
    while len(selected) < 6:
        added = False
        for group in groups.values():
            while group and group[-1][0]['t'] in cycles:
                group.pop()
            if group and len(selected) < 6:
                pair = group.pop()
                selected.append(pair)
                cycles.add(pair[0]['t'])
                added = True
        if not added:
            break
    pairs, outcomes = [], []
    for actions in selected:
        result = []
        for action in actions:
            replay = a.Sampler(case, action)
            tr = play(case, replay)
            assert replay.applied
            r = a.base.geometry.outcome(tr)
            result.append([r['captures'], r['first'], r['double']])
        outcomes.append(result)
        pairs.append([action['x'] for action in actions])
    a.base.dump_rows(dest, pairs=np.array(pairs,np.float32).reshape(-1,2,40),
                     outcomes=np.array(outcomes,np.float32).reshape(-1,2,3),
                     cycles=np.array([p[0]['t'] for p in selected]), first=first)


def training_data(split):
    pairs, outcomes = [], []
    for root in (a.OUT, OUT):
        for c in split:
            with np.load(root/'labels'/(c['case']+'.npz')) as f:
                pairs.append(f['pairs'])
                outcomes.append(f['outcomes'])
    p = torch.from_numpy(np.concatenate(pairs)).cuda()
    o = torch.from_numpy(np.concatenate(outcomes)).cuda()
    u = o[:,:,0] + .005*(80-torch.where(o[:,:,0]==2,o[:,:,2],o[:,:,1]))
    keep = u[:,0] != u[:,1]
    return p[keep], (u[keep,0] > u[keep,1]).float()


def train():
    x,y = training_data(a.base.TRAIN)
    vx,vy = training_data(a.base.VALID)
    scores = {}
    for seed in a.SEEDS:
        torch.manual_seed(seed)
        net = a.Scorer(40).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.0004)
        def loss(px,py):
            z = net(px)
            return F.binary_cross_entropy_with_logits(z[:,0]-z[:,1], py)
        best = float('inf')
        for step in range(600):
            ix = torch.randint(len(x), (128,), device='cuda')
            opt.zero_grad()
            loss(x[ix],y[ix]).backward()
            opt.step()
            if (step+1) % 50 == 0:
                with torch.no_grad():
                    v = float(loss(vx,vy))
                if v < best:
                    best = v
                    tmp = OUT/f'expanded_{seed}.tmp'
                    torch.save(net.state_dict(), tmp)
                    tmp.replace(OUT/f'expanded_{seed}.pt')
        scores[seed] = best
    a.save(OUT/'training.json', dict(train_pairs=len(x), valid_pairs=len(vx), validation_bce=scores))


def timed(case):
    arms = TIMED.copy()
    # Within each spawn all variants execute sequentially on the same pinned worker.
    offset = (2*case['layout']+int(case['case'][-2:])) % len(arms)
    for spec in arms[offset:] + arms[:offset]:
        evaluate(case, spec, 'timing')


def pin(cores):
    os.sched_setaffinity(0, {cores.get()})
    torch.set_num_threads(1)


def paired_record(path, case):
    row = a.read(path)
    if row['case'] != case['case'] or ('layout' in case and row['layout'] != case['layout']):
        raise ValueError(f'case or layout mismatch: {path}')
    for field, value in [('seed', case['seed']), ('opponent', a.base.OUT.name)]:
        if field in row and row[field] != value:
            raise ValueError(f'{field} mismatch: {path}')
        row.setdefault(field, value)
    return row


def report(cs):
    def rows(spec, folder='eval', cases=cs):
        return [paired_record(OUT/folder/name(spec)/(c['case']+'.json'),c) for c in cases]
    result = {}
    for spec in FROZEN+NEW:
        rs = rows(spec)
        checks = np.concatenate([r['checks'] for r in rs])
        result[name(spec)] = dict(double=sum(r['captures']==2 for r in rs), first=sum(r['captures']>0 for r in rs),
            collisions=sum(r['collisions'] for r in rs), mean_checked=float(checks[:,0].mean()),
            mean_feasible=float(checks[:,1].mean()), vs_old=a.paired(rs,rows(('old_rank',spec[1],SEED))),
            double_per_map=[sum(r['captures']==2 for r in rs if r['layout']==i) for i in range(8)])
        if spec in TIMED:
            rr = rows(spec,'timing',[c for c in cs if c['case'][-2:] in ('00','01')])
            result[name(spec)]['single_car_p95_ms'] = float(np.percentile(np.concatenate([r['latency'] for r in rr]),95))
    a.save(OUT/'report.json', result)


def run():
    cs = cases()
    fits = a.base.TRAIN + a.base.VALID
    assert not ({c['case'] for c in a.base.TRAIN} & {c['case'] for c in a.base.VALID})
    cores = sorted(os.sched_getaffinity(0))
    a.save(OUT/'protocol.json', dict(layouts=8, starts=64, seed=7402001, arms=[name(s) for s in FROZEN+NEW],
           timing=[name(s) for s in TIMED], timing_starts=16, evaluation_games=len(cs)*(len(FROZEN)+len(NEW)),
           train_starts=len(a.base.TRAIN), valid_starts=len(a.base.VALID), cores=cores,
           primary=['set_8 vs old_rank_8','feas_12 vs old_rank_12','set_feas vs both components at matched budget'],
           value_ablation='Budget 12, seed 741. Original labels vs expanded, feasibility, value, uncertainty slot.',
           labels='Original E74a pairs + up to 6 pairs at distinct cycles per start, offset shifted by two. Same optimiser and updates.',
           latency='Matched spawn and worker core, rotated method order; shared server. 80 simulated seconds.'))
    ctx = mp.get_context('fork')
    q = ctx.Queue()
    for c in cores:
        q.put(c)
    # Warm shared simulation/JIT caches before forking the pool.
    for arm in [('old_rank',12,SEED), ('dual',12,SEED), ('set_feas',8,SEED)]:
        play(cs[0], Planner(arm,cs[0]), cycles=2)
    a.save(OUT/'smoke.json', dict(cycles=2, arms=['old_rank','dual','set_feas']))
    completed = Counter()
    def progress():
        a.save(OUT/'progress.json',dict(completed=completed, workers=len(cores)))
    progress()
    with ProcessPoolExecutor(len(cores), initializer=pin, initargs=(q,), mp_context=ctx) as pool:
        futures = {}
        jobs = [(c, s) for c in cs for s in FROZEN]
        for i,(c,s) in enumerate(jobs):
            if i < len(fits):
                futures[pool.submit(collect, fits[i])] = 'label_starts'
            futures[pool.submit(evaluate,c,s)] = 'frozen_eval'
        extra = []
        for job in as_completed(futures):
            job.result()
            completed[futures[job]] += 1
            progress()
            if futures[job]=='label_starts' and completed['label_starts']==len(fits):
                if not (OUT/'training.json').exists():
                    subprocess.run([sys.executable,__file__,'train'],check=True)
                for c in cs:
                    for s in NEW:
                        extra.append(pool.submit(evaluate,c,s))
        for job in as_completed(extra):
            job.result()
            completed['expanded_eval'] += 1
            progress()
        for job in as_completed([pool.submit(timed,c) for c in cs if c['case'][-2:] in ('00','01')]):
            job.result()
            completed['timing_starts'] += 1
            progress()
    report(cs)


if __name__ == '__main__':
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[-1] == 'train':
        train()
    else:
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
