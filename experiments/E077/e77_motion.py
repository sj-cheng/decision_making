"""E77. Train four local motion proposals from the same executable E76 teacher menus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e76_networks as e

R = e.reachable
from experiment_paths import output as experiment_output

OUT = experiment_output("E077") / "motion"
ARMS = ('motion_small', 'motion_transformer')
SEEDS = (771, 772, 773)
TAGS = [f'{arm}_{seed}' for arm in ARMS for seed in SEEDS]


def dataset(cases):
    histories, targets, masks = [], [], []
    for case in cases:
        with np.load(e.OUT / 'menus' / (case['case'] + '.npz')) as file:
            for history, menu, n, j in zip(file['h'], file['x'], file['n'], file['teacher']):
                if not 0 <= j < n:
                    continue
                # Candidate displacement, duration and actual feasible pass-through flag.
                candidates = menu[:n, [0, 1, 38, 43]]
                picks = [j]
                distance = np.full(n, np.inf)
                while len(picks) < 4:
                    distance = np.minimum(distance, np.linalg.norm(
                        candidates[:, :2] - candidates[picks[-1], :2], axis=1))
                    if distance.max() < .05:
                        break
                    picks.append(int(distance.argmax()))
                target = np.zeros((4, 4), dtype=np.float32)
                target[:len(picks)] = candidates[picks]
                targets.append(target)
                histories.append(history)
                masks.append(np.arange(4) < len(picks))
    return [torch.from_numpy(np.stack(values)) for values in (histories, targets, masks)]


class Network(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.temporal = arm == 'motion_transformer'
        if self.temporal:
            self.embed = nn.Linear(e.base.STATE_DIM, 128)
            self.position = nn.Parameter(torch.zeros(1, 4, 128))
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(128, 4, 256, dropout=0., batch_first=True), 3)
        else:
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(4 * e.base.STATE_DIM, 192),
                                         nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU())
        self.head = nn.Linear(128, 20)

    def forward(self, h):
        z = self.encoder(self.embed(h) + self.position)[:, -1] if self.temporal else self.encoder(h)
        out = self.head(z).reshape(-1, 4, 5)
        duration = .14 + 1.86 * out[:, :, 2].sigmoid()
        # Enforce a speed-dependent displacement bound. Full MINCO checks still run at execution.
        unit = out[:, :, :2].tanh()
        delta = R.SPEED * duration.unsqueeze(-1) * unit / unit.norm(dim=-1, keepdim=True).clamp_min(1.)
        return delta, duration, out[:, :, 3], out[:, :, 4]


def loss(net, h, target, valid):
    delta, duration, through, logits = net(h)
    pose_error = (delta[:, :, None] - target[:, None, :, :2]).abs().sum(dim=-1)
    time_error = (duration[:, :, None] - target[:, None, :, 2]).abs()
    pass_error = F.softplus(through[:, :, None]) - through[:, :, None] * target[:, None, :, 3]
    error = pose_error + time_error + .25 * pass_error
    best, index = error.min(dim=1)
    coverage = (best * valid).sum() / valid.sum()
    return best[:, 0].mean() + .5 * coverage + .3 * F.cross_entropy(logits, index[:, 0])


def fit(tag):
    if tag not in TAGS:
        raise ValueError(tag)
    path = OUT / 'fits' / (tag + '.json')
    weights = OUT / 'models' / (tag + '.pt')
    if path.exists() and weights.exists():
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3':
        raise RuntimeError('Use physical GPU 3 for E77 training')
    weights.parent.mkdir(parents=True, exist_ok=True)
    arm, seed = tag.rsplit('_', 1)
    torch.manual_seed(int(seed))
    train, valid = [[v.cuda() for v in dataset(cases)]
                    for cases in (e.camp.fit.TRAIN, e.base.VALID)]
    net = Network(arm).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0003)
    best = np.inf
    for step in range(1, 1801):
        ix = torch.randint(len(train[0]), (128,), device='cuda')
        net.train()
        optimizer.zero_grad()
        loss(net, *(v[ix] for v in train)).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if step % 100 == 0:
            net.eval()
            with torch.inference_mode():
                val = sum(float(loss(net, *(v[ix] for v in valid))) * len(ix)
                          for ix in torch.arange(len(valid[0]), device='cuda').split(256)) / len(valid[0])
            if val < best:
                best = val
                e.chunks.atomic(net.state_dict(), weights)
            e.save(OUT / 'training' / (tag + '.json'), dict(step=step, validation=val, best=best))
    e.save(path, dict(best=best, steps=step, train=len(train[0]), valid=len(valid[0])))


class Policy:
    def __init__(self, tag, record=False, intervention=None):
        self.net = Network(tag.rsplit('_', 1)[0])
        self.net.load_state_dict(torch.load(OUT / 'models' / (tag + '.pt'), map_location='cpu', weights_only=True))
        self.net.eval()
        self.memory = [e.base.Memory(), e.base.Memory()]
        self.record = record
        self.intervention = intervention
        self.events = []
        self.applied = False
        self.checks = self.fallbacks = 0

    @torch.inference_mode()
    def act(self, obs, scan, captured):
        mem = self.memory[obs.agent_id]
        mem.add(e.base.local_input(obs, scan, captured), obs.cycle, obs.belief.captured)
        history = mem.sequence(obs.cycle)
        delta, duration, through, logits = [v[0].numpy() for v in self.net(torch.from_numpy(history)[None])]
        order = np.argsort(-logits, kind='stable')
        local = R.LocalSnapshot(obs.local_map)
        feasible = []
        key = (obs.cycle, obs.agent_id)
        intervene = self.intervention is not None and self.intervention[:2] == key
        for j in order:
            self.checks += 1
            motion = R.evaluate_minco_endpoint(obs.pose, obs.pose + delta[j], duration=float(duration[j]),
                start_velocity=obs.velocity, start_acceleration=obs.acceleration, max_speed=R.SPEED,
                max_acceleration=R.ACC, proxy=obs.local_map, continuous_speed=True,
                continuous_acceleration=True, pass_through=bool(through[j] >= 0))
            if motion['feasible'] and local.path_safe(motion['positions']):
                feasible.append(int(j))
                if not self.record and not intervene:
                    break
        pick = feasible[0] if feasible else int(order[0])
        if not feasible:
            self.fallbacks += 1
        if self.record and feasible:
            motions = {j:np.r_[delta[j], duration[j], int(through[j] >= 0)] for j in feasible}
            distinct = {}
            for j, motion in motions.items():
                if not any(np.allclose(motion, old, atol=1e-6, rtol=0) for old in distinct.values()):
                    distinct[j] = motion
            if len(distinct) > 1:
                self.events.append((key, history.copy(), obs.pose.copy(), distinct))
        if intervene:
            _, _, pick, ref_history, ref_action = self.intervention
            np.testing.assert_allclose(history, ref_history, atol=1e-6, rtol=0)
            actual = np.r_[delta[pick], duration[pick], int(through[pick] >= 0)]
            np.testing.assert_allclose(actual, ref_action, atol=1e-6, rtol=0)
            assert pick in feasible and pick != feasible[0]
            self.applied = True
        return R.LocalPlan(obs.agent_id, obs.pose + delta[pick], delta[pick], 0., 0, -1, True,
                           float(duration[pick]), bool(through[pick] >= 0))


def load_policy(arm, seed):
    tag = f'{arm}_{seed}'
    if tag not in TAGS:
        raise ValueError(tag)
    return Policy(tag)


def diagnose(job):
    case, tag = job
    path = OUT / 'diagnosis' / tag / (case['case'] + '.json')
    if path.exists() and e.read(path).get('version') == 2:
        return
    p = Policy(tag, record=True)
    trace = e.simulate(case, p, direct=True)
    result = e.base.geometry.outcome(trace)
    row = dict(version=2, case=case['case'], tag=tag, policy=type(p).__name__, baseline=result,
               eligible_decisions=len(p.events), checks=p.checks, fallback_decisions=p.fallbacks,
               alternatives=[])
    if p.events:
        key, history, pose, motions = p.events[np.random.default_rng(case['seed'] + 770).integers(len(p.events))]
        cycle, agent = key
        def executed(run):
            step = run['logs'][cycle]
            assert step['cycle'] == cycle
            return (np.asarray(step['pursuers'][agent]) - pose).tolist()
        first, *alternatives = motions
        row.update(cycle=int(cycle), agent=int(agent), baseline_slot=first,
                   baseline_motion=motions[first].tolist(), baseline_executed_delta=executed(trace))
        for j in alternatives:
            q = Policy(tag, intervention=(*key, j, history, motions[j]))
            branch = e.simulate(case, q, direct=True)
            assert q.applied
            row['alternatives'].append(dict(slot=j, motion=motions[j].tolist(), executed_delta=executed(branch),
                                            **e.base.geometry.outcome(branch)))
    e.save(path, row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='cmd', required=True)
    training = commands.add_parser('fit')
    training.add_argument('tag', choices=TAGS)
    diagnostic = commands.add_parser('diagnose')
    diagnostic.add_argument('--tag', choices=TAGS, default=TAGS[0])
    diagnostic.add_argument('--workers', type=int, required=True)
    diagnostic.add_argument('--count', type=int, default=160)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cmd == 'fit':
        fit(args.tag)
    else:
        cases = e.camp.fit.TRAIN
        if not 1 <= args.count <= len(cases):
            raise ValueError('count must fit the training split')
        # Same deterministic subset across arms.
        inds = np.random.default_rng(770).permutation(len(cases))[:args.count]
        with ProcessPoolExecutor(min(args.workers, len(inds), len(os.sched_getaffinity(0)))) as pool:
            list(pool.map(diagnose, [(cases[i], args.tag) for i in inds]))
