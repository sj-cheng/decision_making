"""P5 training-only branch collection. Call setup_jobs before forking workers.

Even shards visit F2 states, odd shards V1. Slot zero is the action taken by
the visiting policy. All continuations replan with that policy for both cars.
The horizon is the allowed seconds including the initial action, ending early
if the game ends. Neither the strata nor the horizon are policy inputs.
"""
import copy
import random
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import e87_p4_branches as p4
from e87_p4_branches import ROOT, FEATURE_NAMES, r, s, speed
from e87_p4_value import load_ranker

OUT = ROOT.parent / 'parallel5' / 'value'
MODEL = ROOT / 'value/fit/model.pt'
DEV = ROOT / 'development/verified.json'
N, COUNT, K = 2000, 10, 4
ORDER_SEED, SAMPLE_SEED = 875771, 875900
REWARD = np.array([5., -.5, .2], np.float32)
TARGETS = ('initial', 'late', 'late', 'contested', 'dynamic',
           'lost', 'lost', 'wall', 'open', 'random')
HARD = ('contested', 'dynamic', 'lost', 'late', 'wall')
schedule = order = ranker = None


def setup_jobs():
    global schedule, order, ranker
    schedule = r.read(r.PREV / 'schedule.json')
    dev = r.read(DEV)
    assert len(schedule) == len({c['case'] for c in schedule}) == 50050
    assert len(dev) == 120 and len(TARGETS) == COUNT
    excluded = {c['map_hash'] for c in schedule[:50] + dev}
    train = [j for j in range(50, len(schedule)) if schedule[j]['map_hash'] not in excluded]
    assert len(train) == 50000
    order = np.random.default_rng(ORDER_SEED).permutation(train)
    ranker = load_ranker(MODEL)
    (OUT / 'parts').mkdir(parents=True, exist_ok=True)


class World(p4.World):
    def __init__(self, case, behavior):
        super().__init__(case)
        self.behavior = behavior

    def plan(self):
        super().plan()
        self.winners = {}
        # P4's evader sees the pre-action observations, never the proposals.
        # Only replace the local reservation, retaining the original B2 plan.
        for i, car in enumerate(self.cars):
            options = car.candidates
            if not options:
                continue
            f2 = max(options, key=lambda c: c.f2)
            scores = ranker(torch.from_numpy(np.stack([c.features for c in options])))
            if not torch.isfinite(scores).all():
                raise ValueError('nonfinite V1 score')
            v1 = options[int(scores.argmax())]
            self.winners[i] = f2, v1
            if self.behavior == 'V1':
                self.proposals[i + 2] = car.select(v1.index)[0]

    def branch(self, i, index, horizon=3):
        if horizon == 3:
            return super().branch(i, index)
        # Same clone and controller rebinding as P4, with a longer rollout.
        assert 5 <= horizon <= 8 and self.t + horizon <= 80
        nets = [self.opponent.net, *(c.planner.brain for c in self.cars)]
        memo = {id(net): net for net in nets}
        if hasattr(self.opponent, '_r_memo'):
            memo[id(self.opponent._r_memo)] = {}
        child = copy.deepcopy(self, memo)
        for car in child.cars:
            if '_expand' in vars(car.controller):
                assert car.controller._expand.__name__ == 'timed'
                del car.controller._expand
                car.planner.bound.discard(car.i)
        child.proposals[i + 2] = child.cars[i].select(index)[0]
        total = child.execute()
        for _ in range(horizon - 1):
            if not child.active().any():
                break
            child.plan()
            total += child.execute()
        s.verify(child.previous, child.boxes)
        return total


def distinct(a, b):
    # Duplicated menu entries can describe the same executed one-second path.
    return a is not b and np.max(np.abs(a.motion[:101, 0] - b.motion[:101, 0])) > 1e-5


def subset(w, i, rng):
    options = w.cars[i].candidates
    f2, v1 = w.winners[i]
    first = (f2, v1) if w.behavior == 'F2' else (v1, f2)
    chosen = []
    for c in (*first, max(options, key=lambda c: c.f1), options[0], *rng.permutation(options)):
        if all(distinct(c, prev) for prev in chosen):
            chosen.append(c)
            if len(chosen) == K:
                break
    return chosen


def label(w, i, choices, horizon):
    x = np.zeros((K, len(FEATURE_NAMES)), np.float32)
    valid = np.zeros(K, bool)
    outcomes = np.zeros((K, 3), np.float32)
    state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    for j, c in enumerate(choices):
        x[j] = c.features
        valid[j] = True
        try:
            outcomes[j] = w.branch(i, c.index, horizon)
        finally:
            torch.set_rng_state(state[0])
            np.random.set_state(state[1])
            random.setstate(state[2])
    return dict(x=x, valid=valid, outcomes=outcomes, y=outcomes @ REWARD)


def strata(w, i, seen):
    """Sampling flags use the local menu and observations before any branch."""
    if w.t == 0:
        return {'initial'}
    car = w.cars[i]
    options = car.candidates
    flags = {'random'}
    if w.t > 50:
        flags.add('late')
    # B2 always delivers a peer packet. Loss here means loss of target contact.
    if not w.obs[i].camera_visible_ids and seen - w.obs[i].belief.captured:
        flags.add('lost')
    gap = min(c.static_gap for c in options)
    traffic = min(c.vehicle_gap for c in options)
    if gap < .35:
        flags.add('wall')
    if traffic < .35 or car._audit['rejected']['vehicles']:
        flags.add('dynamic')
    if gap > .5 and traffic > 1. and 'dynamic' not in flags:
        flags.add('open')
    # Proximity to the peer's constant-velocity extrapolation, not its action.
    x = options[0].features
    if x[30] and min(x[32], min(c.features[33] for c in options)) < 2.:
        flags.add('contested')
    return flags


def choose(w, seen, need, rng, relaxed):
    candidates = []
    for i in rng.permutation(2).tolist():
        if len(w.cars[i].candidates) < 2:
            continue
        flags = strata(w, i, seen[i])
        kind = next((q for q in need if need[q] and q in flags), None)
        if kind is None and not relaxed:
            continue
        choices = subset(w, i, rng)
        if len(choices) < 2:
            continue
        disagree = distinct(*w.winners[i])
        # Match an outstanding stratum before taking an arbitrary fallback.
        priority = (kind is not None, disagree, kind != 'random')
        candidates.append((priority, i, kind or 'random_fallback', choices, disagree))
    return max(candidates, key=lambda row: row[0], default=None)


@torch.inference_mode()
def sample(k):
    rng = np.random.default_rng(SAMPLE_SEED + k)
    behavior = ('F2', 'V1')[k % 2]
    need = Counter(TARGETS)
    rows = []
    extended = 0
    # Each shard owns 25 disjoint starts. Reserve two slots for late decisions
    # on the first visit and one on the second. Then accept any eligible state.
    for attempt, j in enumerate(order[k::N]):
        case = r.resolve(schedule[j])
        with speed.fast():
            w = World(case, behavior)
            seen = [set(), set()]
            due = 0 if need['initial'] or attempt >= 2 else int(rng.integers(1, 5))
            while w.t <= 77 and w.active().any():
                w.plan()
                for i in range(2):
                    seen[i].update(w.obs[i].camera_visible_ids)
                reserve = min(need['late'], max(0, 2 - attempt)) if w.t <= 50 else 0
                if w.t >= due and len(rows) < COUNT - reserve:
                    pick = choose(w, seen, need, rng, relaxed=attempt > 0 or w.t >= 35)
                    if not pick and w.t == 0 and need['initial'] and attempt < 2:
                        break
                    if pick:
                        _, i, kind, choices, disagree = pick
                        # Prefer genuine policy disagreements but retain controls.
                        if disagree or not w.t or w.t >= due + 3 or attempt or rng.random() < .25:
                            horizon = 3
                            if kind in HARD and extended < 2 and w.t <= 75 and (disagree or w.t > 30):
                                horizon = int(rng.integers(5, min(8, 80 - w.t) + 1))
                                extended += 1
                            data = label(w, i, choices, horizon)
                            f2, v1 = w.winners[i]
                            rows.append(dict(**data, maps=case['map_hash'], case=case['case'],
                                             ego=i, cycle=w.t, stratum=kind if w.t else 'initial',
                                             behavior=behavior,
                                             horizon=horizon, disagree=disagree, f2_index=f2.index,
                                             v1_index=v1.index))
                            if len(rows) == COUNT:
                                return {q: np.stack([row[q] for row in rows]) for q in rows[0]}
                            if kind in need:
                                need[kind] -= 1
                            due = w.t + int(rng.integers(2, 6)) if attempt < 2 else w.t + 1
                w.execute()
    raise RuntimeError(f'only {len(rows)} eligible decisions in shard {k}')


def collect(k):
    if order is None or not 0 <= k < N:
        raise ValueError('call setup_jobs() and supply an in-range shard id')
    dst = OUT / 'parts' / f'{k:04}.npz'
    if not dst.exists():
        data = sample(k)
        tmp = NamedTemporaryFile(dir=dst.parent, suffix='.tmp', delete=False)
        try:
            with tmp as f:
                np.savez_compressed(f, **data)
            Path(tmp.name).replace(dst)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    with np.load(dst, allow_pickle=False) as f:
        assert f['x'].shape == (COUNT, K, len(FEATURE_NAMES))
        assert f['valid'].sum(1).min() >= 2
        assert (f['behavior'] == ('F2', 'V1')[k % 2]).all()
        assert (f['cycle'] + f['horizon'] <= 80).all()
        return int(f['valid'].sum())
