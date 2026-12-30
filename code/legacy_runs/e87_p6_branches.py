"""P6 TRAIN-only paired branch sampler. Call setup_jobs(mode) before fork.

A shard owns 25 starts, identical in both arms. Slot zero is the visiting V2
or V2fix action. The other car keeps its proposal. All subsequent actions use
the same visiting policy on both cars. y3 and y share exactly the same prefix.
Only local observations and menus enter the policy and stratum selection.
"""
import copy
import random
from collections import Counter
from functools import partial

import numpy as np
import torch

import e87_p4_branches as p4
import e87_p5_policy as policy
from e87_p4_branches import ROOT, FEATURE_NAMES, r, s, speed, SEED
from e87_p4_safety import measured_edges, pair_gap, static_gap
from e87_p5_branches import (COUNT, DEV, K, N, ORDER_SEED, REWARD, SAMPLE_SEED,
                             distinct)

MODEL = ROOT.parent / 'parallel5/value/fit/771/model.pt'
ARMS = dict(dynamic='V2', fixed='V2fix')
LONG = ('late', 'late', 'close', 'occluded', 'far', 'hard')
TARGETS = (*LONG, 'initial', 'random', 'random', 'random')
TEAM_NAMES = ('steps', 'live', 'visible', 'overlap', 'complement', 'static_gap', 'vehicle_gap')
_angles = np.arange(8) * (np.pi / 4)
_EXITS = np.column_stack((np.cos(_angles), np.sin(_angles)))
schedule = order = factory = behavior = None
_factories = {}


def setup_jobs(mode):
    global factory, behavior
    if mode not in ARMS:
        raise ValueError('mode must be dynamic or fixed')
    if not _factories:
        _load()
    behavior = ARMS[mode]
    factory = _factories[mode]


def _load():
    global schedule, order
    schedule = r.read(r.PREV / 'schedule.json')
    dev = r.read(DEV)
    assert len(schedule) == len({c['case'] for c in schedule}) == 50050
    assert len(dev) == 120 and len(TARGETS) == COUNT
    excluded = {c['map_hash'] for c in schedule[:50] + dev}
    train = [j for j in range(50, len(schedule)) if schedule[j]['map_hash'] not in excluded]
    assert len(train) == 25 * N
    order = np.random.default_rng(ORDER_SEED).permutation(train)
    ranker = policy._load_v2(MODEL)
    for mode, arm in ARMS.items():
        _factories[mode] = partial(policy.PolicyCar, arm=arm, ranker=ranker)


class _Frames:
    """Forward calls to the actual tracker and record its 9 within-cycle frames."""
    def __init__(self, tracker, frames):
        self.tracker, self.frames, self.tick = tracker, frames, 1

    def step(self, *args, **kwargs):
        frame = self.tracker.step(*args, **kwargs)
        self.frames[self.tick] = frame.visible[0]
        self.tick += 1
        return frame


class Link(s.Experiment):
    """Post-action supervision from the same 10 Hz sensor stream as B2."""
    record = False

    def advance(self, t, p, q, active, events, obs, plans, trackers, beliefs, maps, boxes, rays):
        if not self.record:
            return super().advance(t, p, q, active, events, obs, plans, trackers,
                                   beliefs, maps, boxes, rays)
        live = np.broadcast_to(active, (10, 2)).copy()
        for event in events:
            # Match Link.advance's capture processing at ticks 1 through 9.
            live[max(1, (event['sample'] + 9) // 10):, event['evader']] = False
        frames = np.zeros((10, 2, 2), bool)
        taps = []
        for i, tracker in enumerate(trackers):
            frames[0, i, list(obs[i].camera_visible_ids)] = True
            taps.append(_Frames(tracker, frames[:, i]))
        super().advance(t, p, q, active, events, obs, plans, taps, beliefs, maps, boxes, rays)
        assert all(tap.tick == 10 for tap in taps)
        assert not (frames & ~live[:, None]).any()
        # For each target, score the team's coverage of 8 one-metre exits.
        # Subtract the stronger solo car's aggregate coverage across all targets.
        exits = q[:-1:10, :, None, :] + _EXITS
        delta = exits[:, None] - p[:-1:10, :, None, None, :]
        scores = np.maximum(0., 1. - np.linalg.norm(delta, axis=-1) / 3.)
        scores *= live[:, None, :, None]
        team = scores.max(axis=1).mean(axis=-1).sum(axis=-1)
        solo = scores.mean(axis=-1).sum(axis=-1).max(axis=1)
        # Entries 1..4 in target-seconds. Divide by live for per-target rates.
        # Final two entries are swept surface gaps over the executed second.
        self.metrics = np.array((
            1., live.sum()/10, frames.any(axis=1).sum()/10, frames.all(axis=1).sum()/10,
            np.maximum(0., team - solo).mean(),
            min(static_gap(path, boxes) for path in p.transpose(1, 0, 2)),
            min(pair_gap(p[:, 0], p[:, 1]),
                *(pair_gap(p[:, i], q[:, j]) for i in range(2) for j in range(2))),
        ))


class World(p4.World):
    def __init__(self, case):
        self.boxes, self.state, self.previous = s.load_world(case)
        torch.manual_seed(case['seed'] + SEED*1000)
        net, _ = s.actor(SEED)
        self.cars = [factory(i, case, net) for i in range(2)]
        self.link = Link('B2', {car.i: car.planner for car in self.cars}, case, SEED)
        self.env = s.create_environment(self.boxes, horizon=160, capture_dt=.01, evader_speed=1.5)
        self.opponent = s.DiscEvader(True, evader_speed=1.5, max_acceleration=1.5, depth=8,
                                     simulations=32, window=8, seed=case['seed'], cruise=True)
        self.opponent.prepare(self.env, self.state[:2, 0])
        self.t = 0

    def branch(self, i, index, horizon):
        assert horizon in (3, 5, 6, 7, 8) and self.t + horizon <= 80
        nets = [self.opponent.net, *(c.planner.brain for c in self.cars), self.cars[0].ranker]
        memo = {id(net): net for net in nets}
        if hasattr(self.opponent, '_r_memo'):
            memo[id(self.opponent._r_memo)] = {}
        child = copy.deepcopy(self, memo)
        for car in child.cars:
            if '_expand' in vars(car.controller):
                assert car.controller._expand.__name__ == 'timed'
                del car.controller._expand
                car.planner.bound.discard(car.i)
        child.link.record = True
        child.proposals[i+2] = child.cars[i].select(index)[0]
        total = np.zeros(3)
        team = np.zeros(len(TEAM_NAMES))
        team[-2:] = np.inf
        for step in range(horizon):
            if not child.active().any():
                break
            if step:
                child.plan()
            total += child.execute()
            metrics = child.link.metrics
            team[:-2] += metrics[:-2]
            team[-2:] = np.minimum(team[-2:], metrics[-2:])
            if step < 3:
                short, team3 = total.copy(), team.copy()
        s.verify(child.previous, child.boxes)
        return total, short, team, team3


def subset(w, i, rng):
    options = w.cars[i].candidates
    v2 = max(options, key=lambda c: c.score)
    f2 = max(options, key=lambda c: c.f2)
    assert w.proposals[i+2] is v2.motion
    choices = []
    for c in (v2, f2, max(options, key=lambda c: c.f1), options[0], *rng.permutation(options)):
        if all(distinct(c, prev) for prev in choices):
            choices.append(c)
            if len(choices) == K:
                break
    return choices, f2


def label(w, i, choices, horizon):
    x = np.zeros((K, len(FEATURE_NAMES)), np.float32)
    valid = np.zeros(K, bool)
    outcomes = np.zeros((K, 3), np.float32)
    outcomes3 = np.zeros_like(outcomes)
    team = np.zeros((K, len(TEAM_NAMES)), np.float32)
    team3 = np.zeros_like(team)
    state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    for j, c in enumerate(choices):
        x[j], valid[j] = c.features, True
        try:
            outcomes[j], outcomes3[j], team[j], team3[j] = w.branch(i, c.index, horizon)
        finally:
            torch.set_rng_state(state[0])
            np.random.set_state(state[1])
            random.setstate(state[2])
    return dict(x=x, valid=valid, outcomes=outcomes, y=outcomes @ REWARD, team=team,
                outcomes3=outcomes3, y3=outcomes3 @ REWARD, team3=team3)


def strata(w, i, brakes):
    """Use local, pre-action evidence. Occlusion is a measured geometry proxy."""
    if not w.t:
        return {'initial'}
    flags = {'random'}
    if w.t > 50:
        flags.add('late')
    car, o = w.cars[i], w.obs[i]
    options = car.candidates
    x = options[0].features
    if x[30] and x[32] >= 10.:
        flags.add('far')
    if brakes >= 2:
        flags.add('braking')
    if min(c.static_gap for c in options) < .2 or car._audit['rejected']['static']:
        flags.add('wall')
    if min(c.vehicle_gap for c in options) < .35 or car._audit['rejected']['vehicles']:
        flags.add('traffic')
    if flags.intersection(('wall', 'traffic', 'braking')):
        flags.add('hard')
    for tid, track in o.belief.tracks.items():
        age = o.timestamp - track.timestamp
        if tid in o.belief.captured or not 0 <= age <= 2.:
            continue
        if tid in o.camera_visible_ids:
            if np.linalg.norm(track.position - o.pose) <= 2.:
                flags.add('close')
        else:
            target = track.position + age*track.velocity
            if static_gap(np.stack((o.pose, target)), measured_edges(o), radius=.05) <= 0:
                flags.add('occluded')
    return flags


def choose(w, need, brakes, attempt, due, rng):
    """Two complete visits for scarce slots. Log any replacements explicitly."""
    slots = [q for q in need if need[q] and w.t >= due[q] and (q not in LONG or w.t <= 75)]
    if not slots:
        return None
    found = []
    for i in rng.permutation(2).tolist():
        if len(w.cars[i].candidates) < 2:
            continue
        flags = strata(w, i, brakes[i])
        match = next((q for q in slots if q in flags), None)
        if not match and (attempt < 2 or not w.t):
            continue
        choices, f2 = subset(w, i, rng)
        if len(choices) < 2:
            continue
        quota = match or slots[0]
        priority = (bool(match), -slots.index(quota), 'braking' in flags)
        found.append((priority, i, quota, match or 'random_fallback', flags, choices, f2))
    return max(found, key=lambda v: v[0], default=None)


@torch.inference_mode()
def sample(k):
    if factory is None or not 0 <= k < N:
        raise ValueError('call setup_jobs(mode) and supply an in-range shard id')
    rng = np.random.default_rng(SAMPLE_SEED + k)
    need = Counter(TARGETS)
    rows = []
    # Same nominal horizon for corresponding slots in both arms. Truncate
    # only against the episode boundary or at early termination.
    horizons = {q: rng.integers(5, 9, size=n) for q, n in need.items() if q in LONG}
    random_times = [int(rng.integers(a, b)) for a, b in ((2, 10), (11, 20), (21, 36))]
    for attempt, j in enumerate(order[k::N]):
        case = r.resolve(schedule[j])
        due = dict(initial=0, random=random_times[3-need['random']] if need['random'] else 80,
                   late=51, close=1, occluded=5, far=21, hard=21)
        if attempt >= 2:
            due = {q: (21 if q in LONG and attempt == 2 else 1) for q in due}
            due['initial'] = 0
        with speed.fast():
            w = World(case)
            brakes = [0, 0]
            while w.active().any() and w.t <= (77 if need['random'] or need['initial'] else 75):
                w.plan()
                pick = choose(w, need, brakes, attempt, due, rng)
                if pick:
                    _, i, quota, kind, flags, choices, f2 = pick
                    horizon = min(int(horizons[quota][need[quota]-1]), 80-w.t) if quota in LONG else 3
                    data = label(w, i, choices, horizon)
                    rows.append(dict(**data, maps=case['map_hash'], case=case['case'], ego=i,
                                     cycle=w.t, stratum=kind, quota=quota, behavior=behavior,
                                     horizon=horizon, disagree=distinct(choices[0], f2),
                                     f2_index=f2.index, v2_index=choices[0].index,
                                     flags=','.join(sorted(flags)), brakes=brakes[i],
                                     captured=len(w.obs[i].belief.captured)))
                    need[quota] -= 1
                    if len(rows) == COUNT:
                        assert len({(a['case'], a['cycle']) for a in rows}) == COUNT
                        return {q: np.stack([row[q] for row in rows]) for q in rows[0]}
                    if quota == 'random' and need[quota] and attempt < 2:
                        due[quota] = random_times[3-need[quota]]
                    elif quota == 'late':
                        due[quota] = w.t + 3
                if not w.t and need['initial'] and sum(need.values()) == 1:
                    break
                brakes = [brakes[i] + 1 if w.proposals[i+2] is None else 0 for i in range(2)]
                w.execute()
    raise RuntimeError(f'only {len(rows)} eligible decisions in shard {k}')
