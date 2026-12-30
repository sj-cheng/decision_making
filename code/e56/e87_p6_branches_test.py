"""CPU smoke test against e87_body.play with the actual P5 factory."""
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
import torch
import e87_p6_branches as b


@torch.inference_mode()
def check(mode):
    b.setup_jobs(mode)
    case = b.r.resolve(b.schedule[b.order[0]])
    with b.speed.fast(), patch.object(b.s, 'Pursuer', b.policy.build(b.ARMS[mode], b.MODEL)):
        ref, logs, arrays = b.s.play(case, b.SEED, 5)
    with b.speed.fast():
        w = b.World(case)
        totals = np.zeros(3)
        for step in range(5):
            w.plan()
            if not step:
                choices, _ = b.subset(w, 0, np.random.default_rng(1))
                data = b.label(w, 0, choices[:1], 5)
                assert data['valid'].tolist() == [True, False, False, False]
                assert w.t == 0
                np.testing.assert_array_equal(data['y'], data['outcomes'] @ b.REWARD)
                np.testing.assert_array_equal(data['y3'], data['outcomes3'] @ b.REWARD)
            tracks, vetoes = b.s.simulator_veto(w.previous, w.proposals, w.boxes, w.t)
            np.testing.assert_array_equal(np.stack([t[:101] for t in tracks], 1),
                                          arrays['history'][step*100:step*100+101])
            assert vetoes == logs[step]['vetoed']
            totals += w.execute()
            if step in (2, 4):
                suffix = '3' if step == 2 else ''
                np.testing.assert_allclose(totals, data['outcomes'+suffix][0], atol=1e-6)
                assert data['team'+suffix][0, 0] == step + 1
        gaps = ref['gaps']
        static = min(gaps['static'][name] for name in ('P0', 'P1'))
        vehicle = min(v for key, v in gaps['pairs'].items() if 'P' in key)
        np.testing.assert_allclose(data['team'][0, -2:], [static, vehicle], atol=1e-6)
        print('matched e87_body.play', mode, case['case'], totals, data['team'][0], flush=True)


def check_quota():
    """Exercise short episodes, delayed matching, and missing rare strata."""
    b.setup_jobs('fixed')
    order = b.order
    b.setup_jobs('dynamic')
    assert b.order is order and len(np.unique(order)) == 25 * b.N

    class DummyWorld:
        def __init__(self, case):
            self.t = 0
            self.obs = [SimpleNamespace(belief=SimpleNamespace(captured=set()))] * 2
            choices = [SimpleNamespace(index=i, motion=np.full((101, 1), i),
                                       score=i, f2=i, f1=i) for i in range(4)]
            self.cars = [SimpleNamespace(candidates=choices)] * 2
            self.proposals = [None, None, choices[-1].motion, choices[-1].motion]

        def active(self):
            return np.array([self.t < duration])

        def plan(self):
            pass

        def execute(self):
            self.t += 1

    def strata(w, i, brakes):
        if not w.t:
            return {'initial'}
        flags = {'random', 'hard', 'occluded', 'far'}
        if w.t > 50:
            flags.add('late')
        if available:
            flags.add('close')
        return flags

    with patch.object(b, 'World', DummyWorld), patch.object(b, 'strata', strata), \
         patch.object(b, 'label', lambda *args: {}):
        for duration, available in ((80, True), (42, False), (12, False)):
            d = b.sample(0)
            assert Counter(d['quota']) == Counter(b.TARGETS)
            assert (d['horizon'] > 3).sum() == len(b.LONG) == 6
            if duration == 80:
                assert np.array_equal(d['quota'], d['stratum'])
                assert (d['cycle'][d['quota'] == 'late'] > 50).all()
                assert (d['cycle'][d['horizon'] > 3] > 20).sum() >= 4
            else:
                assert (d['stratum'] == 'random_fallback').sum() >= 3
            print('quota test', duration, d['cycle'], d['stratum'], flush=True)


def check_metrics():
    """Capture at 0.25s. Ticks 0, 1, 2 still have both evaders active."""
    p = np.broadcast_to([[-5., 0.], [5., 0.]], (101, 2, 2))
    q = p + [0., 1.5]
    events = [dict(sample=25, evader=0)]
    obs = [SimpleNamespace(camera_visible_ids=(i,)) for i in range(2)]
    link = b.Link.__new__(b.Link)
    link.record = True

    class Tracker:
        def step(self, j, tick):
            return SimpleNamespace(visible=np.array([[j == 0 and tick < 3, j == 1 or tick >= 3]]))

    def advance(self, t, p, q, active, events, obs, plans, trackers, *unused):
        for tick in range(1, 10):
            for j, tracker in enumerate(trackers):
                tracker.step(j, tick)

    with patch.object(b.s.Experiment, 'advance', advance):
        link.advance(0, p, q, np.ones(2, bool), events, obs, None,
                     [Tracker(), Tracker()], None, None, np.empty((0, 2, 2)), 256)
    solo = np.mean(1. - np.linalg.norm(b._EXITS + [0., 1.5], axis=1) / 3.)
    np.testing.assert_allclose(link.metrics, [1., 1.3, 1.3, .7, .3*solo, 4.7, .9], atol=1e-7)
    print('matched 10 Hz metrics with capture at 0.25s', link.metrics, flush=True)


def check_saved(path):
    """Optional read-only check of a shard produced by the coordinator."""
    with np.load(path, allow_pickle=False) as d:
        valid = d['valid']
        assert valid.shape == (b.COUNT, b.K) and valid.sum(axis=1).min() >= 2
        assert d['x'].shape == (*valid.shape, len(b.FEATURE_NAMES))
        assert Counter(d['quota']) == Counter(b.TARGETS)
        assert len(set(zip(d['case'], d['cycle']))) == b.COUNT
        assert (np.isin(d['quota'], b.LONG) == (d['horizon'] > 3)).all()
        assert (d['cycle'][d['stratum'] == 'late'] > 50).all()
        assert (d['cycle'] + d['horizon'] <= 80).all()
        np.testing.assert_array_equal(d['x'][:, 0, 0], d['v2_index'])
        for suffix in ('', '3'):
            total = d['outcomes'+suffix]
            np.testing.assert_allclose(d['y'+suffix], total @ b.REWARD, atol=1e-6)
            steps, live, visible, overlap, complement, sta, veh = d['team'+suffix][valid].T
            assert (steps >= 1).all() and (live > 0).all() and (live <= 2*steps).all()
            assert (visible <= live).all() and (overlap <= visible).all()
            assert (complement >= 0).all() and (complement <= live).all()
            assert (sta > 0).all() and (veh > 0).all()
        assert (d['team3'][valid][:, 0] <= 3).all()
        assert (d['team3'][valid][:, :5] <= d['team'][valid][:, :5]).all()
        assert (d['team3'][valid][:, 5:] >= d['team'][valid][:, 5:]).all()
        idx = d['horizon'] == 3
        for key in ('outcomes', 'y', 'team'):
            np.testing.assert_array_equal(d[key+'3'][idx], d[key][idx])
        print('verified', path, valid.sum(), d['cycle'], d['stratum'], d['horizon'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.argv[1:]:
        for path in sys.argv[1:]:
            check_saved(path)
        sys.exit()
    check_metrics()
    check_quota()
    for mode in ('dynamic', 'fixed'):
        check(mode)
