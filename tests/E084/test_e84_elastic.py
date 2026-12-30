from concurrent.futures import Future
from pathlib import Path
import sys
import unittest

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E084"))

from e84_elastic import Lane, dispatch


class FakePool:
    def submit(self, fn, *args):
        f = Future()
        f.set_result(fn(*args))
        return f


class SchedulingTests(unittest.TestCase):
    def test_release_and_cap(self):
        lanes = dict(train=Lane(1), test=Lane(1))
        pool, running = FakePool(), {}
        jobs = [lane.submit(abs, -i) for lane, n in zip(lanes.values(), (4, 12)) for i in range(n)]
        dispatch(lanes, pool, running, 0)
        self.assertFalse(running)
        dispatch(lanes, pool, running, 8)
        self.assertEqual([v.busy for v in lanes.values()], [4, 4])
        dispatch(lanes, pool, running, 8)
        self.assertEqual([v.busy for v in lanes.values()], [0, 8])
        dispatch(lanes, pool, running, 8)
        self.assertFalse(running)
        self.assertEqual([f.result(timeout=0) for f in jobs], list(range(4)) + list(range(12)))

    def test_weights_then_shrink_without_cancel(self):
        lanes = dict(train=Lane(3), test=Lane(1))
        running = {}
        for v in lanes.values():
            for i in range(10):
                v.submit(abs, -i)
        dispatch(lanes, FakePool(), running, 8)
        self.assertEqual([v.busy for v in lanes.values()], [6, 2])
        dispatch(lanes, FakePool(), running, 3)
        self.assertEqual(len(running), 3)
        self.assertEqual(sum(len(v.waiting) for v in lanes.values()), 9)
