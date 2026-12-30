"""Synthetic, checkpoint-free comparisons against the original S9 hard checks."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

import e87_p4_safety as p4
import e87_safety as original
from solvers.e52_belief import TargetBelief


def obs():
    origin = np.zeros(2)
    scan = SimpleNamespace(angles=np.arange(8)*np.pi/4, ranges=np.full(8, 10.), max_range=10.)
    return SimpleNamespace(agent_id=0, timestamp=2., pose=origin.copy(), velocity=origin.copy(),
                           acceleration=origin.copy(), heading=0., camera_visible_ids=(),
                           belief=TargetBelief(0), peer_messages=(), lidar_scan=scan,
                           local_map=SimpleNamespace(points=np.empty((0, 2))))


def request(x, y=0., **kwargs):
    return p4.Request(np.array([x, y]), **kwargs)


def propose(arm, o, primary, menu, detections=()):
    plan = SimpleNamespace(endpoint=primary.endpoint, duration=primary.duration,
                           pass_through=primary.through)
    car = p4.SafetyCar.__new__(p4.SafetyCar)
    car.i, car.arm, car.controller = 0, arm, object()
    car.planner = Mock(return_value=({0: plan}, None))
    car.planner.goal = np.array([2., 0.])
    with patch.object(p4.sim, 'backups', return_value=iter(menu)):
        _, motion, info = car.propose(o, detections)
    car.planner.assert_called_once()
    json.dumps(info, allow_nan=False)
    return car, motion, info


class FixedSafetyTest(unittest.TestCase):
    def test_identical_menus_and_selection(self):
        o = obs()
        args = o, request(8.), [request(-.8), request(1.), request(.9)]
        reports = [propose(a, *args) for a in p4.ARMS]
        base = reports[0][0].candidates
        for car, selected, info in reports:
            self.assertEqual(len(info['candidates']), 4+p4.DETOUR_BUDGET)
            self.assertEqual(info['first_feasible_index'], 1)
            self.assertEqual(len(car.candidates)+sum(info['rejected'].values()), 11)
            self.assertEqual([c.index for c in base], [c.index for c in car.candidates])
            for ref, c in zip(base, car.candidates):
                np.testing.assert_array_equal(ref.features, c.features)
                np.testing.assert_array_equal(ref.motion, c.motion)
                np.testing.assert_array_equal(c.motion[-1, 1:], 0.)
                self.assertEqual(c.features.shape, (len(p4.FEATURE_NAMES),))
                self.assertEqual(c.f1, c.f2)  # no message
                self.assertIs(car.select(c.index)[0], c.motion)
            self.assertIs(selected, max(car.candidates, key=lambda c:c.score).motion)
            for index in (-1, 0, 11):
                with self.assertRaises(ValueError):
                    car.select(index)
        self.assertEqual(reports[0][2]['selected_index'], 1)
        self.assertEqual(reports[1][2]['selected_index'], 2)

    def test_original_s9_one_request_at_a_time(self):
        # Eliminate early exits only in the reference by isolating each request.
        rng = np.random.default_rng(771)
        reasons = set()
        with patch.object(original, 'alternatives', return_value=()):
            for _ in range(24):
                o = obs()
                o.velocity = rng.uniform(-.45, .45, 2)
                o.local_map.points = rng.uniform(-2., 2., (4, 2))
                o.peer_messages = (SimpleNamespace(timestamp=1.8, pose=rng.uniform(-1.5, 1.5, 2),
                                                    velocity=rng.uniform(-.7, .7, 2)),)
                detections = rng.uniform(-2., 2., (2, 2))
                start = np.stack((o.pose, o.velocity, o.acceleration))
                near = p4.sim.neighbours(detections, o.peer_messages, o.timestamp, ())
                primary, goal = request(.85, .3, through=True), np.array([3., .5])
                boxes = p4.measured_edges(o)
                items, audit = p4.enumerate_candidates('F0', o, detections, primary, goal, [])
                safe = {c.index: c for c in items}
                for row in audit['candidates']:
                    req = p4.Request(np.asarray(row['endpoint']), row['duration'], row['through'])
                    motion, info = original.choose('S9', start, req, p4.SPEED[2], goal, boxes, near, ())
                    reason = next((key for key, n in info['rejected'].items() if n), None)
                    reasons.add(reason)
                    self.assertEqual(info['margin'], audit['margin'])
                    self.assertEqual(row['reason'], reason)
                    self.assertEqual(row['index'] in safe, motion is not None)
                    if motion is not None:
                        np.testing.assert_array_equal(motion, safe[row['index']].motion)
        self.assertEqual(reasons, {None, 'dynamics', 'static', 'vehicles'})

    def test_only_stop_when_all_rejected(self):
        for arm in p4.ARMS:
            car, motion, info = propose(arm, obs(), request(.7), [], np.zeros((1, 2)))
            self.assertIsNone(motion)
            self.assertFalse(car.candidates)
            self.assertEqual(info['choice'], 'reserve')
            self.assertEqual(info['first_feasible_index'], -1)
            self.assertEqual(info['selected_index'], -1)
            self.assertEqual(sum(info['rejected'].values()), len(info['candidates']))

    def test_target_visibility_and_teammate_coverage(self):
        o = obs()
        o.belief.update([(0, [2., 0.])], o.timestamp)
        o.peer_messages = (SimpleNamespace(timestamp=1.8, pose=np.array([1., 2.]),
                                            velocity=np.zeros(2)),)
        args = o, request(.7, .55), [request(.7, -.55), request(-.7)]
        car, _, _ = propose('F2', *args)
        up, down, away = car.candidates[:3]
        self.assertEqual([up.index, down.index, away.index], [0, 1, 2])
        self.assertAlmostEqual(up.f1, down.f1)
        self.assertLess(up.f2, down.f2)
        view = p4.FEATURE_NAMES.index('visibility')
        self.assertGreater(up.features[view], 0.)
        self.assertEqual(away.features[view], 0.)
        # Another target's capture does not switch ranking or alter features.
        o.belief.capture(1)
        changed, _, _ = propose('F2', *args)
        for c, ref in zip(changed.candidates, car.candidates):
            np.testing.assert_array_equal(c.features, ref.features)
        # A stale report tagged as captured cannot attract the pursuer.
        o.belief.captured.add(0)
        empty, _, _ = propose('F2', *args)
        for c in empty.candidates:
            self.assertEqual(c.features[view], 0.)
            self.assertEqual(c.f1, c.f2)


if __name__ == '__main__':
    unittest.main()
