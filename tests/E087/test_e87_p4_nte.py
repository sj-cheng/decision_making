"""Synthetic checks only. From the repository root run python tests/E087/test_e87_p4_nte.py."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

import e87_ntelocal as pilot
import e87_p4_nte as nte
from e87_body_motion import Request, reserve
from e87_p1.api import LocalView, Track


def view(**kwargs):
    empty = np.empty((0, 2))
    base = LocalView(0, 5., np.zeros(2), np.zeros(2), np.zeros(2), 0.,
                     np.arange(256)*2*np.pi/256, np.full(256, 10.),
                     empty, empty, None, (), ())
    return replace(base, **kwargs)


def target(x):
    return Track(0, 5., np.array([x, 0.]), np.zeros(2))


class Repairs(unittest.TestCase):
    def test_leaf_metadata(self):
        v = view(targets=(target(1.2),), captured=(1,))
        model = nte.Model(v, 1)
        joint = np.zeros((4, 2))
        joint[2, 0] = 1.
        child = model.move(model.top, joint)
        x = nte.leaf_features(child, 2, v)
        np.testing.assert_allclose(x[4:8], [1/1.5, 0., 6/80, 1.])
        self.assertEqual(x[45], 0.)
        self.assertEqual(model.top.s[0, 5], 1.)

    def test_capture_and_retained_body(self):
        joint = np.zeros((4, 2))
        for level in (2, 3):
            model = nte.Model(view(targets=(target(.75),)), level)
            first = model.move(model.top, joint.copy())
            self.assertEqual(first.s[0, 5], -1.)
            self.assertEqual(first.reward, 2.)
            approach = joint.copy()
            approach[2, 0] = 1.
            second = model.move(first, approach)
            self.assertTrue(second.blocked)
            np.testing.assert_array_equal(second.s[0], first.s[0])
            self.assertLess(second.reward, 0.)

    def test_swept_crossing_and_overlap(self):
        # Two 1 m/s bodies exchange places and end a metre apart.
        t = replace(target(1.), velocity=np.array([-1., 0.]))
        v = view(velocity=np.array([1., 0.]), targets=(t,))
        for level in (2, 3):
            model = nte.Model(v, level)
            child = model.move(model.top, np.zeros((4, 2)))
            self.assertTrue(child.blocked)
            self.assertEqual(child.s[0, 5], 1.)
            self.assertLess(child.reward, 0.)
            model = nte.Model(view(targets=(target(.5),)), level)
            child = model.move(model.top, np.zeros((4, 2)))
            self.assertEqual(child.s[0, 5], 1.)
            self.assertLess(child.reward, 0.)

    def test_root_captured_id_and_detection(self):
        joint = np.zeros((4, 2))
        joint[2, 0] = 1.
        for v, expected in ((view(captured=(0,)), False),
                            (view(captured=(0,), detections=np.array([[.75, 0.]])), True),
                            (view(captured=(0,), targets=(target(.75),)), True)):
            model = nte.Model(v, 3)
            child = model.move(model.top, joint)
            self.assertEqual(child.blocked, expected)
            self.assertEqual(child.s[0, 5], -1.)

    def test_first_second_against_executor(self):
        rng = np.random.default_rng(771)
        count = 0
        for k in range(32):
            start = rng.uniform(-.45, .45, (3, 2)) if k else np.zeros((3, 2))
            action = rng.uniform(-1., 1., 2) if k else np.array([1., 0.])
            v = view(position=start[0], velocity=start[1], acceleration=start[2])
            cmd = pilot.decode(v, action)
            tr = reserve(start, Request(cmd.endpoint, cmd.duration, cmd.through), 1.125)
            if tr is None:
                continue
            count += 1
            actual = nte.first_second(*start, action)
            np.testing.assert_allclose(actual[:-2], tr[:101, 0], atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(actual[-3:], tr[100], atol=1.e-12, rtol=0.)
            model = nte.Model(v, 3)
            joint = np.zeros((4, 2))
            joint[2] = action
            child = model.move(model.top, joint)
            np.testing.assert_allclose(np.vstack((child.s[2, :4].reshape(2, 2), child.acc[2])),
                                       tr[100], atol=1.e-12, rtol=0.)
        self.assertGreaterEqual(count, 16)

    def test_pilot_probe_and_budget(self):
        v = view(position=np.array([7.8, 0.]), velocity=np.array([.9, 0.]),
                 targets=(target(8.99),))
        net = nte.Network().eval()
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
        self.assertIs(nte.Supervisor, pilot.Supervisor)
        for level in (1, 2, 3):
            nodes = []
            def record(node, ego, view):
                x = original(node, ego, view)
                nodes.append((node, x))
                return x
            original = nte.leaf_features
            with patch.object(nte, 'leaf_features', record):
                data, cmd = nte.decision(net, v, np.random.default_rng(771000), 0., level)
            self.assertEqual(len(nodes), 32)
            self.assertEqual(data.shape, (60,))
            self.assertEqual(data.dtype, np.float32)
            np.testing.assert_allclose(cmd.endpoint, pilot.decode(v, data[-2:]).endpoint, atol=1e-6)
            captures = 0
            for node, x in nodes:
                self.assertAlmostEqual(x[6], (v.time+node.depth)/80.)
                self.assertTrue(1 <= node.depth <= 5)
                if node.s[0, 5] < 0:
                    captures += 1
                    self.assertEqual(x[7], .5)
                    if level >= 2:
                        self.assertGreaterEqual(np.linalg.norm(node.s[2, :2]-node.s[0, :2]), .6)
            if level == 1:
                self.assertGreater(captures, 0)


if __name__ == '__main__':
    unittest.main()
