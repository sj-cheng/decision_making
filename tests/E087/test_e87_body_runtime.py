"""Integration tests of body execution with the original E49 capture clock."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

from e87_body import advance, create_environment, sensed_cars, neighbours
from e87_body_motion import HZ, SPEED, Request, hold, remainder, reserve, simulator_veto, verify
from solvers.e50_distributed_runtime import make_peer_message

EMPTY = np.empty((0, 2, 2))


def game(distance=.8, boxes=EMPTY):
    env = create_environment(boxes)
    vehicles = [[distance, 0.], [-4., -2.], [0., 0.], [6., 5.]]
    state = np.zeros((env.state_dim, 1))
    state[:8, 0] = np.ravel(vehicles)
    state[env.active_idxs] = 1.
    tracks = [hold(p) for p in vehicles]
    verify(tracks, boxes)
    return env, state, tracks


def positions(tracks):
    return np.stack([t[:HZ+1, 0] for t in tracks], axis=1)


class CaptureTests(unittest.TestCase):
    def test_capture_uses_strict_centre_distance(self):
        for distance, capture in ((.61, True), (.9999, True), (1., False), (1.02, False)):
            with self.subTest(distance=distance):
                env, state, tracks = game(distance)
                state = advance(env, state, positions(tracks))
                self.assertEqual(bool(env.last_capture_events), capture)
                self.assertEqual(env.is_active(state, 0), not capture)
                self.assertTrue(env.is_active(state, 2))

    def test_occluded_nearby_evader(self):
        wall = np.array([[[.39, .41], [-1., 1.]]])
        env, state, tracks = game(boxes=wall)
        state = advance(env, state, positions(tracks))
        self.assertTrue(env.is_active(state, 0))
        self.assertFalse(env.last_capture_events)

    def test_physical_stop_after_capture_happens_once(self):
        env, state, tracks = game(1.14)
        moving = reserve(tracks[0][0], Request(np.array([.59, 0.])), SPEED[0])
        accepted, vetoed = simulator_veto(tracks, [moving, None, None, None], EMPTY, 0)
        self.assertFalse(vetoed)
        state = advance(env, state, positions(accepted))
        self.assertFalse(env.is_active(state, 0))
        event, = env.last_capture_events
        k = event['sample']
        self.assertGreater(k, 0)
        self.assertLess(k, HZ)
        self.assertLess(moving[k, 0, 0], 1.)
        self.assertGreaterEqual(moving[k-1, 0, 0], 1.)
        self.assertAlmostEqual(event['time'], k/HZ)
        self.assertAlmostEqual(state[0, 0], moving[HZ, 0, 0])
        self.assertLess(state[0, 0], moving[k, 0, 0])
        pending = [remainder(t) for t in accepted]
        # P0 may not pass through E0 after its capture.
        pursuit = reserve(pending[2][0], Request(np.array([.8, 0.])), SPEED[2])
        executed, vetoed = simulator_veto(pending, [None, None, pursuit, None], EMPTY, 1)
        self.assertEqual(vetoed, ['P0'])
        state = advance(env, state, positions(executed))
        self.assertFalse(env.last_capture_events)
        self.assertAlmostEqual(state[0, 0], moving[-1, 0, 0])
        self.assertGreater(state[0, 0], .6)
        self.assertFalse(env.is_active(state, 0))


class SensorTests(unittest.TestCase):
    def test_only_recent_camera_velocity_is_used(self):
        recent = SimpleNamespace(position=np.array([1., 0.]),
                                 velocity=np.array([0., -1.]), timestamp=.9)
        old = SimpleNamespace(position=np.array([2., 0.]),
                              velocity=np.array([1., 0.]), timestamp=.6)
        predicted = neighbours([], now=1., camera_tracks=[recent, old])
        self.assertEqual(len(predicted), 1)
        np.testing.assert_allclose(predicted[0], [[1., -.1], [0., -1.]])

    def test_first_disc_return_only(self):
        poses = np.array([[0., 0.], [1., 0.], [2., 0.], [0., 3.]])
        boxes = np.array([[[-1., 1.], [1., 1.1]]])
        np.testing.assert_allclose(sensed_cars(0, poses, boxes), [[1., 0.]])

    def test_extrapolate_only_the_reported_peer(self):
        msg = make_peer_message(1, 1, 0, .8, np.array([1., 0.]), np.array([.5, 0.]), 0.)
        contacts = np.array([[1.1, 0.], [0., 1.]])
        seen = neighbours(contacts, [msg], now=1.)
        self.assertEqual(len(seen), 2)
        np.testing.assert_allclose(seen[0], [[1.1, 0.], [.5, 0.]])
        np.testing.assert_allclose(seen[1], [[0., 1.], [0., 0.]])
        hidden = neighbours(contacts[1:], [msg], now=1.)
        np.testing.assert_allclose(hidden[1], seen[0])


if __name__ == '__main__':
    unittest.main()
