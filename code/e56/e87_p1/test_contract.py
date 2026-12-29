"""Pure contract and geometry tests. No policy inference or simulator runs."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np

from e87_p1.api import Command, local_view
from e87_p1.evaluation import Method
from e87_p1.planar.test_transforms import observation
from e87_p1.rmappo import features
from e87_p1.voronoi import aim, edge_midpoint


class Contract(unittest.TestCase):
    def test_missing_learned_artifact_fails(self):
        with self.assertRaises(ValueError):
            Method('untrained', 'v1', lambda i, s: None)
        with self.assertRaises(ValueError):
            Method('../invalid', 'v1', None)

    def test_bad_motion(self):
        for endpoint in ([0., np.nan], [1.], [0., 1., 2.]):
            with self.assertRaises(ValueError):
                Command(endpoint)
        with self.assertRaises(ValueError):
            Command([1., 0.], duration=.1)

    def test_snapshot_does_not_expose_world(self):
        original = observation()
        position = original.position.copy()
        msg = SimpleNamespace(sender_id=1, timestamp=.8, pose=np.zeros(2), velocity=np.ones(2))
        camera = SimpleNamespace(timestamp=1., position=np.ones(2), velocity=np.zeros(2))
        obs = SimpleNamespace(agent_id=0, timestamp=1., pose=position,
                              velocity=original.velocity, acceleration=original.acceleration, heading=0.,
                              peer_messages=(msg,), belief=SimpleNamespace(tracks={0:camera, 1:camera}, captured={0}),
                              lidar_scan=SimpleNamespace(angles=original.scan_angles, ranges=original.scan_ranges),
                              local_map=SimpleNamespace(points=original.points), world='unavailable')
        view = local_view(obs, original.detections)
        self.assertFalse(hasattr(view, 'world'))
        self.assertEqual([t.id for t in view.targets], [1])
        self.assertEqual(view.peer.time, .8)
        position[0] = 42.
        self.assertEqual(view.position[0], 1.)
        with self.assertRaises(ValueError):
            view.peer.position[0] = 2.

    def test_actor_feature_slots(self):
        view = observation()
        a = features(view)
        self.assertEqual(a.shape, (296,))
        self.assertEqual(a.dtype, np.float32)
        empty = features(replace(view, peer=None, targets=(), captured=(0,)))
        np.testing.assert_array_equal(empty[267:269], [1, 0])
        np.testing.assert_array_equal(empty[269:], 0.)

    def test_shared_edge_clips_by_third_site(self):
        p, q = np.zeros(2), np.array([2., 0.])
        # The third site y=2 restricts the bisector x=1 to y in [-9,1].
        np.testing.assert_allclose(edge_midpoint(p, q, [np.array([0., 2.])]), [1., -4.])
        np.testing.assert_allclose(edge_midpoint(p, q, []), [1., 0.])

    def test_non_neighbour_fallback(self):
        p, q = np.zeros(2), np.array([2., 0.])
        peer = np.array([1., 0.])
        self.assertIsNone(edge_midpoint(p, q, [peer]))
        np.testing.assert_allclose(aim(p, peer, {0:q}), q)
        self.assertIsNone(aim(p, peer, {}))
