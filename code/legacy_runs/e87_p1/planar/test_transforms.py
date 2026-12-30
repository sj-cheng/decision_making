"""Array conversion tests only. Do not instantiate or execute external policies."""
from dataclasses import replace
import unittest

import numpy as np

from e87_p1.api import LocalView, Track
from e87_p1.planar.bridge import command, peer_estimate, visible_target
from e87_p1.dacoop.adapter import encode, FieldInput, local_field, parameters
from e87_p1.psto.adapter import actor_inputs, decode, heatmap, proximity


def observation():
    empty = np.empty((0, 2))
    return LocalView(0, 1., [1., 2.], [0., .5], [0., 0.], 0.,
                     np.arange(256)*np.pi/128, np.full(256, 10.), empty, empty,
                     Track(1, .8, [1., 2.1], [0., 1.]),
                     (Track(0, .8, [1., 2.1], [0., 0.]), Track(1, .9, [1., 5.], [0., 0.])), ())


class SharedInputTest(unittest.TestCase):
    def test_local_tracks_and_capture(self):
        obs = observation()
        self.assertEqual(visible_target(obs).id, 1)
        self.assertIsNone(visible_target(replace(obs, captured=(1,))))
        self.assertIsNone(local_field(replace(obs, captured=(1,))))

    def test_delayed_peer(self):
        obs = observation()
        np.testing.assert_allclose(peer_estimate(obs)[0], [1., 2.3])
        self.assertIsNone(peer_estimate(replace(obs, time=2.)))

    def test_kinematics(self):
        obs = observation()
        cmd = command(obs, np.array([0., 4.]))
        end_velocity = (15.*(cmd.endpoint-obs.position)/cmd.duration - 7.*obs.velocity
                        - cmd.duration*obs.acceleration)/8.
        np.testing.assert_allclose(end_velocity, [0., 1.125])
        self.assertTrue(cmd.through)
        self.assertEqual(cmd.duration, 2.)
        with self.assertRaises(ValueError):
            command(obs, [np.nan, 0.])


class DacoopInputTest(unittest.TestCase):
    def test_feature_order(self):
        obs = replace(observation(), points=np.array([[1.3, 2.], [2., 2.]]))
        features = encode(local_field(obs))
        np.testing.assert_allclose(features, [.02, 0., .2, .5, 0., .02, .5, 2., 0.], atol=1e-6)

    def test_perception_mask(self):
        field = FieldInput(np.array([500., 0.]), None, np.array([2000., 0.]), np.pi/2)
        np.testing.assert_allclose(encode(field), [2., 0., .1, -.5, 0., 2., 0., 2., 0.])

    def test_action_parameters(self):
        self.assertEqual(parameters(0), (1e6, 0.))
        self.assertEqual(parameters(8), (1e7, 0.))
        self.assertEqual(parameters(23), (1e8, 4000.))
        with self.assertRaises(ValueError):
            parameters(24)


class PstoInputTest(unittest.TestCase):
    def test_world_lidar_to_body(self):
        obs = observation()
        scan = np.full(256, 10.)
        scan[64:66] = [4., 2.]
        image = proximity(obs.scan_angles, scan, np.pi/2)
        self.assertEqual(image.shape, (6, 120))
        np.testing.assert_allclose(image[:, 0], 8.)
        np.testing.assert_allclose(image[:, 1:], 0.)

    def test_signed_peak_current_dominates(self):
        p = np.zeros(2)
        target = np.tile([2., 0.], (11, 1))
        peer = np.tile([4., 0.], (11, 1))
        h = heatmap(p, 0., target, peer)
        self.assertEqual(h[2, 0], 5.)
        self.assertEqual(np.count_nonzero(h), 1)
        target[2] = [0., 1.]
        h = heatmap(p, 0., target, None)
        self.assertAlmostEqual(h[2, 30], 14.25)

    def test_actor_input_contract(self):
        image, state = actor_inputs(replace(observation(), heading=np.pi/2), None, np.array([1., 2.]), .25)
        self.assertEqual(image.shape, (2, 6, 120))
        self.assertLess(image[1].min(), 0.)
        self.assertEqual(image[1].max(), 0.)
        root = np.sqrt(.5)
        np.testing.assert_allclose(state, [root,0.,0.,root,.5,0.,0.,0.,0.,.25,1.,2.,0.], atol=1e-6)

    def test_normalized_action(self):
        body, world = decode([.5, 1.], np.pi/2)
        np.testing.assert_allclose(body, [.8, 0.])
        np.testing.assert_allclose(world, [0., .8], atol=1e-8)
        for value in ([1.1, .1], [0., np.nan]):
            with self.assertRaises(ValueError):
                decode(value, 0.)


if __name__ == '__main__':
    unittest.main()
