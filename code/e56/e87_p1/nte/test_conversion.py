"""Synthetic unit and shape checks. No NTE search or E87 simulation."""
from dataclasses import replace
import unittest

import numpy as np

from e87_p1.api import LocalView, Track
from e87_p1.nte import decode, encode
from e87_p1.nte.author import extract_action, search_root


def view():
    return LocalView(
        agent_id=0, time=2., position=np.array([3., -2.]), velocity=np.array([.1, .3]),
        acceleration=np.array([.2, -.1]), heading=.5,
        scan_angles=np.arange(256)*2.*np.pi/256, scan_ranges=np.full(256, 10.),
        points=np.array([[2., -3.]]), detections=np.array([[5., -2.]]),
        peer=Track(id=1, time=1.8, position=np.array([1., 2.]), velocity=np.array([.4, .5])),
        targets=(Track(id=0, time=1.9, position=np.array([4., -1.]), velocity=np.array([.1, .8])),
                 Track(id=1, time=1.7, position=np.array([3., -5.]), velocity=np.zeros(2))),
        captured=(1,))


class ConversionTests(unittest.TestCase):
    def test_relative_neighbour_sets_and_independent_storage(self):
        x = view()
        obs = encode(x)
        np.testing.assert_allclose(obs.attackers, [[1., 1., 0., .5, .1]])
        np.testing.assert_allclose(obs.defenders, [[-2., 4., .3, .2, .2]])
        np.testing.assert_allclose(obs.contacts, [[2., 0.]])
        np.testing.assert_allclose(obs.static_points, [[-1., -1.]])
        self.assertEqual(obs.captured_ids, (1,))
        self.assertFalse(np.shares_memory(x.position, obs.position))

    def test_missing_tracks_do_not_get_placeholder_agents(self):
        obs = encode(replace(view(), targets=(), peer=None))
        self.assertEqual(obs.attackers.shape, (0, 5))
        self.assertEqual(obs.defenders.shape, (0, 5))
        self.assertEqual(obs.contacts.shape, (1, 2))

    def test_future_track_rejected(self):
        x = view()
        with self.assertRaises(ValueError):
            encode(replace(x, peer=replace(x.peer, time=2.1)))

    def test_endpoint_inverse_and_speed_limit(self):
        x = view()
        for a in (np.zeros(2), np.array([.1, -.1]), np.array([.9, 1.2])):
            command = decode(x, a)
            self.assertTrue(command.through)
            self.assertEqual(command.duration, 2.)
            terminal = (15.*(command.endpoint-x.position)/2. - 7.*x.velocity - 2.*x.acceleration)/8.
            expected = x.velocity + 2.*a
            expected *= min(1., 1.125/np.linalg.norm(expected))
            np.testing.assert_allclose(terminal, expected)

    def test_masked_root_and_ego_turn(self):
        state, turn = search_root(encode(view()))
        self.assertEqual(turn, 2)
        self.assertEqual(state.shape, (27, 1))
        robots = state[:24].reshape(4, 6)
        np.testing.assert_allclose(robots[0], [4., -1., .1, .8, .1, 1.])
        np.testing.assert_allclose(robots[1], [0., 0., 0., 0., 0., -1.])
        np.testing.assert_allclose(robots[2], [3., -2., .1, .3, 0., 1.])
        np.testing.assert_allclose(robots[3], [1., 2., .4, .5, .2, 1.])
        np.testing.assert_allclose(state[24:, 0], [2., .2, -.1])
        state, turn = search_root(encode(replace(view(), agent_id=1, targets=(), peer=None)))
        self.assertEqual(turn, 3)
        np.testing.assert_array_equal(state[:24].reshape(4, 6)[:, 5], [0., -1., 0., 1.])

    def test_joint_action_extraction(self):
        action = np.arange(8.) / 10.
        np.testing.assert_allclose(extract_action(action, 2), [.4, .5])
        np.testing.assert_allclose(extract_action(action[:, None], 3), [.6, .7])
        with self.assertRaises(ValueError):
            extract_action(action, 1)
        with self.assertRaises(ValueError):
            extract_action(action[:4], 2)

    def test_bad_actions_rejected(self):
        for a in ([np.nan, 0.], [1.1, 1.1], [1., 0., 0., 0.]):
            with self.assertRaises(ValueError):
                decode(view(), a)


if __name__ == '__main__':
    unittest.main()
