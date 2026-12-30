"""Small deterministic tests of footprint-aware local motion and veto logic."""
from pathlib import Path
import sys
import unittest

import numpy as np

CODE = Path(__file__).resolve().parents[2] / "code"
sys.path[:0] = [str(CODE), str(CODE / "legacy_runs")]
from e87_body_motion import (
    ACCEL, BUFFER, HZ, SPEED, Request, hold, local_proposal, remainder, reserve,
    simulator_veto, verify,
)
from solvers.disc_geometry import pair_gap, static_gap


EMPTY = np.empty((0, 2, 2))
WALL_AHEAD = np.array([[[.9, 1.1], [-.1, .1]]])


def fleet(p0=(0, 0), p1=(3, 0)):
    return [hold(x) for x in ((-6, -6), (6, 6), p0, p1)]


def request(x=1., y=0., **options):
    return Request(np.array([x, y], dtype=float), **options)


class ReservationTests(unittest.TestCase):
    def test_braking_tail_is_continuous_and_padded_at_rest(self):
        start = hold([0, 0])[0]
        track = reserve(start, request(.8), SPEED[2])
        self.assertIsNotNone(track)
        self.assertGreater(len(track), HZ + 1)
        np.testing.assert_allclose(track[0], start, atol=1e-10)
        self.assertGreater(track[HZ, 1, 0], 0.)
        self.assertGreater(track[-1, 0, 0], track[HZ, 0, 0])
        np.testing.assert_array_equal(track[-1, 1:], 0.)
        for column, limit in ((1, SPEED[2]), (2, ACCEL)):
            magnitudes = np.linalg.norm(track[:, column], axis=1)
            slopes = np.linalg.norm(np.diff(track[:, column-1], axis=0), axis=1) * HZ
            self.assertLessEqual(magnitudes.max(), limit + 1e-8)
            self.assertLessEqual(slopes.max(), limit + 1e-8)
        tail = remainder(track)
        n = len(track) - HZ
        np.testing.assert_array_equal(tail[:n], track[HZ:])
        self.assertEqual(len(tail), HZ + 1)
        np.testing.assert_array_equal(remainder(tail), hold(track[-1, 0]))

    def test_stationary_hold_and_pass_through(self):
        start = hold([0, 0])
        np.testing.assert_array_equal(remainder(start), start)
        np.testing.assert_array_equal(reserve(start[0], request(0), SPEED[2]), start)
        track = reserve(start[0], request(1., through=True), SPEED[2])
        self.assertIsNotNone(track)
        self.assertGreater(track[HZ, 1, 0], 0.)
        np.testing.assert_array_equal(track[-1, 1:], 0.)

    def test_infeasible_dynamics_are_rejected(self):
        start = hold([0, 0])[0]
        for req, speed in ((request(3.), SPEED[2]), (request(1.), .5),
                           (request(.1, through=True, duration=.8), SPEED[2])):
            with self.subTest(req=req, speed=speed):
                self.assertIsNone(reserve(start, req, speed))

    def test_verify_rejects_kinematic_violations_and_missing_stop(self):
        for sample, column, value in ((10, 1, SPEED[2] + .01), (10, 2, ACCEL + .01),
                                      (-1, 1, .01), (-1, 2, .01), (0, 0, np.nan)):
            with self.subTest(sample=sample, column=column, value=value):
                tracks = fleet()
                tracks[2][sample, column, 0] = value
                with self.assertRaises(ValueError):
                    verify(tracks, EMPTY)

    def test_reject_illegal_spawn(self):
        for tracks, boxes in ((fleet(p1=(.59, 0)), EMPTY),
                              (fleet(p0=(-6, -5.5)), EMPTY),
                              (fleet(p0=(0, 9.71)), EMPTY),
                              (fleet(p0=(.65, 0)), WALL_AHEAD)):
            with self.subTest(p0=tracks[2][0, 0], p1=tracks[3][0, 0]):
                with self.assertRaises(ValueError):
                    verify(tracks, boxes)


class LocalMotionTests(unittest.TestCase):
    def test_simultaneous_opposite_starts_pass_without_global_veto(self):
        for separation in (.7, .9, 1.4, 2., 4.):
            with self.subTest(separation=separation):
                previous = fleet((-separation / 2, 0.), (separation / 2, 0.))
                goals = {2: np.array([2.5, 0.]), 3: np.array([-2.5, 0.])}
                for cycle in range(10):
                    proposals = [None] * 4
                    for i, goal in goals.items():
                        start = previous[i][0]
                        neighbour = previous[5-i][0]
                        delta = goal - start[0]
                        option = Request(start[0] + delta / max(1., np.linalg.norm(delta)))
                        proposals[i], _ = local_proposal(
                            start, option, SPEED[i], goal, EMPTY, [(neighbour[0], neighbour[1])])
                    accepted, vetoed = simulator_veto(previous, proposals, EMPTY, cycle)
                    self.assertFalse(vetoed)
                    previous = [remainder(t) for t in accepted]
                for i, goal in goals.items():
                    np.testing.assert_allclose(previous[i][0, 0], goal, atol=.05)

    def test_recovery_keeps_the_next_start_inside_the_search_domain(self):
        start = hold([8.8, 0.])[0]
        proposal, log = local_proposal(start, request(9.8), SPEED[2],
                                       np.array([9., 0.]), EMPTY, [])
        self.assertGreater(log['rejected']['static'], 0)
        self.assertTrue(proposal is None or np.max(np.abs(proposal[:, 0])) <= 9.)

    def propose(self, boxes=EMPTY, neighbours=(), backups=()):
        req = request()
        return local_proposal(hold([0, 0])[0], req, SPEED[2], req.endpoint,
                              boxes, neighbours, backups)

    def test_local_policy_and_backup_precedence(self):
        _, log = self.propose()
        self.assertEqual(log['choice'], 'policy')
        track, log = self.propose(WALL_AHEAD, backups=[request(0., .8)])
        self.assertEqual(log['choice'], 'search')
        self.assertGreaterEqual(static_gap(track[:, 0], WALL_AHEAD), BUFFER)

    def test_local_obstacle_beyond_first_second(self):
        raw = reserve(hold([0, 0])[0], request(), SPEED[2])
        self.assertGreater(static_gap(raw[:HZ+1, 0], WALL_AHEAD), BUFFER)
        self.assertLess(static_gap(raw[:, 0], WALL_AHEAD), 0.)
        track, log = self.propose(WALL_AHEAD)
        self.assertEqual(log['choice'], 'avoid')
        self.assertGreater(log['rejected']['static'], 0)
        self.assertGreaterEqual(static_gap(track[:, 0], WALL_AHEAD), BUFFER)

    def test_local_avoidance_predicts_moving_neighbour(self):
        pos = np.array([.8, .8])
        vel = np.array([0., -.8])
        track, log = self.propose(neighbours=[(pos, vel)])
        self.assertEqual(log['choice'], 'avoid')
        self.assertGreater(log['rejected']['vehicles'], 0)
        moving = np.linspace(pos, pos + vel, HZ + 1)
        self.assertGreaterEqual(pair_gap(track[:, 0], moving), BUFFER)

    def test_braking_neighbour_can_block_a_clear_coasting_path(self):
        p, v = np.array([.9, .85]), np.array([0., -1.5])
        dt = np.arange(HZ+1)[:, None]/HZ
        coasting = p + dt * v
        braking = p + (dt - .5 * dt**2) * v
        original = reserve(hold([0, 0])[0], request(), SPEED[2])
        self.assertGreater(pair_gap(original[:, 0], coasting), BUFFER)
        self.assertLess(pair_gap(original[:, 0], braking), 0.)
        track, log = self.propose(neighbours=[(p, v)])
        self.assertGreater(log['rejected']['vehicles'], 0)
        self.assertGreaterEqual(pair_gap(track[:, 0], braking), BUFFER)

    def test_no_local_escape_does_not_invent_a_motion(self):
        # Every candidate intersects this close estimate at the initial instant.
        track, log = self.propose(neighbours=[(np.array([.5, 0]), np.zeros(2))])
        self.assertIsNone(track)
        self.assertEqual(log['choice'], 'reserve')


class VetoTests(unittest.TestCase):
    def test_conflicting_braking_tails_and_rotating_priority(self):
        prev = fleet((-1, 0), (0, -1))
        a, b = [reserve(prev[i][0], request(0, 0), SPEED[i]) for i in (2, 3)]
        self.assertGreater(pair_gap(a[:HZ+1, 0], b[:HZ+1, 0]), BUFFER)
        self.assertLess(pair_gap(a[:, 0], b[:, 0]), 0.)
        for cycle, keep, veto, name in ((2, 2, 3, 'P1'), (3, 3, 2, 'P0')):
            with self.subTest(cycle=cycle):
                proposals = [None, None, a, b]
                tracks, rejected = simulator_veto(prev, proposals, EMPTY, cycle)
                self.assertEqual(rejected, [name])
                np.testing.assert_array_equal(tracks[keep], proposals[keep])
                np.testing.assert_array_equal(tracks[veto], prev[veto])
                verify(tracks, EMPTY)

    def test_stopped_vehicle_still_occupies_space_during_braking(self):
        prev = fleet(p1=(1.2, 0))
        proposal = reserve(prev[2][0], request(), SPEED[2])
        self.assertGreater(pair_gap(proposal[:HZ+1, 0], prev[3][:, 0]), BUFFER)
        self.assertLess(pair_gap(proposal[:, 0], prev[3][:, 0]), 0.)
        tracks, rejected = simulator_veto(prev, [None, None, proposal, None], EMPTY, 0)
        self.assertEqual(rejected, ['P0'])
        np.testing.assert_array_equal(tracks[2], prev[2])

    def test_moving_vehicle_falls_back_to_exact_previous_stop(self):
        prev = fleet(p1=(1.7, 0))
        first = reserve(prev[2][0], request(), SPEED[2])
        accepted, rejected = simulator_veto(prev, [None, None, first, None], EMPTY, 0)
        self.assertFalse(rejected)
        pending = [remainder(t) for t in accepted]
        unsafe = reserve(pending[2][0], request(1.7), SPEED[2])
        self.assertIsNotNone(unsafe)
        tracks, rejected = simulator_veto(pending, [None, None, unsafe, None], EMPTY, 1)
        self.assertEqual(rejected, ['P0'])
        np.testing.assert_array_equal(tracks[2], pending[2])
        np.testing.assert_array_equal(tracks[2][0], first[HZ])
        self.assertGreater(tracks[2][0, 1, 0], 0.)
        np.testing.assert_array_equal(tracks[2][-1, 1:], 0.)
        verify(tracks, EMPTY)

    def test_veto_handles_obstacle_missing_from_local_map(self):
        prev = fleet()
        proposal = reserve(prev[2][0], request(), SPEED[2])
        tracks, rejected = simulator_veto(prev, [None, None, proposal, None],
                                          WALL_AHEAD, 0)
        self.assertEqual(rejected, ['P0'])
        np.testing.assert_array_equal(tracks[2], prev[2])

    def test_veto_rejects_derivative_reset(self):
        prev = fleet()
        for column in (0, 1, 2):
            with self.subTest(column=column):
                changed = prev[2].copy()
                changed[0, column, 0] += .05
                with self.assertRaises(ValueError):
                    simulator_veto(prev, [None, None, changed, None], EMPTY, 0)


if __name__ == "__main__":
    unittest.main()
