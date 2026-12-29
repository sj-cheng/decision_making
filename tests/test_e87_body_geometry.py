"""Swept vehicle footprint checks in metres. No robot or simulation needed."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from solvers.disc_geometry import RADIUS, pair_gap, static_clear, static_gap


EMPTY = np.empty((0, 2, 2))
BOX = np.array([[[0., 2.], [0., 1.]]])


class VehiclePairTests(unittest.TestCase):
    def test_stationary_contact_and_overlap(self):
        self.assertEqual(RADIUS, 0.30)
        for separation in (0., .59, .60, .61, 1.):
            with self.subTest(separation=separation):
                self.assertAlmostEqual(
                    pair_gap([[0, 0]], [[0, separation]]), separation - .60)

    def test_head_on_swap_between_samples(self):
        a = [[-1, 0], [1, 0]]
        self.assertAlmostEqual(pair_gap(a, a[::-1]), -.60)

    def test_perpendicular_crossing_at_different_times(self):
        # At simultaneous crossing the centres coincide. With the second path
        # shifted, they cross the same point at t=.5 and t=.25 respectively.
        a = [[-2, 0], [2, 0]]
        self.assertAlmostEqual(pair_gap(a, [[0, -2], [0, 2]]), -.60)
        self.assertAlmostEqual(pair_gap(a, [[0, -1], [0, 3]]),
                               math.sqrt(.5) - .60)

    def test_passing_tangent_and_near_miss(self):
        a = [[-2, 0], [2, 0]]
        for offset in (.599, .600, .601):
            with self.subTest(offset=offset):
                b = [[2, offset], [-2, offset]]
                self.assertAlmostEqual(pair_gap(a, b), offset - .60)

    def test_shorter_track_holds_its_last_position(self):
        a = [[-1, 0], [0, 0]]
        b = [[1, 2], [1, 0], [-1, 0]]
        for left, right in ((a, b), (b, a)):
            self.assertAlmostEqual(pair_gap(left, right), -.60)

    def test_same_velocity_and_initial_overlap(self):
        a = [[0, 0], [1, 0], [1, 0]]
        self.assertAlmostEqual(pair_gap(a, [[0, 1], [1, 1], [1, 1]]), .40)
        self.assertAlmostEqual(pair_gap(a, [[0, .4], [0, 2]]), -.20)


class VehicleWorldTests(unittest.TestCase):
    def check_gap(self, path, boxes, expected):
        self.assertAlmostEqual(static_gap(path, boxes), expected)
        self.assertEqual(bool(static_clear(path, boxes)), expected >= 0.)

    def test_all_walls_allow_exact_tangency(self):
        for axis in range(2):
            for sign in (-1, 1):
                for position, gap in ((9.65, .05), (9.70, 0.), (9.71, -.01),
                                      (10.10, -.40)):
                    with self.subTest(axis=axis, sign=sign, position=position):
                        path = np.zeros((3, 2))
                        path[1, axis] = sign * position
                        self.check_gap(path, EMPTY, gap)

    def test_segment_passes_through_box_without_inside_samples(self):
        self.check_gap([[-1, .5], [3, .5]], BOX, -.30)
        self.check_gap([[.1, .1]], BOX, -.30)

    def test_box_face_grazing_and_extra_margin(self):
        path = [[-1, -.3], [3, -.3]]
        self.check_gap(path, BOX, 0.)
        self.assertFalse(static_clear(path, BOX, margin=.01))
        self.check_gap([[-1, -.29], [3, -.29]], BOX, -.01)

    def test_round_corner_static_and_swept(self):
        # Both coordinate gaps are below .3, but the corner is farther away.
        self.check_gap([[-.25, -.25]], BOX, math.hypot(.25, .25) - .30)
        self.check_gap([[-.18, -.24]], BOX, 0.)
        # Closest point is halfway along the segment at (-d, -d).
        for d in (.2, .25):
            with self.subTest(d=d):
                path = [[-1, 1 - 2*d], [1 - 2*d, -1]]
                self.check_gap(path, BOX, math.sqrt(2) * d - .30)

    def test_corridor_at_and_below_vehicle_diameter(self):
        for width, gap in ((.58, -.01), (.60, 0.), (.62, .01)):
            boxes = np.array([[[-2., 2.], [-2., -width/2]],
                              [[-2., 2.], [width/2, 2.]]])
            with self.subTest(width=width):
                self.check_gap([[-3, 0], [3, 0]], boxes, gap)

    def test_invalid_geometry_is_rejected(self):
        for path in ([], [0, 1], [[0, 0, 1]], [[np.nan, 0]], [[0, np.inf]]):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    pair_gap([[0, 0]], path)
                with self.assertRaises(ValueError):
                    static_gap(path, BOX)
        for box in ([[1, 0], [0, 1]], [[0, 1], [0, np.nan]]):
            with self.assertRaises(ValueError):
                static_gap([[3, 3]], [box])


if __name__ == "__main__":
    unittest.main()
