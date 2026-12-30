"""Synthetic one-step tests. No map, checkpoint or episode required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

from e87_refine import HZ, P0Car, RefineCar, improving_actions
from e87_body_motion import hold


class RefineTest(unittest.TestCase):
    def setUp(self):
        car = self.car = RefineCar.__new__(RefineCar)
        car.i, car.margin = 0, .05
        rows = [dict(endpoint=[d, 0.], duration=2., pass_through=False) for d in (.7, 1.)]
        features = np.zeros((2, 62))
        features[:, 44] = [.35, .5]
        car.planner = SimpleNamespace(goal=np.zeros(2), menus={0: features})
        car.controller = SimpleNamespace(last_search=dict(root=rows))
        car.roles = Mock()
        car.roles.goal.return_value = np.array([3., 0.]), 'block'
        self.obs = SimpleNamespace(pose=np.zeros(2), velocity=np.zeros(2),
                                   acceleration=np.zeros(2), timestamp=5., peer_messages=(),
                                   belief=SimpleNamespace(captured={0}, tracks={}))
        self.base = object(), hold(self.obs.pose), dict(role='base', choice='policy')

    def step(self, wall=None):
        boxes = np.empty((0, 2, 2)) if wall is None else np.array([[[wall, wall], [-1., 1.]]])
        with patch.object(P0Car, 'propose', return_value=self.base) as planner, \
                patch('e87_refine.measured_edges', return_value=boxes):
            result = self.car.propose(self.obs, [])
            planner.assert_called_once()
            return result

    def test_no_switch_before_capture_or_on_reserve(self):
        self.obs.belief.captured.clear()
        self.assertIs(self.step(), self.base)
        self.obs.belief.captured.add(0)
        self.base = self.base[0], None, dict(choice='reserve')
        self.assertIs(self.step(), self.base)
        self.car.roles.goal.assert_not_called()

    def test_best_progress(self):
        _, track, info = self.step()
        self.assertEqual(info['role'], 'block')
        self.assertAlmostEqual(info['refine_gain_m'], .50)
        self.assertAlmostEqual(track[HZ, 0, 0], .50)

    def test_infeasible_best_skipped(self):
        _, track, info = self.step(1.15)
        self.assertEqual(info['refine_rejected']['static'], 1)
        self.assertEqual(info['requested'], [.7, 0.])
        self.assertAlmostEqual(track[HZ, 0, 0], .35)

    def test_blocked_intercept_preserves_original_motion(self):
        self.assertIs(self.step(.65), self.base)
        self.assertEqual(self.base[2]['role'], 'base')

    def test_no_advantage(self):
        menu = self.car.controller.last_search['root']
        self.assertEqual(improving_actions(menu, self.car.planner.menus[0],
                                           np.array([3., 0.]), 2.54, .05), [])


if __name__ == '__main__':
    unittest.main()
