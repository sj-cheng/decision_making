from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

from e87_p1.planar.test_transforms import observation
from e87_p1_search import BASES, Search, bounded_direction


class SearchTest(unittest.TestCase):
    def test_look_away_from_boundary(self):
        view=replace(observation(),position=[8.96,0.],targets=())
        self.assertLess(bounded_direction(view)[0],0.)
        for a in BASES:
            policy=Mock()
            cmd=Search(a,policy).propose(view)
            self.assertLess(cmd.endpoint[0],8.96)
            policy.propose.assert_not_called()

    def test_break_tie_with_heading(self):
        view=replace(observation(),position=[0.,0.],heading=np.pi/2,scan_ranges=np.full(256,3.))
        np.testing.assert_allclose(bounded_direction(view),[0.,1.],atol=1e-8)

    def test_visible_target_uses_original(self):
        for arm in BASES:
            policy=Mock()
            view=observation()
            self.assertIs(Search(arm,policy).propose(view),policy.propose.return_value)
            policy.propose.assert_called_once_with(view)


if __name__=='__main__':
    unittest.main()
