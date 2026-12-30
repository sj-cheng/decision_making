"""Local P5 contracts. No experiment output or trained weights required."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

import e87_p5_policy as p5
from solvers.e50_distributed_runtime import AgentObservation, PeerMessage

s = p5.safety


def observation():
    peer = PeerMessage(1, 5, 1, .8, 2, np.array([1.2, 0.]), np.zeros(2), 0., True)
    track = SimpleNamespace(position=np.array([2., 0.]), velocity=np.zeros(2),
                            timestamp=1., confidence=1.)
    return AgentObservation(0, 1, 1., np.zeros(2), np.zeros(2), 0.,
                            SimpleNamespace(points=np.empty((0, 2))),
                            SimpleNamespace(tracks={0: track}, captured=set()),
                            (peer,), acceleration=np.zeros(2),
                            lidar_scan=SimpleNamespace(ranges=np.array([10.]), angles=np.zeros(1),
                                                       max_range=10.))


def options(o, fixed=False, rank_obs=None):
    goal = np.array([.8, 0.])
    args = (o, [], s.Request(goal), goal, [s.Request(np.zeros(2))])
    if rank_obs is None and not fixed:
        return s.enumerate_candidates('F2', *args)
    return p5._enumerate(*args, fixed, rank_obs or o)


class P5Policy(unittest.TestCase):
    def test_static_margin_only(self):
        o = replace(observation(), peer_messages=(),
                    local_map=SimpleNamespace(points=np.array([[.3, .335]])))
        dynamic, original = options(o)
        fixed, changed = options(o, True)
        self.assertEqual((original['margin'], changed['margin']), (.01, .05))
        self.assertGreater(len(dynamic), len(fixed))
        self.assertGreater(len(fixed), 0)
        self.assertEqual([c.index for c in fixed], [c.index for c in dynamic if c.static_gap >= .05])
        for a, b in zip(original['candidates'], changed['candidates'], strict=True):
            self.assertEqual(a['endpoint'], b['endpoint'])
            if a['reason'] != b['reason']:
                self.assertEqual(b['reason'], 'static')
        close = replace(o, local_map=SimpleNamespace(points=np.array([[0., .323]])))
        self.assertAlmostEqual(options(close, True)[1]['margin'], .023-1e-7)

    def test_peer_ablation_preserves_real_vehicle_checks(self):
        o = observation()
        original, audit = options(o)
        self.assertGreater(audit['rejected']['vehicles'], 0)
        self.assertTrue(original)
        for mode in ('mask', 'shuffle'):
            with patch.object(s.SafetyCar, '__init__', return_value=None):
                car = p5.PolicyCar(0, {'seed': 57}, None, arm='V2'+mode, ranker=None)
            older = replace(o.peer_messages[0], timestamp=-.2, pose=np.array([-2., 1.]))
            first, _ = car._ranking_obs(replace(o, timestamp=0., peer_messages=(older,)))
            self.assertFalse(first.peer_messages)
            fake, donor = car._ranking_obs(o)
            if mode == 'shuffle':
                self.assertEqual(donor, -.2)
                np.testing.assert_array_equal(fake.peer_messages[0].pose, older.pose)
                self.assertEqual(fake.peer_messages[0].timestamp, .8)
            altered, info = options(o, rank_obs=fake)
            self.assertEqual(info['rejected'], audit['rejected'])
            for a, b in zip(original, altered, strict=True):
                self.assertEqual(a.index, b.index)
                np.testing.assert_array_equal(a.motion, b.motion)
                np.testing.assert_array_equal(a.features[:30], b.features[:30])
                self.assertEqual(a.f1, b.f1)
                if mode == 'mask':
                    np.testing.assert_array_equal(b.features[30:39], np.zeros(9))
                    self.assertEqual(b.f2, b.f1)
                else:
                    self.assertFalse(np.array_equal(a.features[34:36], b.features[34:36]))

    def test_v2_load_different_seed_and_reject_bad_metadata(self):
        saved = dict(format=p5.FORMAT, feature_names=s.FEATURE_NAMES,
                     seed=144, net=p5.Ranker().state_dict())

        def load():
            stream = BytesIO()
            torch.save(saved, stream)
            stream.seek(0)
            return p5.build('V2', stream)

        before = torch.get_rng_state()
        self.assertTrue(callable(load()))
        torch.testing.assert_close(before, torch.get_rng_state())
        saved['feature_names'] = s.FEATURE_NAMES[::-1]
        with self.assertRaises(ValueError):
            load()
        saved['feature_names'] = s.FEATURE_NAMES
        saved['net']['std'][0] = 0.
        with self.assertRaises(ValueError):
            load()


if __name__ == '__main__':
    unittest.main()
