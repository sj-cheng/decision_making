"""Offline paired analysis regression tests. No policy, simulation or checkpoints."""
from itertools import combinations
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from contextlib import nullcontext

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code/legacy_runs'))

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E087/P00"))

import e87_p0_report as report


def row(start=1, times=(23., 51.), veto=(), layout=0):
    n = int(times[1]) if len(times)==2 else 80
    case = f'e87dev{layout:02d}_s{start:02d}'
    key = f'771_{case}'
    cars = ['E0','E1','P0','P1']
    summary = dict(seed=771, case=case, case_seed=start, layout=layout, map_hash=str(layout),
                   protocol='B2-disc-0.30-v2', requested_cycles=80, cycles=n, hz=100, radius=.30,
                   events=[dict(evader=i, time=t, distance=.94) for i, t in enumerate(times)],
                   vetoes={v: 1 for v in veto}, link=dict(packets=n*10, bytes_sent=n*710),
                   min_centre_distance=.8, min_static_gap=.01,
                   gaps=dict(static={j:.01 for j in cars},
                             pairs={a+'-'+b:.2 for a, b in combinations(cars, 2)}))
    logs = [dict(cycle=k, vetoed=veto if k==0 else [], conflicts={j:{'static':-.01} for j in veto}, local={'P0': {'camera':[1]}, 'P1':{'camera':[]}})
            for k in range(n)]
    return report.metrics(dict(summary=summary, logs=logs), 'B2', key)


class ReportTests(unittest.TestCase):
    def test_only_pre_capture_motion_must_match(self):
        events = {k: [dict(time=.02, sample=2, evader=1, pursuer=0)] for k in ('a', 'b')}
        paths = {'a':'a.npz', 'b':'b.npz'}
        motion = {p: np.zeros((8, 4, 3, 2)) for p in paths.values()}
        with patch.object(np, 'load', lambda p, **kw: nullcontext({'history': motion[p]})):
            motion['b.npz'][3] = 99.
            report.check_prefix('a', 'b', events, paths, 'case')
            motion['b.npz'][2] = 1.
            with self.assertRaisesRegex(ValueError, 'trajectory mismatch'):
                report.check_prefix('a', 'b', events, paths, 'case')
            events['b'][0]['pursuer'] = 1
            with self.assertRaisesRegex(ValueError, 'capture mismatch'):
                report.check_prefix('a', 'b', events, paths, 'case')

    def test_timeout_and_diagnostic_denominators(self):
        rows = [row(1, times=()), row(2, times=(30.,)), row(3, times=(15., 45.))]
        stats = report.aggregate(rows)
        self.assertEqual(stats['firsts'], 2)
        self.assertEqual(stats['first_only'], 1)
        self.assertEqual(stats['doubles'], 1)
        self.assertEqual(stats['early_miss_seen10'], 1)
        self.assertEqual(stats['double_s'], (80+80+45)/3)
        self.assertEqual(stats['after_first_s'], (50+30)/2)
        self.assertIsNone(report.aggregate(rows[:1])['after_first_s'])

    def test_pursuer_and_global_vetoes(self):
        rows = [row(1, veto=('E0',)), row(2, veto=('P0','P1')), row(3)]
        stats = report.aggregate(rows)
        self.assertEqual(stats['clean_double'], 1)
        self.assertEqual(stats['p_clean_double'], 2)
        self.assertEqual(stats['p_veto_case'], 1)
        self.assertEqual(stats['veto_case'], 2)
        self.assertAlmostEqual(stats['p_vetoes_per100'], 200/153)
        self.assertAlmostEqual(stats['vetoes_per100'], 300/153)

    def test_cluster_resampling_and_pair_order(self):
        ref = [row(1, (), layout=0), row(2, layout=0), row(1, layout=1), row(2, layout=1)]
        new = [row(1, layout=0), row(2, layout=0), row(1, (), layout=1), row(2, (), layout=1)]
        draws = np.array([[0, 0], [1, 1]] * 100)
        paired = report.paired(new, ref, draws)
        self.assertEqual(paired['win_pp'], dict(change=-25., lo=-100., hi=50.))
        self.assertEqual((paired['new_wins'], paired['lost_wins']), (1, 2))
        with self.assertRaises(ValueError):
            report.paired(new[::-1], ref, draws)

    def test_reject_duplicate_or_incomplete_manifest(self):
        keys = [f'{s}_e87dev{m:02d}_s{k:02d}' for m in range(20) for k in (0,1) for s in (771,772,773)]
        plan = dict(arms=list(report.LABELS)[1:], keys=keys)
        self.assertEqual(report.matched_keys(plan), sorted(keys))
        with self.assertRaises(ValueError):
            report.matched_keys(dict(plan, keys=keys[:-1]))
        keys[-1] = keys[0]
        with self.assertRaises(ValueError):
            report.matched_keys(plan)


if __name__ == '__main__':
    unittest.main()
