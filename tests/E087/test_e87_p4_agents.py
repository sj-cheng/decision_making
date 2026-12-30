"""CPU-only synthetic P1-2 checks. No worlds, optimizers or rollouts."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

import e87_p4_agents as agents
from e87_body_motion import HZ, Request, reserve
from e87_ext_roll import Policy as OriginalPolicy, networks
from e87_p1.api import LocalView, Track


def view(**changes):
    empty = np.empty((0, 2))
    sample = LocalView(0, 0., [0., 0.], [0., 0.], [0., 0.], 0.,
                       np.arange(256) * np.pi / 128, np.full(256, 10.),
                       empty, empty, None, (), ())
    return replace(sample, **changes)


def reservation(v, cmd):
    return reserve(np.stack((v.position, v.velocity, v.acceleration)),
                   Request(cmd.endpoint, cmd.duration, cmd.through), 1.125)


class AdaptationTests(unittest.TestCase):
    def test_boundary_is_world_aligned_and_respects_nearer_returns(self):
        scan = np.full(256, 10.)
        scan[128] = 2.
        v = view(position=[8.5, -8.], heading=.7, scan_ranges=scan)
        x = agents.boundary_features(v)
        self.assertEqual(x.shape, (296,))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(x[[0, 32, 64, 128, 192]],
                                   [.05, .05*np.sqrt(2.), 1., .2, .1])
        np.testing.assert_array_equal(x[256:], agents.rmappo.features(v)[256:])
        np.testing.assert_array_equal(v.scan_ranges, scan)

    def test_brake_tail_crosses_after_safe_prefix(self):
        v = view(position=[8.5, 0.])
        desired = np.array([1.125, 0.])
        raw = reservation(v, agents.command(v, desired))
        self.assertLess(raw[:HZ+1, 0, 0].max(), 9.)
        self.assertGreater(raw[-1, 0, 0], 9.)
        cmd, status = agents.feasible_command(v, desired)
        self.assertEqual(status, 'mapped')
        track = reservation(v, cmd)
        self.assertLessEqual(np.abs(track[:, 0]).max(), 9.)
        self.assertGreater(track[HZ, 0, 0], 8.5)
        np.testing.assert_array_equal(track[-1, 1:], 0.)

    def test_local_obstacles_neighbours_and_no_feasible_motion(self):
        desired = np.array([1.125, 0.])
        for v in (view(points=[[.75, 0.]]), view(detections=[[1.4, 0.]]),
                  view(time=1., peer=Track(1, .8, [1.4, 0.], [0., 0.])),
                  view(targets=(Track(0, 0., [1.4, 0.], [0., 0.]),))):
            cmd, status = agents.feasible_command(v, desired)
            self.assertEqual(status, 'mapped')
            self.assertEqual(agents.feasible_command(v, .5*desired)[1], 'direct')
            np.testing.assert_allclose(cmd.endpoint, agents.command(v, .5*desired).endpoint)
        blocked = view(detections=[[.59, 0.]])
        cmd, status = agents.feasible_command(blocked, desired)
        self.assertEqual(status, 'fallback')
        np.testing.assert_equal(cmd.endpoint, agents.command(blocked, desired).endpoint)

    @torch.inference_mode()
    def test_real_mappo_replay_and_evaluation(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(771)
            for base in ('A1', 'A2'):
                actor, _ = networks(base)
                actor.eval()
                for epsilon in (0., -1.):
                    b = agents.Policy(base+'B', actor, 1, epsilon)
                    c = agents.Policy(base+'C', actor, 1, epsilon)
                    for t in range(4):
                        v = view(time=float(t), position=[8.99, .1*t])
                        state = torch.get_rng_state()
                        b.propose(v)
                        after = torch.get_rng_state()
                        if epsilon < 0:
                            self.assertTrue(torch.equal(state, after))
                        else:
                            self.assertFalse(torch.equal(state, after))
                        torch.set_rng_state(state)
                        c.propose(v)
                    rows = np.stack(c.buf)
                    self.assertEqual(rows.shape, (4, 299))
                    np.testing.assert_array_equal(rows, np.stack(b.buf))
                    logp, _ = actor.evaluate_actions(
                        rows[:, :296], torch.zeros(1, 1, 64), rows[:, 296:298],
                        torch.tensor([[0.], [1.], [1.], [1.]]), active_masks=torch.ones(4, 1))
                    np.testing.assert_allclose(logp.flatten().numpy(), rows[:, 298], atol=3e-5)

    def test_memory_ages_capture_and_degenerate_estimate(self):
        t = Track(0, 0., [8., 1.], [1.5, 1.])
        v = view(time=2.5, targets=(t,))
        field = agents.memory_field(v)
        np.testing.assert_allclose(field.target / agents.dac.MM_PER_METRE, [9., 2.])
        self.assertIsNone(agents.memory_field(replace(v, time=2.501)))
        self.assertIsNone(agents.memory_field(replace(v, captured=(0,))))
        self.assertIsNone(agents.memory_field(replace(v, position=[9., 2.])))
        self.assertEqual(t.time, 0.)

    @torch.inference_mode()
    def test_dacoop_fresh_priority_epsilon_and_search(self):
        class Q:
            def __call__(self, x):
                return torch.arange(24)[None], None

        stale = Track(0, 0., [1., 0.], [0., .2])
        fresh = Track(1, .9, [5., 0.], [0., 0.])
        views = (view(targets=(stale,)), view(time=1., targets=(stale, fresh)),
                 view(time=2., targets=(stale,)), view(time=3., targets=(stale,)))
        for epsilon in (-1., .6, 1.):
            legacy = OriginalPolicy('A3', Q(), 771, epsilon)
            e = agents.Policy('A3E', Q(), 771, epsilon)
            for v in views:
                np.testing.assert_equal(e.propose(v).endpoint, legacy.propose(v).endpoint)
                np.testing.assert_equal(e.buf[-1], legacy.buf[-1])
            for arm in ('A3M', 'A4M'):
                m = agents.Policy(arm, Q(), 771, epsilon)
                for v in views:
                    m.propose(v)
                rows = np.stack(m.buf)
                self.assertEqual(rows.shape, (4, 10))
                np.testing.assert_equal(rows[:2], np.stack(e.buf[:2]))
                self.assertGreaterEqual(rows[2, 9], 0)
                self.assertEqual(rows[3, 9], -1)
                self.assertEqual(m.counts['memory'], 1)
                if epsilon < 0:
                    np.testing.assert_equal(rows[:, 9], [23, 23, 23, -1])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
