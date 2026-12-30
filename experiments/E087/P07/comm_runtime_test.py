"""CPU-only P07 E transport test. Run from code/e56 with it and P07 on PYTHONPATH."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import e87_body as sim
import e87_base
from e87_link import WIRE
from solvers.e52_belief import TargetBelief
import comm_plan
import comm_runtime


def run(case, name, n):
    # Retain the real Link.advance sensing/capture clock and B2 encoder. Stub
    # physical scans and motion reconstruction to avoid running any planners.
    p = np.zeros((101, 2, 2))
    calls = []

    def step(*args, **kwargs):
        calls.append(kwargs['dt'])
        return SimpleNamespace(reports=())

    obs = [SimpleNamespace(velocity=np.zeros(2), heading=0.)]*2
    plans = [SimpleNamespace(endpoint=np.ones(2))]*2
    trackers = [SimpleNamespace(step=step)]*2
    maps = [SimpleNamespace(update=lambda *args: None)]*2
    beliefs = [TargetBelief(i) for i in (0, 1)]
    old = sim.Experiment
    with comm_runtime.installed(sim, case, name), patch.object(
            e87_base, 'raycast_scan', lambda *args, **kwargs: None):
        link = sim.Experiment('B2', {}, case, 771)
        link.begin = lambda *args: None
        link.motions = [np.zeros((101, 2))]*2
        for cycle in range(n):
            link.deliver(cycle)
            for i in (0, 1):
                for msg in link.receive(i, cycle):
                    assert msg.intent is None and not msg.beliefs
                    assert msg.sender_id == 1-i and 0 < cycle-msg.timestamp <= 4
                    for target in msg.captured:
                        beliefs[i].capture(target)
            events = [] if cycle else [dict(pursuer=0, evader=1, time=.25, sample=25)]
            link.advance(cycle, p, p, np.ones(2, bool), events,
                         obs, plans, trackers, beliefs, maps, [], 256)
        result = link.check(n)
    assert sim.Experiment is old and calls == [.1] * (18*n)
    assert beliefs[0].captured == {1}
    for wire in link.packets:
        row = WIRE.unpack(wire)
        assert row[-1] == 0 and row[-4:-2] == (0., 0.)
        if row[0] == 0:
            assert row[-2] == (2 if row[2] >= .3 else 0)
    assert result['bytes_sent'] == 71*result['packets']
    assert result['missing'] == result['no_packet'] + result['expired']
    assert result['available'] + result['missing'] == 2*(n-1)
    report, = result['capture_reports']
    assert bool(beliefs[1].captured) == (report['first_read_cycle'] is not None)
    json.dumps(result, allow_nan=False)
    return result


def check():
    case = comm_plan.base.read(comm_plan.base.P4/'development/verified.json')[0]
    for name in comm_plan.LINKS:
        result = run(case, name, 80)
        expected = comm_plan.inspect([case], name)
        for key in ('dropped', 'decision_slots', 'missing', 'older_than_200ms', 'p95_available_ms'):
            assert result[key] == expected[key], (name, key)
        report = result['capture_reports'][0]
        if name == 'off':
            assert result['packets'] == 0 and report['first_arrival_tick'] is None
            assert report['first_read_cycle'] is None
        elif name == 'mixed':
            assert result['out_of_order'] > 0
        elif name == 'outage':
            assert result['expired'] > 0 and result['reused'] > 0
        elif name in ('ref5', 'clean10'):
            assert report['first_arrival_tick'] == (5 if name == 'ref5' else 4)
            assert report['first_read_cycle'] == 1 and report['delay_s'] == .75
        print(name, result['packets'], result['dropped'], result['missing'], result['out_of_order'])

    def only_first(case, sender, name):
        return [(t, 1 if t == 0 else None) for t in range(0, 800, 2)]

    with patch.object(comm_runtime, 'channel', only_first):
        result = run(case, 'loss30', 6)
    assert result['age_ticks'] == [10, 10, 20, 20, 30, 30, 40, 40, None, None]
    assert result['expired_slots'] == [8, 9] and result['reused_slots'] == list(range(2, 8))
    print('TTL inclusive at 4 s, expired at 5 s')


if __name__ == '__main__':
    check()
