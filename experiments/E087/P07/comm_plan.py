"""Prepare the P07 communication extension. No vehicle simulator or job scheduler."""
import argparse
from bisect import bisect_left
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random

import prepare as base

METHODS = ('V2', 'F2', 'F2spread', 'V2fix', 'F2fix', 'F2spreadfix')
# Total one-way delay in 100 ms ticks, inclusive. B2 state-only payload in all arms.
LINKS = {
    'ref5': (5, 1, 1, 0),
    'off': (0, 0, 0, 0),
    'clean10': (10, 1, 1, 0),
    'loss10': (5, 1, 1, 10),
    'loss30': (5, 1, 1, 30),
    'delay300': (5, 3, 3, 0),
    'delay500': (5, 5, 5, 0),
    'outage': (5, 1, 1, 0),
    'mixed': (5, 1, 5, 30),
}
TTL = 40
TICKS = 800


def channel(case, sender, name, replicate=0):
    """Return (send tick, arrival tick or None for a dropped packet) pairs."""
    hz, lo, hi, loss = LINKS[name]
    if not hz:
        return []
    # Same link realisation across policies and training seeds. Never draw from
    # the simulation RNG. At 5 Hz the two losses are nested, mixed shares loss30.
    key = f"E87-P07-E/{case['sha']}/{sender}/{replicate}/"
    drop, jitter = Random(key + 'drop'), Random(key + 'delay')
    # One shared outage across the two directions, on a fixed wall-clock schedule.
    phase = Random(f"E87-P07-E/{case['sha']}/{replicate}/phase").randrange(200)
    packets = []
    for t in range(0, TICKS, 10 // hz):
        lost = drop.random() < loss / 100
        if name == 'outage':
            lost = (t - phase) % 200 < 60
        delay = jitter.randint(lo, hi)
        packets.append((t, None if lost else t + delay))
    return packets


def ages(packets):
    """Age in ticks at 1 Hz, excluding t=0. Out-of-order packets never roll time back."""
    arrivals = iter(sorted((at, sent) for sent, at in packets if at is not None))
    item = next(arrivals, None)
    latest = -TICKS
    for now in range(10, TICKS, 10):
        while item and item[0] <= now:
            latest = max(latest, item[1])
            item = next(arrivals, None)
        yield now - latest if now - latest <= TTL else None


def inspect(cases, name):
    sent = lost = 0
    hist = Counter()
    digest = hashlib.sha256()
    for c in cases:
        for sender in (0, 1):
            rows = channel(c, sender, name)
            digest.update(json.dumps([c['sha'], sender, rows], separators=(',', ':')).encode())
            sent += len(rows)
            lost += sum(at is None for _, at in rows)
            hist.update(ages(rows))
    hz, lo, hi, pct = LINKS[name]
    slots = len(cases) * 2 * 79
    assert sent == len(cases)*2*80*hz and sum(hist.values()) == slots
    expected = {'off': None, 'ref5': 2, 'clean10': 1, 'delay300': 4, 'delay500': 6}
    if name in expected:
        assert hist == Counter({expected[name]: slots})
    if name == 'outage':
        assert lost * 10 == sent * 3 and 0 < hist[None] < slots
    values = sorted(k for k, count in hist.items() if k is not None for _ in range(count))
    return dict(hz=hz, delay_ticks=[lo, hi], iid_loss_percent=pct,
                outage_ticks_per_period=[60, 200] if name == 'outage' else None,
                schedule_sha256=digest.hexdigest(), sent=sent, dropped=lost,
                decision_slots=slots, missing=hist[None],
                older_than_200ms=len(values)-bisect_left(values, 3),
                p95_available_ms=100*values[(95*len(values)-1)//100] if values else None)


def reference(plan, cases, method):
    """Check identities and original link counters before proposing reuse."""
    folder = base.REPO / plan['references'][method]
    revision = base.sha(folder.parent / 'manifest.json')
    wins = clean = 0
    digest = hashlib.sha256()
    for c in cases:
        raw = (folder / c['case'] / 'run.json').read_bytes()
        digest.update(hashlib.sha256(raw).digest())
        s = json.loads(raw)['summary']
        assert (s['arm'], s['seed'], s['revision']) == (method, plan['seed'], revision)
        assert (s['case'], s['case_seed'], s['world_sha256'], s['map_hash']) == (
            c['case'], c['seed'], c['sha'], c['map_hash'])
        assert s['radius'] == .30 and s['hz'] == 100 and s['protocol'] == 'P4-disc-5Hz'
        link = s['link']
        assert link['packets'] == 10*s['cycles'] and link['bytes_sent'] == 71*link['packets']
        assert abs(link['mean_age'] - .2) < 1e-7
        win = len(s['events']) == 2
        wins += win
        clean += win and not any(s['vetoes'].get(k) for k in ('P0', 'P1'))
    return dict(games=len(cases), double=wins, clean=clean, run_hashes_sha256=digest.hexdigest())


def build():
    pilot = base.DOCS / 'pilot_inputs.json'
    plan = base.read(pilot)
    assert plan == base.build(), 'Check the A-D proposal and its source files before extending it'
    cases = base.read(base.REPO / plan['panel'])
    links = {k: inspect(cases, k) for k in LINKS}
    arms = [dict(name=f'{a}__{k}', policy=a, link=k, paired_reference=a)
            for a in METHODS for k in LINKS if k != 'ref5']
    assert len({a['name'] for a in arms}) == len(arms) == 48
    return dict(experiment='E87 P07 E', status='proposed_not_launched',
                parent_sha256=base.sha(pilot), script_sha256=base.sha(Path(__file__)),
                payload='B2/A2', bytes_per_packet=71, ttl_ticks=TTL, tick_ms=100,
                planner_hz=1, training_seed=plan['seed'], channel_replicate=0,
                cases=len(cases), panel=plan['panel'], frozen_weights=True,
                reference_5hz={a: reference(plan, cases, a) for a in METHODS},
                channel_only_80s=links, arms=arms, new_games=len(cases)*len(arms),
                combined_new_games=plan['planned_new_games']+len(cases)*len(arms))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Input validation requires Python without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = build()
    if args.write:
        dst = base.DOCS / 'comm_inputs.json'
        if dst.exists():
            if base.read(dst) != result:
                raise RuntimeError('Preserve the existing communication plan and write a new revision')
        else:
            with dst.open('x') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
                f.write('\n')
    print(result['status'], result['new_games'], 'communication games;', result['combined_new_games'], 'total')
    for name, info in result['channel_only_80s'].items():
        print(name, info['p95_available_ms'], info['missing'], info['older_than_200ms'], info['dropped'])
