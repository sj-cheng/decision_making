"""Scoped P07 E transport for e87_body.play, one game per worker at a time.

Ticks are 100 ms. Arrival counts include the end of the last executed second.
Read statistics exclude the empty opening at t=0. age_ticks is flat, ordered by
decision second then receiver 0, 1. A null denotes a missing or expired packet.
"""
from contextlib import contextmanager
from itertools import islice
from unittest.mock import patch

from comm_plan import LINKS, TTL, ages, channel


@contextmanager
def installed(sim, case_entry, link_name):
    """Patch the link factory only. Neither planner nor sensor code is replaced."""
    from e87_link import WIRE

    if not __debug__:
        raise RuntimeError('P07 link validation requires Python without -O')
    hz, lo, hi, _ = LINKS[link_name]
    assert WIRE.size == 71 and TTL == 40
    schedule = [dict(channel(case_entry, i, link_name)) for i in (0, 1)]

    class Transport(sim.Experiment):
        def __init__(self, arm, ps, c, seed):
            assert arm == 'B2' and c['sha'] == case_entry['sha']
            super().__init__(arm, ps, c, seed)
            assert self.mode == 'A2'
            self.stride = 10 // hz if hz else 0
            self.arrived = self.out_of_order = 0
            self.read_ages = []
            self.reports = {}
            self.expired_slots = []
            self.reused_slots = []

        def advance(self, t, p, q, active, events, *args, **kwargs):
            # Diagnostics only. The original advance/observe still own capture
            # state, including the last subcycle and the zero-rate case.
            for event in events:
                i, target = int(event['pursuer']), int(event['evader'])
                self.reports[i, target] = dict(
                    pursuer=i, evader=target, time=float(event['time']),
                    first_arrival_tick=None, first_read_cycle=None, delay_s=None)
            super().advance(t, p, q, active, events, *args, **kwargs)

        def publish(self, i, msg, tick):
            # Use the actual A2 encoder, including its byte accounting. Replace
            # its provisional one-tick enqueue before any delivery can occur.
            super().publish(i, msg, tick)
            default, packet = self.queue.pop()
            assert default == tick + 1 and packet.timestamp == tick / 10
            assert packet.seq == self.sent and packet.sender_id == i
            assert not packet.beliefs and not packet.map_delta and packet.intent is None
            assert packet.ttl * 10 == TTL and len(self.packets[-1]) == WIRE.size
            at = schedule[i][tick]
            if at is None:
                self.dropped += 1
            else:
                assert lo <= at - tick <= hi
                self.queue.append((at, packet))

        def deliver(self, cycle):
            # Sort by arrival time, breaking ties in send order as in Content.
            ready = sorted((at, m.seq, m) for at, m in self.queue if at <= 10 * cycle)
            self.queue = [(at, m) for at, m in self.queue if at > 10 * cycle]
            for at, seq, msg in ready:
                i = msg.sender_id
                for target in msg.captured:
                    report = self.reports.get((i, target))  # Ignore echoes.
                    if report is not None and report['first_arrival_tick'] is None:
                        report['first_arrival_tick'] = at
                if i in self.inbox and seq <= self.inbox[i].seq:
                    self.out_of_order += 1
                else:
                    self.inbox[i] = msg
            self.arrived += len(ready)
            return len(ready)

        def receive(self, i, cycle):
            prev = self.previous.get(i)
            items = super().receive(i, cycle)
            if cycle == 0:
                assert not items
                return items
            slot = len(self.read_ages)
            assert slot == 2 * (cycle - 1) + i
            msg = self.inbox.get(1-i)
            age = 10 * cycle - round(10 * msg.timestamp) if msg else None
            if msg is None or age > TTL:
                assert not items
                if msg is not None:
                    self.expired_slots.append(slot)
                self.read_ages.append(None)
                return items
            assert len(items) == 1 and items[0].seq == msg.seq and age >= 1
            assert prev is None or prev.seq <= msg.seq
            if prev is not None and prev.seq == msg.seq:
                self.reused_slots.append(slot)
            self.read_ages.append(age)
            for target in msg.captured:
                report = self.reports.get((1-i, target))
                if report is not None and report['first_read_cycle'] is None:
                    assert report['first_arrival_tick'] <= cycle * 10
                    report.update(first_read_cycle=cycle, delay_s=round(cycle - report['time'], 2))
            return items

        def check(self, n):
            # Final accounting has no planner read and cannot affect the game.
            self.deliver(n)
            assert self.frames == 20*n and len(self.packets) == self.sent == 2*n*hz
            times = [at for side in schedule for t, at in side.items() if t < 10*n]
            assert self.dropped == times.count(None)
            assert self.arrived == sum(at is not None and at <= 10*n for at in times)
            assert self.sent == self.arrived + self.dropped + len(self.queue)
            for i in (0, 1):
                expected = ages(schedule[1-i].items())
                assert self.read_ages[i::2] == list(islice(expected, n - 1))
            valid = sorted(x for x in self.read_ages if x is not None)
            missing = len(self.read_ages) - len(valid)
            assert len(valid) == len(self.ages) == len(self.received)
            return dict(
                name=link_name, hz=hz, payload='B2/A2', frames=self.frames,
                packets=self.sent, bytes_sent=self.sent*WIRE.size, dropped=self.dropped,
                arrived=self.arrived, in_flight=len(self.queue), out_of_order=self.out_of_order,
                decision_slots=len(self.read_ages), missing=missing, available=len(valid),
                expired=len(self.expired_slots), no_packet=missing-len(self.expired_slots),
                reused=len(self.reused_slots), mean_age=sum(valid)/(10*len(valid)) if valid else None,
                p95_available_ms=100*valid[(95*len(valid)-1)//100] if valid else None,
                older_than_200ms=sum(x > 2 for x in valid), age_ticks=self.read_ages,
                expired_slots=self.expired_slots, reused_slots=self.reused_slots,
                capture_reports=list(self.reports.values()), subcycle_cpu_s=self.elapsed)

    with patch.object(sim, 'Experiment', Transport):
        yield
