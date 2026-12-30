"""Disc-aware local MINCO execution and a separate simulator collision veto.

A track has shape [time, position/velocity/acceleration, xy]. Every reservation
ends at rest. The only allowed fallback is the remainder of the last reservation.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from solvers.disc_geometry import pair_gap, static_clear, static_gap
from solvers.e50_distributed_geometry import (
    braking_waypoints, evaluate_minco_endpoint, reachable_waypoint,
)
from solvers.e50_interfaces import sample_quintic_at

HZ = 100
ACCEL = 1.5
SPEED = (1.5, 1.5, 1.125, 1.125)
NAMES = ('E0', 'E1', 'P0', 'P1')
PAIRS = tuple(combinations(range(4), 2))
# Bound the deviation of a quintic from each 10 ms chord by a_max * dt^2 / 8.
# Allow for two moving bodies and floating point roundoff.
BUFFER = 2 * ACCEL / (8 * HZ**2) + 1e-6


@dataclass(frozen=True)
class Request:
    endpoint: np.ndarray
    duration: float = 2.
    through: bool = False
    terminal_velocity: np.ndarray | None = None


def hold(position):
    track = np.zeros((HZ + 1, 3, 2))
    track[:, 0] = position
    return track


def remainder(track):
    tail = track[HZ:]
    if len(tail) < HZ + 1:
        tail = np.pad(tail, ((0, HZ+1-len(tail)), (0, 0), (0, 0)), mode='edge')
    return tail


def _compile(start, request, speed):
    p, v, a = start
    return evaluate_minco_endpoint(
        p, request.endpoint, duration=request.duration, start_velocity=v,
        start_acceleration=a, max_speed=speed, max_acceleration=ACCEL,
        continuous_speed=True, continuous_acceleration=True,
        pass_through=request.through, terminal_velocity=request.terminal_velocity)


def _sample(track, duration, ticks):
    times = np.minimum(np.arange(ticks+1) / HZ, duration)
    return np.stack(sample_quintic_at(track['coefficients'], times), axis=1)


def reserve(start, request, speed):
    """Compile one second and a continuous emergency stop, or reject the move."""
    moving_end = request.through or request.terminal_velocity is not None
    if moving_end and request.duration < 1.:
        return None
    track = _compile(start, request, speed)
    if not track['feasible']:
        return None
    prefix = _sample(track, request.duration, HZ)
    p, v, a = prefix[-1]
    if max(np.linalg.norm(v), np.linalg.norm(a)) <= 1e-10:
        prefix[-1, 1:] = 0.
        return prefix
    for endpoint, duration in braking_waypoints(p, v, a, ACCEL, 2.):
        stop = _compile(prefix[-1], Request(endpoint, duration), speed)
        if stop['feasible']:
            tail = _sample(stop, duration, int(np.ceil(duration * HZ)))
            tail[-1, 1:] = 0.
            return np.concatenate((prefix, tail[1:]))
    if not moving_end:
        # The original zero-terminal-derivative curve is itself a valid stop.
        full = _sample(track, request.duration, max(HZ, int(np.ceil(request.duration * HZ))))
        full[-1, 1:] = 0.
        return full
    return None


def alternatives(start, original, speed, goal):
    """Shorten, turn right/left, then sidestep when the selected route is blocked."""
    p, v, _ = start
    delta = original.endpoint - p
    if np.linalg.norm(delta) < 1e-6:
        delta = goal - p
    if np.linalg.norm(delta) < 1e-6:
        return
    direction = delta / np.linalg.norm(delta)
    right = np.array([direction[1], -direction[0]])
    for forward, lateral in ((.80, 0.), (.75, .65), (.75, -.65),
                             (.38, 0.), (0., .92), (0., -.92), (-.55, 0.)):
        point = p + forward * direction + lateral * right
        yield Request(reachable_waypoint(p, point, v, 2., speed, ACCEL))


def local_proposal(start, preferred, speed, goal, boxes, neighbours, backups=()):
    """Only local estimates enter here. Neighbours are (position, velocity) pairs."""
    def candidates():
        yield 'policy', preferred
        for option in backups:
            yield 'search', option
        for option in alternatives(start, preferred, speed, goal):
            yield 'avoid', option

    def conflict(path, dt, p, v):
        if pair_gap(path, p + dt * v) < BUFFER:
            return True
        # During a close pass a neighbour may brake instead of coasting.
        speed_estimate = np.linalg.norm(v)
        if speed_estimate > 1e-6:
            tau = speed_estimate / ACCEL
            t = np.minimum(dt, tau)
            if pair_gap(path, p + (t - .5 * t**2 / tau) * v) < BUFFER:
                return True
        # At a simultaneous start, a stationary estimate can make BOTH cars
        # claim the free space between them. Also test a symmetric approach.
        return (np.linalg.norm(start[1]) < .05 and speed_estimate < .05
                and pair_gap(path, p - (path - path[0])) < BUFFER)

    rejects = dict(dynamics=0, static=0, vehicles=0)
    for label, option in candidates():
        track = reserve(start, option, speed)
        if track is None:
            rejects['dynamics'] += 1
            continue
        path = track[:, 0]
        # Stay inside the original E52/E53 planning domain even at the end of
        # a stop. A restart outside it would invalidate every search candidate.
        if np.max(np.abs(path)) > 9. or not static_clear(path, boxes, BUFFER):
            rejects['static'] += 1
            continue
        # Predict the peer for one decision interval, then hold its estimate.
        dt = np.minimum(1., np.arange(len(path))[:, None] / HZ)
        if any(conflict(path, dt, p, v) for p, v in neighbours):
            rejects['vehicles'] += 1
            continue
        return track, dict(choice=label, rejected=rejects)
    return None, dict(choice='reserve', rejected=rejects)


def clearance(tracks, boxes):
    static = {NAMES[i]: static_gap(t[:, 0], boxes) for i, t in enumerate(tracks)}
    pairs = {NAMES[i]+'-'+NAMES[j]: pair_gap(tracks[i][:, 0], tracks[j][:, 0])
             for i, j in PAIRS}
    return dict(static=static, pairs=pairs)


def verify(tracks, boxes):
    if len(tracks) != 4:
        raise ValueError('four vehicles required')
    for i, track in enumerate(tracks):
        if (track.shape[1:] != (3, 2) or len(track) <= HZ or not np.isfinite(track).all()
                or np.max(np.abs(track[-1, 1:])) > 1e-8
                or np.max(np.linalg.norm(track[:, 1], axis=1)) > SPEED[i] + 1e-8
                or np.max(np.linalg.norm(track[:, 2], axis=1)) > ACCEL + 1e-8):
            raise ValueError(f'invalid motion or missing stop for {NAMES[i]}')
    gaps = clearance(tracks, boxes)
    if min(min(group.values()) for group in gaps.values()) < BUFFER:
        raise ValueError(f'insufficient clearance in reservation: {gaps}')
    return gaps


def veto_conflicts(accepted, proposals, vetoed, boxes):
    """What would conflict if this car alone replaced its stop with its proposal?"""
    conflicts = {}
    for name in vetoed:
        i = NAMES.index(name)
        path = proposals[i][:, 0]
        gaps = {'static': static_gap(path, boxes)}
        gaps.update({NAMES[j]: pair_gap(path, t[:, 0])
                     for j, t in enumerate(accepted) if j != i})
        conflicts[name] = {k: v for k, v in gaps.items() if v < BUFFER}
    return conflicts


def simulator_veto(previous, proposals, boxes, cycle):
    """Accept the largest safe subset. Never generate or improve policy actions.

    This centralized check sees the true world. It may only replace a proposed
    motion with its previously verified stop. Ties rotate across vehicles.
    """
    order = [(cycle + k) % 4 for k in range(4) if proposals[(cycle + k) % 4] is not None]
    for i in order:
        if not np.allclose(proposals[i][0], previous[i][0], atol=1e-8, rtol=0.):
            raise ValueError(f'discontinuity for {NAMES[i]}')
    for n in range(len(order), -1, -1):
        for selected in combinations(order, n):
            paths = [proposals[i] if i in selected else previous[i] for i in range(4)]
            if any(not static_clear(paths[i][:, 0], boxes, BUFFER) for i in selected):
                continue
            if any(pair_gap(paths[i][:, 0], paths[j][:, 0]) < BUFFER for i, j in PAIRS):
                continue
            verify(paths, boxes)
            return paths, [NAMES[i] for i in order if i not in selected]
    raise RuntimeError('lost the previously verified braking reservation')
