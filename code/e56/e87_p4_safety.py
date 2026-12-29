"""E87 fixed-budget S9 feasibility, one-second local ranking and branch features.

Every arm consumes the complete frozen B2 menu and all generic detours, even
after a feasible policy request. Only the ranking changes. After propose(),
car.candidates holds safe reservations for that decision in proposal order.
For a branch call car.select(candidate.index) on this same state and submit
the returned reservation to the normal simulator veto. Keep the B2 plan for
the communication protocol, as in the original S9 executor.
"""
from dataclasses import dataclass
import numpy as np

from e87_p0 import (ACCEL, BUFFER, HZ, RADIUS, SPEED, Request, alternatives,
                    measured_edges, pair_gap, reserve, sim, static_gap)

ARMS = ('F0', 'F1', 'F2')
B2_BUDGET, DETOUR_BUDGET = 8, 7
_angles = np.arange(8) * (np.pi / 4)
_EXITS = np.column_stack((np.cos(_angles), np.sin(_angles)))

FEATURE_NAMES = (
    'index', 'policy', 'search', 'avoid', 'duration', 'through',
    'dx', 'dy', 'vx', 'vy', 'ax', 'ay', 'next_vx', 'next_vy',
    'goal_dx', 'goal_dy', 'goal_progress', 'endpoint_progress',
    'static_gap', 'vehicle_gap', 'margin', 'brake_seconds', 'brake_distance',
    'track_count', 'track_weight', 'target_age', 'target_distance',
    'target_next_distance', 'pursuit_progress', 'visibility',
    'peer_present', 'peer_age', 'peer_distance', 'peer_next_distance',
    'peer_dx', 'peer_dy', 'peer_vx', 'peer_vy', 'marginal_coverage', 'f1', 'f2',
)


@dataclass(frozen=True)
class Candidate:
    index: int
    label: str
    motion: np.ndarray
    features: np.ndarray
    static_gap: float
    vehicle_gap: float
    score: float
    f1: float
    f2: float


def _requests(start, primary, speed, goal, menu):
    requests = [('policy', primary)]
    requests.extend(('search', item) for item in menu)
    if len(requests) > B2_BUDGET:
        raise ValueError('unexpected frozen B2 menu size')
    detours = list(alternatives(start, primary, speed, goal))
    if len(detours) > DETOUR_BUDGET:
        raise ValueError('unexpected detour menu size')
    requests.extend(('avoid', item) for item in detours)
    return requests


def _check(start, speed, request, boxes, near, margin, velocity, row):
    """The S9 hard checks in e87_safety.choose, without its soft score or exits."""
    motion = reserve(start, request, speed)
    if motion is None:
        row['reason'] = 'dynamics'
        return None
    path = motion[:, 0]
    gap = static_gap(path, boxes)
    row['static_gap'] = float(gap)
    if gap < margin or np.abs(path).max() > 9.:
        row['reason'] = 'static'
        return None
    times = np.arange(len(path))[:, None] / HZ
    dt = np.minimum(times, 1.)
    closest = 100.
    for p, v in near:
        vel = np.linalg.norm(v)
        g = pair_gap(path, p + dt*v)
        if vel > 1e-6:
            tau = vel / ACCEL
            t = np.minimum(dt, tau)
            g = min(g, pair_gap(path, p + (t - .5*t*t/tau)*v),
                    pair_gap(path, p + times*v))
        if velocity < .05 and vel < .05:
            g = min(g, pair_gap(path, p - (path - path[0])))
        pad = np.clip(np.linalg.norm(p - start[0]) - 2*RADIUS - 1e-7, BUFFER, .05)
        if g < pad:
            row.update(reason='vehicles', vehicle_gap=float(g), vehicle_pad=float(pad))
            return None
        closest = min(g, closest)
    row['vehicle_gap'] = float(closest)
    return motion


def _coverage(position, exits):
    # Smooth control over eight directions one metre from the predicted target.
    return np.maximum(0., 1. - np.linalg.norm(exits - position, axis=1) / 3.)


def _context(o):
    """Predict from the local camera memory and latest received state only."""
    peer, peer_age, peer_v = None, 0., np.zeros(2)
    if o.peer_messages:
        msg = o.peer_messages[-1]
        age = o.timestamp - msg.timestamp
        if 0 <= age <= 4.:
            peer_age, peer_v = age, msg.velocity
            peer = msg.pose + age*peer_v
    targets = []
    for tid, track in o.belief.tracks.items():
        age = o.timestamp - track.timestamp
        if tid in o.belief.captured or not 0 <= age <= 5.:
            continue
        v = track.velocity * min(1., SPEED[0]/max(1e-8, np.linalg.norm(track.velocity)))
        point = np.clip(track.position + (age + 1.)*v, -9., 9.)
        distance = np.linalg.norm(point - o.pose)
        weight = track.confidence * np.exp(-.6*age) / (1. + distance/4.)
        exits = point + _EXITS
        covered = None if peer is None else _coverage(peer + peer_v, exits)
        targets.append((point, distance, age, weight, exits, covered))
    return peer, peer_age, peer_v, targets


def _rank(arm, o, goal, boxes, context, margin, request, row, motion):
    pos, velocity, acceleration = motion[0]
    end, end_v, _ = motion[HZ]
    displacement = end - pos
    heading = (displacement / np.linalg.norm(displacement)
               if np.linalg.norm(displacement) > 1e-6 else
               np.array([np.cos(o.heading), np.sin(o.heading)]))
    distance = np.linalg.norm(goal - pos)
    progress = distance - np.linalg.norm(goal - end)
    endpoint_progress = distance - np.linalg.norm(goal - request.endpoint)
    peer, peer_age, peer_v, targets = context
    peer_delta = np.zeros(2) if peer is None else peer - pos
    peer_next = 0. if peer is None else np.linalg.norm(peer + peer_v - end)
    weight_sum = sum(t[3] for t in targets)
    pursuit = visibility = marginal = 0.
    age_mean = target_distance = next_distance = 0.
    for point, initial, age, weight, exits, covered in targets:
        delta = point - end
        dist = np.linalg.norm(delta)
        # Accessible camera envelope (+/-90 deg gimbal and +/-30 deg FOV).
        # This is a visibility proxy, not a future detection or tracker update.
        visible = (1e-9 < dist <= 20. and heading @ delta >= -.5*dist
                   and static_gap(np.stack((end, point)), boxes, radius=.035) > 0.)
        age_mean += weight*age
        target_distance += weight*initial
        next_distance += weight*dist
        pursuit += weight*(initial - dist)
        visibility += weight*float(visible)
        if covered is not None:
            marginal += weight*np.maximum(0., _coverage(end, exits) - covered).mean()
    # Bound the total contribution without renormalizing away stale-track decay.
    norm = max(1., weight_sum)
    pursuit, visibility, marginal = pursuit/norm, visibility/norm, marginal/norm
    marginal *= np.exp(-peer_age)
    # The first two terms retain the B2 goal metric. No phase switch or ID rule.
    f1 = float(progress + .25*endpoint_progress + .6*pursuit + .3*visibility)
    f2 = float(f1 + .55*marginal)
    index, label = row['index'], row['label']
    score = {'F0': -float(index), 'F1': f1, 'F2': f2}[arm]
    gap, closest = row['static_gap'], row['vehicle_gap']
    mass = max(weight_sum, 1e-8)
    features = np.asarray([
        index, label == 'policy', label == 'search', label == 'avoid',
        request.duration, request.through, *displacement, *velocity, *acceleration,
        *end_v, *(goal - pos), progress, endpoint_progress, gap, closest, margin,
        (len(motion) - HZ - 1)/HZ, np.linalg.norm(motion[-1, 0] - end),
        len(targets), weight_sum, age_mean/mass, target_distance/mass, next_distance/mass,
        pursuit, visibility, peer is not None, peer_age, np.linalg.norm(peer_delta),
        peer_next, *peer_delta, *peer_v, marginal, f1, f2,
    ], dtype=np.float32)
    if features.shape != (len(FEATURE_NAMES),) or not np.isfinite(features).all():
        raise ValueError('invalid candidate features')
    row.update(score=score, f1=f1, f2=f2, prefix_end=end.tolist())
    return Candidate(index, label, motion, features, gap, closest, score, f1, f2)


def enumerate_candidates(arm, o, detections, primary, goal, menu):
    """Return safe candidates and a serializable audit including rejected requests."""
    if arm not in ARMS:
        raise ValueError(arm)
    start = np.stack((o.pose, o.velocity, o.acceleration))
    speed = SPEED[o.agent_id+2]
    near = sim.neighbours(detections, o.peer_messages, o.timestamp, o.belief.tracks.values())
    boxes = measured_edges(o)
    velocity = np.linalg.norm(start[1])
    requested = min(.05, .01 + .09*velocity**2/(2*ACCEL))
    margin = float(np.clip(static_gap(start[:1], boxes) - 1e-7, BUFFER, requested))
    context = _context(o)
    rows, candidates = [], []
    rejected = dict(static=0, vehicles=0, dynamics=0)
    for index, (label, request) in enumerate(_requests(start, primary, speed, goal, menu)):
        row = dict(index=index, label=label, endpoint=request.endpoint.tolist(),
                   duration=float(request.duration), through=bool(request.through),
                   reason=None, score=None)
        rows.append(row)
        motion = _check(start, speed, request, boxes, near, margin, velocity, row)
        if motion is None:
            rejected[row['reason']] += 1
            continue
        candidates.append(_rank(arm, o, goal, boxes, context, margin, request, row, motion))
    info = dict(arm=arm, margin=margin, rejected=rejected, candidates=rows,
                first_feasible_index=candidates[0].index if candidates else -1,
                goal=goal.tolist(), requested=primary.endpoint.tolist(),
                camera=list(o.camera_visible_ids), detections=len(detections))
    return tuple(candidates), info


class SafetyCar(sim.Pursuer):
    def __init__(self, *args, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args)
        self.arm = arm
        self.candidates = ()
        self._audit = None

    def select(self, index):
        """Select only a feasible original index. -1 is reserved for an empty set."""
        if self._audit is None:
            raise RuntimeError('propose must run before select')
        if index == -1 and not self.candidates:
            return None, dict(self._audit, choice='reserve', selected_index=-1)
        for candidate in self.candidates:
            if candidate.index == index:
                return candidate.motion, dict(self._audit, choice=candidate.label,
                                              selected_index=candidate.index)
        raise ValueError(f'unavailable candidate {index}')

    def propose(self, o, detections):
        self.planner.driver.current_captured = len(o.belief.captured)
        plans, _ = self.planner({self.i: o}, {self.i: self.controller}, None)
        plan = plans[self.i]
        primary = Request(plan.endpoint, plan.duration, plan.pass_through)
        menu = sim.backups(plan, self.planner, self.controller, o)
        self.candidates, self._audit = enumerate_candidates(
            self.arm, o, detections, primary, self.planner.goal, menu)
        best = max(self.candidates, key=lambda c: c.score, default=None)
        motion, info = self.select(best.index if best is not None else -1)
        return plan, motion, info
