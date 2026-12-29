"""P0 local safety and post-capture interception variants. No simulator truth."""
import numpy as np

import e87_body as sim
from e87_body_motion import ACCEL, BUFFER, HZ, Request, SPEED, alternatives, reserve
from solvers.disc_geometry import RADIUS, pair_gap, static_clear, static_gap
from solvers.e50_distributed_geometry import reachable_waypoint

ARMS = {'safe05': (.05, False), 'safe10': (.10, False),
        'intercept': (0., True), 'joint05': (.05, True)}


def unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-8)


class Interceptor:
    """Near car continues pressure. Second car heads ahead and across the escape route."""
    def __init__(self):
        self.blocking = None
        self.side = None
        self.last = -100.

    def goal(self, o, learned):
        if len(o.belief.captured) != 1 or not o.peer_messages:
            return learned, 'base'
        t = o.belief.tracks.get(1 - next(iter(o.belief.captured)))
        msg = o.peer_messages[-1]
        now = o.timestamp
        if (t is None or not 0 <= now-t.timestamp <= 1.25
                or not 0 <= now-msg.timestamp <= .5):
            return learned, 'base'
        v = t.velocity * min(1., SPEED[0]/max(np.linalg.norm(t.velocity), 1e-8))
        target = t.position + v*(now-t.timestamp)
        peer = msg.pose + msg.velocity*(now-msg.timestamp)
        distance = np.linalg.norm(target-o.pose)
        gap = distance - np.linalg.norm(target-peer)
        if now-self.last > 2.:
            self.side = None
            self.blocking = gap > 0. if abs(gap) > .4 else o.agent_id == 1
        elif abs(gap) > .8:
            self.blocking = gap > 0.
        self.last = now
        # Avoid a wide flank on the last approach. Never delay a close capture.
        if not self.blocking or distance < 1.8:
            return learned, 'press'
        forward = unit(v) if np.linalg.norm(v) > .25 else unit(target-peer)
        normal = np.array([-forward[1], forward[0]])
        peer_side = np.dot(peer-target, normal)
        if self.side is None or abs(peer_side) > .8:
            self.side = -1. if peer_side > 0. else 1.
        lead = min(2., .45 * distance)
        flank = self.side * min(1.25, .28 * distance)
        aim = target + forward*lead + normal*flank
        return np.clip(.8*aim + .2*learned, -8.95, 8.95), 'block'


def proposals(plan, planner, ctrl, o, goal, role):
    original = Request(plan.endpoint, plan.duration, plan.pass_through)
    menu = sim.backups(plan, planner, ctrl, o)
    if role != 'block':
        return original, menu
    projected = reachable_waypoint(o.pose, goal, o.velocity, 2., SPEED[2], ACCEL)
    # Prefer the same learned local menu, reranked for the blocking goal.
    rows = ctrl.last_search['root']
    features = planner.menus.get(o.agent_id)
    if features is None or not rows:
        return Request(projected, through=True), (original,)
    delta = goal - o.pose
    cost = (np.linalg.norm(features[:, 44:46] - delta, axis=1)
            + .25*np.linalg.norm(features[:, :2]-delta, axis=1))
    ordered = [Request(np.asarray(rows[i]['endpoint']), rows[i]['duration'],
                       rows[i]['pass_through']) for i in np.argsort(cost, kind='stable')]
    return Request(projected, through=True), ordered


def measured_edges(o):
    # Keep prior returns. Join adjacent current beams only on a measured
    # horizontal or vertical face. Never bridge a jump in range or a missing ray.
    points = o.local_map.points
    boxes = np.repeat(points[:, :, None], 2, axis=2)
    scan = o.lidar_scan
    hits = o.pose + scan.ranges[:, None]*np.column_stack((np.cos(scan.angles), np.sin(scan.angles)))
    other = np.roll(hits, 1, axis=0)
    valid = (scan.ranges < scan.max_range - 1e-9) & (scan.ranges > 1e-9)
    delta = np.abs(other-hits)
    keep = valid & np.roll(valid, 1) & (delta.min(axis=1)<1e-7) & (delta.max(axis=1)<.28)
    faces = np.stack((np.minimum(hits, other), np.maximum(hits, other)), axis=2)
    return np.concatenate((boxes, faces[keep]))


def safe_local(start, preferred, speed, goal, boxes, neighbours, backups, margin):
    p, v, _ = start
    # Some legal starts lie inside the requested margin. Keep their current
    # measured gap and let them exit without weakening the hard body check.
    pad = np.clip(static_gap(p[None], boxes) - 1e-7, BUFFER, margin)
    rejects = dict(dynamics=0, static=0, vehicles=0)
    def options():
        yield 'policy', preferred
        for item in backups:
            yield 'search', item
        # Try a tangent around the closest measured wall before generic turns.
        if len(boxes):
            nearest = np.clip(p, boxes[:, :, 0], boxes[:, :, 1]) - p
            normal = unit(nearest[np.linalg.norm(nearest, axis=1).argmin()])
            tangent = np.array([-normal[1], normal[0]])
            if tangent @ (goal-p) < 0.:
                tangent *= -1.
            for sign in (1., -1.):
                q = p + 1.25*sign*tangent - .25*normal
                yield 'tangent', Request(reachable_waypoint(p, q, v, 2., speed, ACCEL), through=True)
        for item in alternatives(start, preferred, speed, goal):
            yield 'avoid', item

    def vehicle_risk(path, dt, position, velocity):
        separation = np.linalg.norm(p-position) - 2*RADIUS
        extra = np.clip(separation - 1e-7, BUFFER, .05)
        # Test coasting and braking, including the interval while ego brakes.
        if pair_gap(path, position + np.minimum(dt, 1.)*velocity) < extra:
            return True
        speed_other = np.linalg.norm(velocity)
        if speed_other > 1e-6:
            tau = speed_other/ACCEL
            t = np.minimum(dt, tau)
            if pair_gap(path, position + (t-.5*t*t/tau)*velocity) < extra:
                return True
            if pair_gap(path, position + dt*velocity) < extra:
                return True
        if np.linalg.norm(v)<.05 and speed_other<.05:
            return pair_gap(path, position - (path-p)) < extra
        return False

    for label, request in options():
        track = reserve(start, request, speed)
        if track is None:
            rejects['dynamics'] += 1
            continue
        path = track[:, 0]
        if np.max(np.abs(path)) > 9. or not static_clear(path, boxes, pad):
            rejects['static'] += 1
            continue
        dt = np.arange(len(path))[:, None]/HZ
        if any(vehicle_risk(path, dt, x, u) for x, u in neighbours):
            rejects['vehicles'] += 1
            continue
        return track, dict(choice=label, rejected=rejects, local_pad=float(pad))
    return None, dict(choice='reserve', rejected=rejects, local_pad=float(pad))


class P0Car(sim.Pursuer):
    def __init__(self, *args, arm):
        super().__init__(*args)
        self.margin, self.intercept = ARMS[arm]
        self.roles = Interceptor()

    def propose(self, obs, detections):
        self.planner.driver.current_captured = len(obs.belief.captured)
        plans, _ = self.planner({self.i: obs}, {self.i: self.controller}, None)
        plan = plans[self.i]
        goal, role = self.planner.goal, 'base'
        if self.intercept:
            goal, role = self.roles.goal(obs, goal)
        preferred, extra = proposals(plan, self.planner, self.controller, obs, goal, role)
        boxes = (measured_edges(obs) if self.margin else
                 np.repeat(obs.local_map.points[:, :, None], 2, axis=2))
        neighbours = sim.neighbours(detections, obs.peer_messages, obs.timestamp, obs.belief.tracks.values())
        args = (np.stack((obs.pose, obs.velocity, obs.acceleration)), preferred, SPEED[self.i+2],
                goal, boxes, neighbours, extra)
        motion, details = safe_local(*args, self.margin) if self.margin else sim.local_proposal(*args)
        details.update(goal=goal.tolist(), learned=self.planner.goal.tolist(), role=role,
                       requested=preferred.endpoint.tolist(), detections=len(detections),
                       camera=list(obs.camera_visible_ids), captured=sorted(map(int, obs.belief.captured)))
        return plan, motion, details
