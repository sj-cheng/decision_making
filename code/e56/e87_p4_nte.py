"""Cumulative E87 NTE-local repairs. Only LocalView data enters the search.

1 updates leaf metadata, 2 also checks swept discs and retains captured bodies,
3 also predicts the decoded pursuers' first second. The common executor still
owns full feasibility, braking and veto. The evader heuristic, root scan,
32 simulations and five-ply bound are retained from the pilot.
"""
from itertools import combinations
from math import ceil, hypot, sqrt

import numpy as np
import torch
from numba import njit

from e87_ntelocal import Network, Node, Supervisor, features, limit
from e87_p1.nte import decode, encode
from e87_p1.nte.author import search_root
from e87_p1_search import bounded_direction

__all__ = ['Network', 'Supervisor', 'decision', 'search', 'warmup']

# Substitute decode's endpoint into the T=2 pass-through quintic. Columns
# multiply p0, v0, (v_terminal - v0), a0 respectively. The final two rows
# give velocity and acceleration at t=1.
_t = np.arange(101) / 100.
_d = _t**3 / 3 - _t**4 / 8 + _t**5 / 80
_a = _t**2 / 2 - 5 * _t**3 / 12 + _t**4 / 8 - _t**5 / 80
_BASIS = np.vstack((np.column_stack((np.ones_like(_t), _t, _d, _a)),
                    [0., 1., 9/16, 3/16], [0., 0., 3/4, -1/4]))


def first_second(p, v, a0, action):
    """Return 101 positions then the 1 s velocity and acceleration."""
    terminal = limit(v + 2. * action, 1.125)
    return _BASIS @ np.array([p, v, terminal - v, a0])


@njit(cache=True)
def _near(path, points, radius):
    """Segment-to-point-cloud test, also used on relative paths vs zero."""
    xmin = xmax = path[0, 0]
    ymin = ymax = path[0, 1]
    for x, y in path:
        xmin, xmax = min(x, xmin), max(x, xmax)
        ymin, ymax = min(y, ymin), max(y, ymax)
    for px, py in points:
        if not (xmin-radius <= px <= xmax+radius and ymin-radius <= py <= ymax+radius):
            continue
        for k in range(1, len(path)):
            x, y = path[k-1, 0], path[k-1, 1]
            dx, dy = path[k, 0]-x, path[k, 1]-y
            x, y = x-px, y-py
            t = min(1., max(0., -(x*dx + y*dy) / max(1.e-24, dx*dx + dy*dy)))
            if (x+t*dx)**2 + (y+t*dy)**2 < radius**2:
                return True
    return False


_ZERO = np.zeros((1, 2))


def warmup():
    """Prime both writable and read-only array signatures before forking."""
    points = _ZERO.copy()
    _near(np.zeros((2, 2)), points, .6)
    points.setflags(write=False)
    _near(np.zeros((2, 2)), points, .6)


def leaf_features(node, ego, view):
    x = features(node.s, ego, view)
    x[4:6] = node.acc[ego] / 1.5
    x[6] = (view.time + node.depth) / 80.
    x[7] = np.count_nonzero(node.s[:2, 5] < 0) / 2.
    return x


class Model:
    def __init__(self, view, level):
        if level not in (1, 2, 3):
            raise ValueError('NTE repair level must be 1, 2 or 3')
        self.level = level
        root, self.ego = search_root(encode(view))
        s = root[:24].astype(float).reshape(4, 6)
        s[s[:, 4] > 2.5, 5] = 0.
        s[:, :2] = np.clip(s[:, :2] + s[:, 2:4]*s[:, 4, None], -9., 9.)
        # Avoid losing precision in the actual starting state for decode.
        if level == 3:
            s[self.ego, :2], s[self.ego, 2:4] = view.position, view.velocity
        self.top = Node(s)
        self.top.depth = 0
        self.top.acc = np.zeros((4, 2))
        self.top.acc[self.ego] = view.acceleration
        self.points = view.points
        self.scanning = bounded_direction(view)
        contacts = view.detections
        if len(contacts):
            known = s[s[:, 5] > 0, :2]
            contacts = contacts[np.linalg.norm(contacts[:, None]-known, axis=2).min(axis=1) > .35]
        # A captured ID alone carries no location. Keep anonymous returns,
        # and retain any explicitly supplied stopped track without pursuing it.
        stopped = [t.position for t in view.targets if t.id in view.captured]
        if level >= 2 and stopped:
            contacts = np.vstack((contacts, stopped))
        self.contacts = contacts
        self.known = tuple(np.flatnonzero(s[:, 5] > 0))
        self.pairs = tuple(combinations(self.known, 2))

    def actions(self, parent, turn, rng, explore, mu, sd):
        s = parent.s
        active = [i for i in (0, 1) if s[i, 5] > 0]
        team = [i for i in (2, 3) if s[i, 5] > 0]
        joint = np.zeros((4, 2))
        for i in team + active:
            others = active if i >= 2 else team
            d = self.scanning
            if others:
                j = min(others, key=lambda k: hypot(*(s[i, :2]-s[k, :2])))
                d = (s[j, :2]-s[i, :2]) * (1 if i >= 2 else -1)
            a = limit(d*10, 1.125 if i >= 2 else 1.5) - s[i, 2:4]
            if i == turn:
                a += rng.normal(0., .88, size=2)
            if i == self.ego and parent is self.top and rng.random() > .45 + explore*.55:
                a = mu + sd*rng.normal(size=2)
            joint[i] = limit(a, 1.5)
        return joint

    def move(self, parent, joint):
        s, ego = parent.s, self.ego
        new, acc = s.copy(), np.zeros((4, 2))
        active = [i for i in (0, 1) if s[i, 5] > 0]
        team = [i for i in (2, 3) if s[i, 5] > 0]
        paths = np.empty((4, 101 if self.level == 3 else 2, 2))
        paths[:] = s[:, None, :2]
        blocked = set()
        penalty = 0.

        def hold(i):
            paths[i] = s[i, :2]
            new[i, :2] = s[i, :2]
            new[i, 2:4] = acc[i] = 0.
            blocked.add(i)

        for i in team + active:
            p, v = s[i, :2], s[i, 2:4]
            if self.level == 3 and i >= 2:
                tr = first_second(p, v, parent.acc[i], joint[i])
                paths[i], new[i, 2:4], acc[i] = tr[:-2], tr[-2], tr[-1]
                new[i, :2] = paths[i, -1]
            else:
                vel = limit(v + joint[i], 1.125 if i >= 2 else 1.5)
                new[i, 2:4], acc[i] = vel, vel-v
                delta = .5*(vel+v)
                new[i, :2] = p + delta
                if self.level == 3:
                    paths[i] = p + _t[:, None]*delta
                else:
                    paths[i, -1] = new[i, :2]
            if (np.abs(paths[i]).max() > 9.
                    or _near(paths[i], self.points, .3)
                    or _near(paths[i], self.contacts, .6)):
                hold(i)
                if i == ego:
                    penalty += .35
            if i != ego:
                new[i, 4] += 1.

        if self.level == 1:
            for i in team + active:
                if i != ego and _near(paths[i]-paths[ego], _ZERO, .6):
                    penalty += .45
        else:
            # Reject both colliding motions. Holding one vehicle can turn a
            # previously clear path into a conflict, so recheck to closure.
            # Tree captures remain in self.pairs, stationary at their last pose.
            while True:
                collisions = set()
                for i, j in self.pairs:
                    if _near(paths[i]-paths[j], _ZERO, .6):
                        collisions.update((i, j))
                if ego in collisions and ego not in blocked:
                    penalty += .45
                if not collisions - blocked:
                    break
                for i in collisions - blocked:
                    hold(i)

        gain = 0.
        for j in active:
            prev = min(hypot(*(s[i, :2]-s[j, :2])) for i in team)
            d = min(hypot(*(new[i, :2]-new[j, :2])) for i in team)
            gain += .14*(prev-d)
            for i in team:
                line = new[[i, j], :2]
                distance = hypot(*(line[0]-line[1]))
                if self.level >= 2 and (distance < .6 or i in blocked):
                    continue
                if distance < 1. and not _near(line, self.points, .06):
                    gain += 2.
                    new[j, 5] = -1.
                    new[j, 2:4] = acc[j] = 0.
                    break
        if not active:
            gain += .05*(new[ego, :2]-s[ego, :2]) @ self.scanning
        child = Node(new, joint, gain-penalty)
        child.acc, child.depth, child.blocked = acc, parent.depth+1, ego in blocked
        return child


@torch.inference_mode()
def search(v, net, rng, explore, level=3):
    model = Model(v, level)
    top, ego = model.top, model.ego
    initial = features(top.s, ego, v)
    mu, logstd, _ = net(torch.from_numpy(initial[None]))
    mu, sd = mu[0].numpy(), logstd[0].exp().numpy()
    for _ in range(32):
        node = top
        path = [node]
        for d in range(5):
            turn = (ego+d) % 4
            if node.s[turn, 5] <= 0:
                turn = ego
            if len(node.children) <= ceil(1.2*node.visits**.45):
                joint = model.actions(node, turn, rng, explore, mu, sd)
                child = model.move(node, joint)
                node.children.append(child)
                node = child
                path.append(node)
                break
            sign = 1 if turn >= 2 else -1
            bonus = .6*node.visits**.25
            node = max(node.children, key=lambda c: sign*c.score/c.visits + bonus/sqrt(c.visits))
            path.append(node)
            if (node.s[:2, 5] < 0).all():
                break
        g = 0.
        if explore < 1. and not (node.s[:2, 5] < 0).all():
            leaf = leaf_features(node, ego, v)
            g = .18*(1-explore)*float(net(torch.from_numpy(leaf[None]))[-1].clamp(-3, 6).item())
        for item in reversed(path):
            g = item.reward + .99*g
            item.visits += 1
            item.score += g
    options = top.children
    if level >= 2:
        # If every proposal conflicts, the shared executor still has its
        # alternatives and verified braking reserve.
        options = [c for c in options if not c.blocked] or options
    best = max(options, key=lambda c: (c.visits, c.score/c.visits))
    return initial, best.act[ego]


def decision(net, v, rng, explore, level=3):
    x, a = search(v, net, rng, explore, level)
    return np.r_[x, a].astype('f'), decode(v, a)
