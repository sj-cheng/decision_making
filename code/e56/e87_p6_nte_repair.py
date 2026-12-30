"""Local A5R forward model. Never read world geometry or simulator identities."""
from math import hypot
import numpy as np
from numba import njit

import e87_p4_nte as old


@njit(cache=False)
def matches(paths, status, points):
    """First sample per target, with distance priority and stable P/E ties.

    The cloud and the 6 cm tolerance are the original NTE local LOS estimate.
    The actual simulator uses exact boxes. Overlapping local estimates are
    excluded: the common executor never accepts such vehicle trajectories.
    """
    hit = np.full(2, -1, dtype=np.int64)
    by = np.full(2, -1, dtype=np.int64)
    line = np.empty((2,2))
    for k in range(101):
        if (status[0] <= 0 or hit[0] >= 0) and (status[1] <= 0 or hit[1] >= 0):
            break
        used = -1
        for _ in range(2):
            distance, bestp, beste = 1., -1, -1
            for i in (2,3):
                if status[i] <= 0 or i == used:
                    continue
                for j in (0,1):
                    if status[j] <= 0 or hit[j] >= 0:
                        continue
                    dx = paths[i,k,0]-paths[j,k,0]
                    dy = paths[i,k,1]-paths[j,k,1]
                    d = np.sqrt(dx*dx+dy*dy)
                    if d < .6 or d >= distance:
                        continue
                    line[0] = paths[i,k]
                    line[1] = paths[j,k]
                    if not old._near(line, points, .06):
                        distance, bestp, beste = d, i, j
            if beste < 0:
                break
            hit[beste], by[beste] = k, bestp
            used = bestp
    return hit, by


def warmup():
    cloud = np.empty((0,2))
    cloud.setflags(write=False)
    matches(np.zeros((4,101,2)), np.ones((4,6))[:,5], cloud)


class Factory:
    """A per-pursuer, per-game short memory for stationary anonymous returns.

    Require a capture bit and two consecutive observations of the same centre.
    Keep at most one anonymous hypothesis per reported capture, for at most
    2.5 seconds without confirmation. No position follows from a capture bit.
    """
    def __init__(self):
        self.previous = np.empty((0,2))
        self.stopped = []

    def __call__(self, view):
        model = Model(view, 3)
        current = model.contacts
        def near(p, cloud, tol):
            return any(hypot(*(p-q)) <= tol for q in cloud)
        stationary = []
        if view.captured:
            stationary = [p for p in current if near(p, self.previous, .001)]
        self.previous = current
        known = model.top.s[model.top.s[:,5] > 0, :2]
        unseen = [item for item in self.stopped
                  if view.time-item[0] <= 2.5 and not near(item[1], view.detections, .35)
                  and not near(item[1], known, .35)]
        self.stopped = ([(view.time,p) for p in stationary] + unseen)[:len(view.captured)]
        retained = [p for t,p in self.stopped if t < view.time]
        if retained:
            model.contacts = np.vstack((current, retained))
        model.diagnostics = dict(captured_bits=len(view.captured), stationary=len(stationary),
                                 retained=len(retained), predicted_hits=0, before_end=0)
        return model


class Model(old.Model):
    def move(self, parent, joint):
        # P4 level 3 local rollout and collision closure. Retain paths through
        # sample 100 even for mid-cycle hits, as in e87_body.advance.
        s, ego = parent.s, self.ego
        new, acc = s.copy(), np.zeros((4,2))
        active = [i for i in (0,1) if s[i,5] > 0]
        team = [i for i in (2,3) if s[i,5] > 0]
        paths = np.empty((4,101,2))
        paths[:] = s[:,None,:2]
        blocked = set()
        penalty = 0.

        def hold(i):
            paths[i] = s[i,:2]
            new[i,:2] = s[i,:2]
            new[i,2:4] = acc[i] = 0.
            blocked.add(i)

        for i in team + active:
            p, v = s[i,:2], s[i,2:4]
            if i >= 2:
                tr = old.first_second(p,v,parent.acc[i],joint[i])
                paths[i],new[i,2:4],acc[i] = tr[:-2],tr[-2],tr[-1]
                new[i,:2] = paths[i,-1]
            else:
                vel = old.limit(v+joint[i],1.5)
                new[i,2:4],acc[i] = vel,vel-v
                delta = .5*(vel+v)
                new[i,:2] = p+delta
                paths[i] = p+old._t[:,None]*delta
            if (np.abs(paths[i]).max() > 9. or old._near(paths[i],self.points,.3)
                    or old._near(paths[i],self.contacts,.6)):
                hold(i)
                if i == ego:
                    penalty += .35
            if i != ego:
                new[i,4] += 1.
        while True:
            collisions = set()
            for i,j in self.pairs:
                if old._near(paths[i]-paths[j],old._ZERO,.6):
                    collisions.update((i,j))
            if ego in collisions and ego not in blocked:
                penalty += .45
            if not collisions-blocked:
                break
            for i in collisions-blocked:
                hold(i)
        gain = 0.
        if active:
            hits,_ = matches(paths,s[:,5],self.points)
            for j in active:
                prev = min(hypot(*(s[i,:2]-s[j,:2])) for i in team)
                d = min(hypot(*(new[i,:2]-new[j,:2])) for i in team)
                gain += .14*(prev-d)
                if hits[j] >= 0:
                    gain += 2.
                    new[j,5] = -1.
                    new[j,2:4] = acc[j] = 0.
                    self.diagnostics['predicted_hits'] += 1
                    self.diagnostics['before_end'] += int(hits[j] < 100)
        else:
            gain += .05*(new[ego,:2]-s[ego,:2]) @ self.scanning
        child = old.Node(new,joint,gain-penalty)
        child.acc,child.depth,child.blocked = acc,parent.depth+1,ego in blocked
        return child
