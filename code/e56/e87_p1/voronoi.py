"""Local adaptation of Pierson et al., Algorithm 2, Eq. (10).
https://msl.stanford.edu/papers/pierson_intercepting_2017.pdf#page=5

Clip the pair bisector by the other sites' half-planes and the convex planning
square. E87 obstacles are handled downstream by the common motion layer.
"""
import numpy as np

from e87_p1.api import LocalView, Command
from e87_p1.planar.bridge import command, peer_estimate


def edge_midpoint(ego, target, others, bound=9.):
    """Centroid of a positive-length shared Voronoi boundary, or None."""
    delta = target-ego
    distance = np.linalg.norm(delta)
    if distance < 1e-9:
        return None
    middle = .5*(ego+target)
    tangent = np.array([-delta[1], delta[0]])/distance
    lo, hi = -np.inf, np.inf
    # Each half-plane is expressed as n dot (point - reference) <= b.
    halfplanes = [(axis, np.zeros(2), bound) for axis in np.vstack((np.eye(2), -np.eye(2)))]
    for point in others:
        halfplanes.append((point-ego, .5*(point+ego), 0.))
    for normal, ref, limit in halfplanes:
        a = normal @ tangent
        b = limit - normal @ (middle-ref)
        if abs(a) < 1e-12:
            if b < -1e-10:
                return None
        elif a > 0.:
            hi = min(hi, b/a)
        else:
            lo = max(lo, b/a)
        if hi-lo <= 1e-9:
            return None
    return middle + .5*(lo+hi)*tangent


def aim(ego, peer, targets):
    """Nearest adjacent target, breaking distance ties by target id."""
    ordered = sorted(targets, key=lambda i:(np.linalg.norm(targets[i]-ego), i))
    for i in ordered:
        others = [targets[j] for j in ordered if j!=i]
        if peer is not None:
            others.append(peer)
        mid = edge_midpoint(ego, targets[i], others)
        if mid is not None:
            return mid
    return targets[ordered[0]] if ordered else None


class VoronoiAdapter:
    def propose(self, view: LocalView) -> Command:
        peer = peer_estimate(view)
        targets = {t.id:np.clip(t.position + (view.time-t.time)*t.velocity, -9., 9.)
                   for t in view.targets if t.id not in view.captured and 0 <= view.time-t.time <= 1.25}
        q = aim(view.position, None if peer is None else peer[0], targets)
        if q is None:
            # No known opponents is outside the paper's observation model.
            heading = view.scan_angles[np.argmax(view.scan_ranges)]
            direction = np.array([np.cos(heading), np.sin(heading)])
        else:
            direction = q-view.position
        return command(view, 1.125 * direction / max(np.linalg.norm(direction), 1e-9))
