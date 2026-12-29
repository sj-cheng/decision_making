"""Swept circular footprints on synchronous piecewise-linear tracks, in metres.

All clearances are signed: zero is tangent. Tracks of different lengths are
extended at their last point (use stopped tails for motion reservations).
Boxes use the E49 layout [[xmin, xmax], [ymin, ymax]].
"""
import math

import numpy as np
from numba import njit

RADIUS = 0.30
WALL = 10.0


@njit(cache=True)
def _point_segment_sq(x, y, dx, dy):
    # Squared distance from the origin to (x, y) + t * (dx, dy).
    length = dx * dx + dy * dy
    t = 0.0 if length == 0.0 else min(1., max(0., -(x * dx + y * dy) / length))
    return (x + t * dx) ** 2 + (y + t * dy) ** 2


@njit(cache=True)
def _pair_distance(a, b):
    best = math.inf
    x, y = a[0, 0] - b[0, 0], a[0, 1] - b[0, 1]
    for k in range(max(len(a), len(b))):
        i, j = min(k, len(a) - 1), min(k, len(b) - 1)
        u, v = a[i, 0] - b[j, 0], a[i, 1] - b[j, 1]
        best = min(best, _point_segment_sq(x, y, u - x, v - y))
        x, y = u, v
    return math.sqrt(best)


@njit(cache=True)
def _box_distance_sq(x, y, u, v, left, right, bottom, top, best):
    # A segment crossing the box can have no endpoint or corner inside.
    dx, dy = u - x, v - y
    if max(x, u) >= left and min(x, u) <= right and max(y, v) >= bottom and min(y, v) <= top:
        # Separating axes of an AABB and a segment: x, y and the segment normal.
        offset = abs(dy * (left + right - 2*x) - dx * (bottom + top - 2*y))
        if offset <= abs(dy) * (right-left) + abs(dx) * (top-bottom):
            return 0.
    # Otherwise the closest pair has at least one endpoint or box corner.
    for a, b in ((x, y), (u, v)):
        best = min(best, max(left-a, a-right, 0.)**2 + max(bottom-b, b-top, 0.)**2)
    for a in (left, right):
        for b in (bottom, top):
            best = min(best, _point_segment_sq(x-a, y-b, dx, dy))
    return best


@njit(cache=True)
def _static_distance(path, boxes, wall, cutoff):
    xmin = xmax = path[0, 0]
    ymin = ymax = path[0, 1]
    for k in range(1, len(path)):
        x, y = path[k, 0], path[k, 1]
        xmin, xmax = min(x, xmin), max(x, xmax)
        ymin, ymax = min(y, ymin), max(y, ymax)
    distance = min(cutoff, wall - max(-xmin, xmax, -ymin, ymax))
    if distance <= 0.:
        return distance
    best = distance**2
    for box in boxes:
        l, r = box[0, 0], box[0, 1]
        b, t = box[1, 0], box[1, 1]
        if max(l-xmax, xmin-r, 0.)**2 + max(b-ymax, ymin-t, 0.)**2 >= best:
            continue
        x, y = path[0, 0], path[0, 1]
        for k in range(len(path)):
            u, v = path[k, 0], path[k, 1]
            if max(l-max(x,u), min(x,u)-r, 0.)**2 + max(b-max(y,v), min(y,v)-t, 0.)**2 < best:
                best = _box_distance_sq(x, y, u, v, l, r, b, t, best)
                if best == 0.:
                    return 0.
            x, y = u, v
    return math.sqrt(best)


def _track(path):
    path = np.ascontiguousarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or not len(path) or not np.isfinite(path).all():
        raise ValueError('expected finite nonempty [samples, 2] track')
    return path


def pair_gap(a, b, radius=RADIUS):
    return _pair_distance(_track(a), _track(b)) - 2 * radius


def static_gap(path, boxes, radius=RADIUS, wall=WALL):
    boxes = np.ascontiguousarray(boxes, dtype=float).reshape(-1, 2, 2)
    if not np.isfinite(boxes).all() or np.any(boxes[:, :, 1] < boxes[:, :, 0]):
        raise ValueError('invalid obstacle bounds')
    return _static_distance(_track(path), boxes, wall, math.inf) - radius


def static_clear(path, boxes, margin=0.):
    """Fast predicate for repeated queries on already validated world boxes."""
    threshold = RADIUS + margin
    return _static_distance(_track(path), boxes, WALL, threshold) >= threshold - 1e-12
