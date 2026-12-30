"""NTE adaptation boundary for the E87 two-pursuer, two-evader game.

No policy, model or simulator is loaded here. A future learner must implement
the local search and return this robot's two-dimensional acceleration.
"""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from e87_p1.api import Command, LocalView


@dataclass(frozen=True)
class Observation:
    """Local search input. All coordinates retain world-axis orientation."""

    agent_id: int
    time: float
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    # Rows are dx, dy, dvx, dvy, age_s. No padding or hidden actors.
    attackers: np.ndarray
    defenders: np.ndarray
    attacker_ids: tuple[int, ...]
    captured_ids: tuple[int, ...]
    # Keep anonymous detections separate from identified camera tracks.
    contacts: np.ndarray
    static_points: np.ndarray


def _vector(x):
    v = np.array(x, dtype=float, copy=True)
    if v.shape != (2,) or not np.isfinite(v).all():
        raise ValueError("expected a finite xy vector")
    return v


def encode(view: LocalView) -> Observation:
    """Adapt paper Eq. 6 to E87. There is no protected goal in E87."""
    p, v = _vector(view.position), _vector(view.velocity)
    if not np.isfinite(view.time):
        raise ValueError("invalid observation timestamp")

    def relative(tracks):
        rows = []
        for track in tracks:
            age = view.time - track.time
            if not np.isfinite(age) or age < 0.:
                raise ValueError("invalid track timestamp")
            # Measured at the track timestamp. Do not invent current positions.
            rows.append([*(_vector(track.position) - p), *(_vector(track.velocity) - v), age])
        return np.asarray(rows, dtype=float).reshape(-1, 5)

    def offsets(points):
        a = np.asarray(points, dtype=float)
        if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
            raise ValueError("expected finite [n,2] local returns")
        return a - p

    targets = tuple(t for t in view.targets if t.id not in view.captured)
    peers = () if view.peer is None else (view.peer,)
    return Observation(view.agent_id, view.time, p, v, _vector(view.acceleration),
                       relative(targets), relative(peers), tuple(t.id for t in targets), view.captured,
                       offsets(view.detections), offsets(view.points))


def decode(view: LocalView, action: np.ndarray) -> Command:
    """Map acceleration in m/s² to the E50 pass-through endpoint convention.

    Invert the terminal-velocity equation in evaluate_minco_endpoint(). This
    matches a desired velocity at 2 s, not the paper's 0.1 s Euler trajectory.
    The shared dynamics and collision checks remain mandatory.
    """
    a = _vector(action)
    if np.linalg.norm(a) > 1.5 + 1e-7:
        raise ValueError("NTE learner exceeded the E87 acceleration limit")
    p, v, a0 = (_vector(x) for x in (view.position, view.velocity, view.acceleration))
    duration = 2.
    terminal = v + duration * a
    terminal *= 1.125 / max(1.125, np.linalg.norm(terminal))
    endpoint = p + duration / 15. * (8. * terminal + 7. * v + duration * a0)
    return Command(endpoint=endpoint, duration=duration, through=True)


class LocalLearner(Protocol):
    def search(self, observation: Observation) -> np.ndarray:
        """Return ego acceleration [ax, ay] in m/s² after neural tree search."""
        ...


class NTEAdapter:
    """One independent local learner per pursuer, no placeholder actions."""

    def __init__(self, learner: LocalLearner):
        if not callable(getattr(learner, "search", None)):
            raise TypeError("G3 needs an E87-adapted NTE learner with search()")
        self.learner = learner

    def propose(self, view: LocalView) -> Command:
        return decode(view, self.learner.search(encode(view)))
