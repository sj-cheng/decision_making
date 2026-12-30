"""Shared 2D observation and endpoint convention for E87 DACOOP-A and PSTO."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from e87_p1.api import LocalView, Command, Track


def visible_target(view: LocalView) -> Track | None:
    """One camera observation within the latest 10 Hz sensor interval."""
    visible = (t for t in view.targets if t.id not in view.captured and 0 <= view.time-t.time <= .100001)
    return min(visible, key=lambda t: (np.linalg.norm(t.position - view.position), t.id), default=None)


def peer_estimate(view: LocalView) -> tuple[np.ndarray, np.ndarray] | None:
    """Extrapolate only a delivered teammate state, with at most one second of age."""
    peer = view.peer
    if peer is None or not 0 <= view.time-peer.time <= 1.:
        return None
    return peer.position + (view.time-peer.time)*peer.velocity, peer.velocity


def command(view: LocalView, velocity: np.ndarray) -> Command:
    """Invert the E50 pass-through formula, as in the NTE adapter.

    The endpoint requests a bounded terminal velocity, not a guarantee that a
    quintic is dynamically feasible. The shared executor checks the full curve.
    """
    from e87_p1.api import Command
    desired = np.asarray(velocity, dtype=float)
    if desired.shape != (2,) or not np.isfinite(desired).all():
        raise ValueError("expected a finite world-frame velocity")
    goal = desired * (1.125 / max(1.125, np.linalg.norm(desired)))
    duration = 2.
    endpoint = view.position + duration / 15. * (
        8. * goal + 7. * view.velocity + duration * view.acceleration)
    return Command(endpoint, duration=duration, through=True)
