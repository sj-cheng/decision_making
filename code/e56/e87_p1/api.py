"""Local-only decision boundary for E87. SI units, world axes, angles in radians."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np


def vector(x):
    a = np.array(x, dtype=float, copy=True)
    if a.shape != (2,) or not np.isfinite(a).all():
        raise ValueError('expected a finite 2D vector')
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Track:
    id: int
    time: float
    position: np.ndarray
    velocity: np.ndarray

    def __post_init__(self):
        if self.id not in (0, 1) or not np.isfinite(self.time):
            raise ValueError('bad track id or time')
        for k in ('position', 'velocity'):
            object.__setattr__(self, k, vector(getattr(self, k)))


@dataclass(frozen=True)
class LocalView:
    agent_id: int
    time: float
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    heading: float
    scan_angles: np.ndarray
    scan_ranges: np.ndarray
    points: np.ndarray
    detections: np.ndarray
    peer: Track | None
    targets: tuple[Track, ...]
    captured: tuple[int, ...]

    def __post_init__(self):
        if self.agent_id not in (0, 1) or not np.isfinite([self.time, self.heading]).all():
            raise ValueError('bad ego identity, time or heading')
        for k in ('position', 'velocity', 'acceleration'):
            object.__setattr__(self, k, vector(getattr(self, k)))
        for k in ('scan_angles', 'scan_ranges', 'points', 'detections'):
            a = np.array(getattr(self, k), dtype=float, copy=True)
            valid = (a.shape == (256,) if k.startswith('scan_') else a.ndim==2 and a.shape[1]==2)
            if not valid or not np.isfinite(a).all():
                raise ValueError('bad '+k)
            a.setflags(write=False)
            object.__setattr__(self, k, a)
        if np.any(self.scan_ranges<0) or np.any(self.scan_ranges>10.):
            raise ValueError('invalid lidar range')
        if self.peer is not None and (self.peer.id==self.agent_id or self.peer.time>=self.time):
            raise ValueError('peer must come from a previously delivered packet')
        if any(t.time>self.time for t in self.targets):
            raise ValueError('future target observation')


@dataclass(frozen=True)
class Command:
    endpoint: np.ndarray
    duration: float = 2.
    through: bool = False

    def __post_init__(self):
        object.__setattr__(self, 'endpoint', vector(self.endpoint))
        if self.duration!=2. or not isinstance(self.through, (bool, np.bool_)):
            raise ValueError('P1 expects a two-second motion request')


class Policy(Protocol):
    def propose(self, view: LocalView) -> Command: ...


def local_view(obs, detections):
    """Copy only sensed data. Keep the actual timestamps of all reports."""
    if len(obs.peer_messages)>1:
        raise ValueError('B2 supplies only the latest delivered packet')
    peer = None
    if obs.peer_messages:
        msg, = obs.peer_messages
        peer = Track(msg.sender_id, msg.timestamp, msg.pose, msg.velocity)
    targets = tuple(Track(i, t.timestamp, t.position, t.velocity)
                    for i, t in sorted(obs.belief.tracks.items()) if i not in obs.belief.captured)
    return LocalView(obs.agent_id, obs.timestamp, obs.pose, obs.velocity, obs.acceleration,
                     obs.heading, obs.lidar_scan.angles, obs.lidar_scan.ranges, obs.local_map.points,
                     detections, peer, targets, tuple(sorted(obs.belief.captured)))
