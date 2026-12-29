"""Local E87 adapter for the published DACOOP-A checkpoint, with no simulator dependency.

The original attention network has two neighbour slots. E87 has one teammate,
so the second slot uses the authors' out-of-range sentinel. The interaction
force for a single teammate has no attention factor in the released controller.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from e87_p1.planar.bridge import command, peer_estimate, visible_target

if TYPE_CHECKING:
    from e87_p1.api import Command, LocalView

REVISION = "03398bf9b63d710c80e38d1ab9434e6c31c66968"
WEIGHT_BLOB = "e8a808549a3ce9bcb5f6c866e7da40e6fb909ff5"  # Codes/Results/4000.pt
# One E87 radius of 0.30 m corresponds to one source robot radius of 100 mm.
MM_PER_METRE = 100. / .30
TEAM_RANGE_MM = 2000.
OBSTACLE_RANGE_MM = 800.
MASKED = (2., 0.)


@dataclass(frozen=True)
class FieldInput:
    target: np.ndarray  # relative vectors, expressed in scaled source millimetres
    obstacle: np.ndarray | None
    peer: np.ndarray | None
    heading: float


def polar(relative_mm: np.ndarray, heading: float) -> tuple[float, float]:
    """Distance and signed heading-relative bearing, matching environment.update_state."""
    distance = np.linalg.norm(relative_mm)
    if distance == 0. or not np.isfinite(distance):
        raise ValueError("undefined relative bearing")
    x, y = relative_mm
    along = x * np.cos(heading) + y * np.sin(heading)
    cross = y * np.cos(heading) - x * np.sin(heading)
    angle = np.arctan2(cross, along) / np.pi
    return distance / 5000., -1. if angle == 1. else float(angle)


def encode(field: FieldInput) -> np.ndarray:
    peer = field.peer
    neighbour = MASKED if peer is None or np.linalg.norm(peer) >= TEAM_RANGE_MM else polar(peer, field.heading)
    obstacle = MASKED if field.obstacle is None else polar(field.obstacle, field.heading)
    # The captured indicator in DACOOP-A denotes its *current* evader being
    # immobilized. Every E87 query is for a remaining active evader.
    return np.array((*obstacle, *polar(field.target, field.heading), 0., *neighbour, *MASKED),
                    dtype=np.float32)


def parameters(action: int) -> tuple[float, float]:
    if not isinstance(action, (int, np.integer)) or not 0 <= action < 24:
        raise ValueError("expected DACOOP-A discrete action 0..23")
    i, j = divmod(int(action), 8)
    return 10. ** (6 + i), j * (4000. / 7.)


def local_field(view: LocalView) -> FieldInput | None:
    """Choose the nearest currently tracked target with a deterministic ID tie break."""
    target = visible_target(view)
    if target is None:
        return None
    peer = peer_estimate(view)
    peer_delta = (peer[0]-view.position)*MM_PER_METRE if peer is not None else None
    obstacle = None
    if len(view.points):
        rel = view.points - view.position
        obstacle = rel[np.linalg.norm(rel, axis=1).argmin()] * MM_PER_METRE
    return FieldInput((target.position - view.position)*MM_PER_METRE, obstacle, peer_delta, view.heading)


def direction(field: FieldInput, action: int) -> np.ndarray:
    """One-neighbour APF with wall following, followed by the native heading limit."""
    scale, spacing = parameters(action)
    heading = np.array([np.cos(field.heading), np.sin(field.heading)])
    attract = field.target / np.linalg.norm(field.target)
    repulse = np.zeros(2)
    obstacle_d = np.inf
    if field.obstacle is not None:
        obstacle_d = np.linalg.norm(field.obstacle)
        if obstacle_d < OBSTACLE_RANGE_MM:
            gap = max(obstacle_d - 100., 1e-6)
            strength = scale * (1./gap - 1./OBSTACLE_RANGE_MM) / gap**2
            repulse = -strength * field.obstacle / max(obstacle_d, 1e-6)
    interaction = np.zeros(2)
    if field.peer is not None:
        distance = np.linalg.norm(field.peer)
        if 0. < distance < TEAM_RANGE_MM:
            interaction = field.peer / distance * (.5 - spacing / max(distance-200., 1e-6))
    force = attract + repulse + interaction
    if np.dot(attract + repulse, attract) < 0.:
        tangent = np.array([-repulse[1], repulse[0]])
        if np.linalg.norm(interaction) < 1.:
            sign = 1. if heading @ tangent >= 0. else -1.
        else:
            sign = 1. if interaction @ tangent > 0. else -1.
        force = sign*tangent + (repulse if obstacle_d < 150. else 0.)
    norm = np.linalg.norm(force)
    if norm < 1e-10:
        return heading
    force = np.round(force / norm, 3)
    turn = np.arctan2(heading[0]*force[1] - heading[1]*force[0], heading @ force)
    if abs(turn) <= np.pi/6:
        return force
    bounded = field.heading + (np.pi/6 if 0. < turn < np.pi else -np.pi/6)
    return np.array([np.cos(bounded), np.sin(bounded)])


def checkpoint_q(path: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Read the pinned authors' tensor state only on an explicit later request."""
    import io
    import torch
    import torch.nn.functional as F

    data = Path(path).read_bytes()
    if hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() != WEIGHT_BLOB:
        raise ValueError("unexpected DACOOP-A state file for pinned source revision")
    weights = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    shapes = {"layer1": (128, 2), "key": (64, 128), "attention": (1, 197),
              "layer2": (128, 133), "layer3": (64, 128), "layer4": (64, 128),
              "layer5": (24, 64), "layer6": (1, 64)}
    for layer, shape in shapes.items():
        if weights[layer+'.weight'].shape != shape or weights[layer+'.bias'].shape != shape[:1]:
            raise ValueError(f"state shape for {layer} differs from validation.py")

    def affine(name, x):
        return F.linear(x, weights[name+'.weight'], weights[name+'.bias'])

    @torch.inference_mode()
    def q(features):
        z = torch.as_tensor(features, dtype=torch.float32)
        ego = z[:5]
        neighbours = affine("layer1", z[5:].reshape(2, 2)).relu()
        keys = affine("key", neighbours).relu()
        context = neighbours.mean(dim=0).expand(2, -1)
        logits = affine("attention", torch.cat([keys, context, ego.expand(2, -1)], dim=1))
        pooled = (logits.softmax(dim=0) * neighbours).sum(dim=0)
        hidden = affine("layer2", torch.cat([ego, pooled])).relu()
        values = affine("layer6", affine("layer4", hidden).relu())
        advantages = affine("layer5", affine("layer3", hidden).relu())
        return (values + advantages - advantages.mean()).numpy()
    return q


class DacoopAdapter:
    """A single local pursuer. Search when no target is observed is an E87 extension."""
    def __init__(self, q: Callable[[np.ndarray], np.ndarray]):
        if not callable(q):
            raise TypeError("a trained Q function is required")
        self.q = q
        self.search_steps = 0

    @classmethod
    def from_checkpoint(cls, path: Path):
        return cls(checkpoint_q(path))

    def propose(self, view: LocalView) -> Command:
        field = local_field(view)
        if field is None:
            self.search_steps += 1
            angle = view.scan_angles[np.argmax(view.scan_ranges)]
            vector = np.array([np.cos(angle), np.sin(angle)])
        else:
            scores = np.asarray(self.q(encode(field)))
            if scores.shape != (24,) or not np.isfinite(scores).all():
                raise ValueError("expected 24 finite DACOOP-A Q values")
            vector = direction(field, int(scores.argmax()))
        desired = 1.125 * vector / np.linalg.norm(vector)
        return command(view, desired)
