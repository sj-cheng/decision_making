"""Ground-plane adapter for HITSZ-MAS PSTO. No Isaac Sim, globals or critic at inference."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from e87_p1.planar.bridge import command, peer_estimate, visible_target

if TYPE_CHECKING:
    from e87_p1.api import LocalView, Command

REVISION = "764e2a156f4f74fc3d24a25dfaa6871c57ec7944"
HISTORY = FUTURE = 10
# Author's 24 x 480 V,H image after 4x4 pooling. A 0 degree return falls in row 2.
HEIGHT, WIDTH, GROUND_ROW = 6, 120, 2
POLICY_DT = 1.  # seconds between E87 LocalViews, not a 10 Hz aerial observation


def columns(azimuth: np.ndarray) -> np.ndarray:
    return np.floor(np.remainder(azimuth, 2*np.pi) * (WIDTH / (2*np.pi))).astype(int) % WIDTH


def proximity(angles: np.ndarray, ranges: np.ndarray, heading: float) -> np.ndarray:
    """Map world-frame 2D returns to body azimuth. No simulated 3D information."""
    if (angles.shape != (256,) or ranges.shape != (256,) or np.any(ranges < 0.)
            or not np.isfinite(angles).all() or not np.isfinite(ranges).all()):
        raise ValueError("expected 256 valid LiDAR rays")
    horizontal = np.zeros(WIDTH, dtype=np.float32)
    np.maximum.at(horizontal, columns(angles-heading), np.clip(10.-ranges, 0., 10.))
    return np.broadcast_to(horizontal, (HEIGHT, WIDTH))


def heatmap(position: np.ndarray, heading: float, target: np.ndarray | None,
            peer: np.ndarray | None) -> np.ndarray:
    """Signed angular pooling for (current, next 10) world positions."""
    output = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for path, polarity, gamma in ((target, 1., .95), (peer, -1., .9)):
        if path is None:
            continue
        if path.shape != (1+FUTURE, 2) or not np.isfinite(path).all():
            raise ValueError("expected current position and ten predicted xy positions")
        xy = path - position
        idx = columns(np.arctan2(xy[:, 1], xy[:, 0]) - heading)
        weight = np.r_[2., 1.5 * gamma**np.arange(FUTURE)]
        magnitude = 10. * weight / np.maximum(np.linalg.norm(xy, axis=1), 1e-6)
        peak = np.zeros(WIDTH, dtype=np.float32)
        np.maximum.at(peak, idx, magnitude)
        output[GROUND_ROW] += polarity * peak
    return output


def state13(heading: float, velocity: np.ndarray, yaw_rate: float, previous: np.ndarray) -> np.ndarray:
    """Quaternion (wxyz), body velocity, angular velocity, previous body command."""
    c, s = np.cos(heading), np.sin(heading)
    vx, vy = velocity
    return np.array([np.cos(heading/2), 0., 0., np.sin(heading/2),
                     c*vx+s*vy, -s*vx+c*vy, 0., 0., 0., yaw_rate, *previous, 0.], dtype=np.float32)


def decode(normalized: np.ndarray, heading: float, speed_limit: float = .8):
    """PSTO Beta outputs to body and world velocity. Native config uses 0.8 m/s."""
    action = np.asarray(normalized, float)
    if (action.shape != (2,) or not np.isfinite(action).all() or np.any((action < 0.) | (action > 1.))
            or not np.isfinite(speed_limit) or speed_limit <= 0):
        raise ValueError("expected a normalized two-dimensional action and positive speed limit")
    phi = np.pi * (1. - 2.*action[0])
    speed = speed_limit * (.9 + .1*action[1])
    body = speed * np.array([np.cos(phi), np.sin(phi)])
    world = speed * np.array([np.cos(phi+heading), np.sin(phi+heading)])
    return body, world


def actor_inputs(view: LocalView, target_path: np.ndarray | None, previous: np.ndarray,
                 yaw_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """The published encoder itself applies roll/flip, so leave image unshifted."""
    peer_path = None
    peer = peer_estimate(view)
    if peer is not None:
        pos, vel = peer
        peer_path = pos + vel * POLICY_DT * np.arange(1+FUTURE)[:, None]
    image = np.stack([proximity(view.scan_angles, view.scan_ranges, view.heading),
                      heatmap(view.position, view.heading, target_path, peer_path)])
    return image, state13(view.heading, view.velocity, yaw_rate, previous)


def modules_from_checkpoint(path: Path, *, encoder, beta_actor, lstm):
    """Explicitly supplied FullModel, BetaActor(2,48), TrajectoryPredictor(4,64,30).

    Reconstruct only the inference modules. TorchRL may nest the actor keys.
    """
    import torch

    weights = torch.load(path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(weights['encoder'], strict=True)
    lstm.load_state_dict(weights['lstm'], strict=True)
    actor_weights = {}
    for key in beta_actor.state_dict():
        matches = [tensor for name, tensor in weights['actor'].items()
                   if name == key or name.endswith('.'+key)]
        if len(matches) != 1:
            raise ValueError(f"ambiguous or missing BetaActor weight {key}")
        actor_weights[key] = matches[0]
    beta_actor.load_state_dict(actor_weights, strict=True)
    for model in (encoder, beta_actor, lstm):
        model.cpu().eval()

    @torch.inference_mode()
    def actor(image, state):
        encoded = encoder(torch.from_numpy(image[None]), torch.from_numpy(state[None]))
        alpha, beta = beta_actor(encoded)
        # The published evaluator asks for the mode of the Beta policy.
        return ((alpha-1.) / (alpha+beta-2.))[0].numpy()

    @torch.inference_mode()
    def predictor(history):
        # Only actual observations are supplied, so no padding mask is needed.
        future = lstm(torch.from_numpy(history[None]))
        return future.reshape(FUTURE, 3)[:, :2].numpy()

    return actor, predictor


class PstoAdapter:
    """One stateful object per pursuer per episode. Requires a retrained ground policy."""
    def __init__(self, actor: Callable[[np.ndarray, np.ndarray], np.ndarray],
                 predictor: Callable[[np.ndarray], np.ndarray]):
        if not callable(actor) or not callable(predictor):
            raise TypeError("both the actor and learned trajectory predictor are required")
        self.actor, self.predictor = actor, predictor
        self.previous = np.zeros(2)
        self.last_heading = None
        self.last_time = None
        self.last_id = None
        self.history = deque(maxlen=HISTORY)

    @classmethod
    def from_checkpoint(cls, path: Path, *, encoder, beta_actor, lstm):
        return cls(*modules_from_checkpoint(path, encoder=encoder, beta_actor=beta_actor, lstm=lstm))

    def propose(self, view: LocalView) -> Command:
        if self.last_time is not None and not np.isclose(view.time - self.last_time, POLICY_DT):
            raise ValueError("use a fresh adapter for each episode and 1 Hz calls")
        track = visible_target(view)
        target_path = None
        if track is None or track.id != self.last_id:
            self.history.clear()
        if track is not None:
            # Track time is measured locally. Avoid mixing agents, extrapolating
            # through an occlusion, or treating absent observations as truth.
            xy = track.position + (view.time - track.time) * track.velocity
            self.history.append([*xy, 0., POLICY_DT])
            future = self.predictor(np.asarray(self.history, dtype=np.float32))
            target_path = np.vstack((xy, future))
        yaw_rate = 0.
        if self.last_heading is not None:
            yaw_rate = ((view.heading - self.last_heading + np.pi) % (2*np.pi) - np.pi) / POLICY_DT
        image, state = actor_inputs(view, target_path, self.previous, yaw_rate)
        self.previous, desired = decode(self.actor(image, state), view.heading, speed_limit=1.125)
        self.last_time, self.last_heading = view.time, view.heading
        self.last_id = track.id if track is not None else None
        return command(view, desired)
