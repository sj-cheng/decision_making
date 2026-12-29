"""E87-specific R-MAPPO actor input and checkpoint binding. No training here."""
from pathlib import Path
import sys

import numpy as np

from e87_p1.api import LocalView, Command
from e87_p1.planar.bridge import command

UPSTREAM = Path(__file__).resolve().parents[3]/'third_party/mappo_on_policy'
REVISION = 'de66d7a4b23fac2513f56f96f73b3f5cb96695ac'
SCHEMA = 'e87-local-rmappo-v1'
# 256 scan + 11 ego + 2 capture bits + 3 tracks x 6 + 3 contacts x 3.
DIM = 296


def features(view: LocalView):
    def relative(track):
        if track is None:
            return np.zeros(6)
        return np.r_[1., (view.time-track.time)/5., (track.position-view.position)/20.,
                     (track.velocity-view.velocity)/3.]
    targets = {t.id:t for t in view.targets if t.id not in view.captured}
    xy = view.detections - view.position
    contacts = np.zeros((3, 3))
    for i, j in enumerate(np.argsort(np.linalg.norm(xy, axis=1), kind='stable')[:3]):
        contacts[i] = np.r_[1., xy[j]/10.]
    result = np.r_[view.scan_ranges/10., view.position/10., view.velocity/1.125,
                   view.acceleration/1.5, np.cos(view.heading), np.sin(view.heading),
                   view.time/80., np.eye(2)[view.agent_id], 0 in view.captured, 1 in view.captured,
                   relative(view.peer), relative(targets.get(0)), relative(targets.get(1)),
                   contacts.ravel()].astype(np.float32)
    if result.shape != (DIM,) or not np.isfinite(result).all():
        raise ValueError('invalid E87 local actor input')
    return result


class RecurrentAdapter:
    """One fresh history per robot. Never accept E45-I public-team observations."""
    def __init__(self, checkpoint):
        import torch
        from gym.spaces import Box
        artifact = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if artifact.get('schema')!=SCHEMA or artifact.get('revision')!=REVISION:
            raise ValueError('expected a retrained E87-local R-MAPPO checkpoint')
        sys.path.insert(0, str(UPSTREAM))
        try:
            from onpolicy.config import get_config
            from onpolicy.algorithms.r_mappo.algorithm import r_actor_critic
        finally:
            sys.path.remove(str(UPSTREAM))
        if not Path(r_actor_critic.__file__).resolve().is_relative_to(UPSTREAM.resolve()):
            raise ImportError('unexpected onpolicy package')
        args = get_config().parse_args([])
        args.algorithm_name = 'rmappo'
        args.use_recurrent_policy, args.use_naive_recurrent_policy = True, False
        args.recurrent_N, args.hidden_size = 1, 64
        self.actor = r_actor_critic.R_Actor(args, Box(-np.inf, np.inf, (DIM,), dtype=np.float32),
                                           Box(-1., 1., (2,), dtype=np.float32))
        self.actor.load_state_dict(artifact['actor'], strict=True)
        self.actor.eval()
        self.state = torch.zeros((1, 1, 64))
        self.step = 0

    def propose(self, view: LocalView) -> Command:
        import torch
        if view.time!=self.step:
            raise ValueError('expected consecutive observations starting at zero')
        with torch.inference_mode():
            action, _, self.state = self.actor(features(view)[None], self.state,
                torch.full((1, 1), float(self.step>0)), deterministic=True)
        self.step += 1
        return command(view, 1.125*np.tanh(action[0].cpu().numpy()))
