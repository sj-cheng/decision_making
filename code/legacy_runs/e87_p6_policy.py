"""Frozen B2 menu, S9 feasibility and P5 ranking path for all P6 local arms."""
from functools import partial

import torch

import e87_p5_policy as p5

SPREAD = ('F2spread', 'F2spreadfix')
BASE = ('F2', 'F2fix', 'V2', 'V2fix') + SPREAD
LEARNED = tuple(a + suffix for a in ('V3short', 'V3', 'V3team', 'V3mask')
                for suffix in ('', 'fix'))
ARMS = BASE + LEARNED
assert p5.safety.FEATURE_NAMES[30:] == (
    'peer_present', 'peer_age', 'peer_distance', 'peer_next_distance',
    'peer_dx', 'peer_dy', 'peer_vx', 'peer_vy', 'marginal_coverage', 'f1', 'f2')


def spread(x):
    """F2 already rewards marginal exit coverage. Reward separation up to 10 m."""
    # One-second prediction. The initial distance is common to the whole menu.
    d = x[:, 33].clamp(max=10.) - x[:, 32].clamp(max=10.)
    return x[:, 40] + .55 * x[:, 30] * torch.exp(-x[:, 31]) * d


def masked(net, x):
    # Only mask the model input after enumeration and all feasibility checks.
    x = x.clone()
    x[..., 30:39] = 0
    x[..., 40] = 0
    return net(x)


class PolicyCar(p5.PolicyCar):
    def _ranking_obs(self, o):
        # Disable the old P5 inference-only mask. Even V3mask computes the
        # original candidate features and logs the unmodified reference F2.
        return o, None


def build(arm, checkpoint=None):
    if arm in BASE and arm not in SPREAD:
        return p5.build(arm, checkpoint)
    if arm in SPREAD:
        ranker = spread
    elif arm in LEARNED and checkpoint is not None:
        ranker = p5._load_v2(checkpoint)
        if arm.startswith('V3mask'):
            ranker = partial(masked, ranker)
    else:
        raise ValueError(f'unknown P6 arm or missing checkpoint: {arm}')
    return partial(PolicyCar, arm=arm, ranker=ranker)
