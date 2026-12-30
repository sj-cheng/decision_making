"""P4 level 3 NTE, evaluation only. Keep random draws, scores and depth fixed."""
from math import ceil, sqrt
from time import perf_counter
import numpy as np
import torch
import e87_p4_nte as base


@torch.inference_mode()
def search(v, net, rng, budget, model):
    top, ego = model.top, model.ego
    initial = base.features(top.s, ego, v)
    mu, logstd, _ = net(torch.from_numpy(initial[None]))
    mu, sd = mu[0].numpy(), logstd[0].exp().numpy()
    expanded = leaf_calls = depth = 0
    for _ in range(budget):
        node = top
        path = [node]
        for d in range(5):
            turn = (ego+d) % 4
            if node.s[turn, 5] <= 0:
                turn = ego
            if len(node.children) <= ceil(1.2*node.visits**.45):
                joint = model.actions(node, turn, rng, 0., mu, sd)
                child = model.move(node, joint)
                expanded += 1
                node.children.append(child)
                node = child
                path.append(node)
                break
            sign = 1 if turn >= 2 else -1
            bonus = .6*node.visits**.25
            node = max(node.children, key=lambda c: sign*c.score/c.visits + bonus/sqrt(c.visits))
            path.append(node)
            if (node.s[:2, 5] < 0).all():
                break
        depth = max(depth, len(path)-1)
        g = 0.
        if not (node.s[:2, 5] < 0).all():
            leaf = base.leaf_features(node, ego, v)
            g = .18*float(net(torch.from_numpy(leaf[None]))[-1].clamp(-3, 6).item())
            leaf_calls += 1
        for item in reversed(path):
            g = item.reward + .99*g
            item.visits += 1
            item.score += g
    options = [c for c in top.children if not c.blocked] or top.children
    best = max(options, key=lambda c: (c.visits, c.score/c.visits))
    assert top.visits == budget
    stats = dict(simulations=top.visits, expanded=expanded, depth=depth, leaf_calls=leaf_calls,
                 root_options=len(top.children), anonymous=len(model.contacts))
    return best.act[ego], stats


class Policy:
    def __init__(self, net, seed, budget, factory=None):
        self.net = net
        self.rng = np.random.default_rng(seed)
        self.budget = budget
        self.build = factory if factory is not None else lambda v: base.Model(v, 3)
        self.cycle = 0

    def propose(self, view):
        assert view.time == self.cycle
        start = perf_counter()
        model = self.build(view)
        a, self.stats = search(view, self.net, self.rng, self.budget, model)
        self.stats.update(getattr(model, 'diagnostics', {}))
        self.stats['search_ms'] = (perf_counter()-start)*1000
        self.cycle += 1
        return base.decode(view, a)
