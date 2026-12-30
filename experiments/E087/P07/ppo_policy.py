"""P07 D. Run one episode with P06's local PPO executor and trace both mappings.

The outer local log retains the executor choice and the mapped request. Vetoes
are in the cycle log and actual 100 Hz paths in motion.npz, as in P06.
"""
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import torch

import e87_p4_eval as ev
from e87_p4_agents import Policy, SPEED, command


class LoggedPolicy(Policy):
    def __init__(self, name, net, action, seed, c, i):
        super().__init__(name, net, seed * 1000 + i, -1. if action == 'mean' else 0.)
        self.action = action
        # Common random numbers across arms, independent per start and car.
        key = f"e87p07-ppo/{seed}/{c['case']}/{c['seed']}/{i}"
        self.action_seed = int.from_bytes(sha256(key.encode()).digest()[:6], 'big')
        self.rng_state = torch.Generator(device='cpu').manual_seed(self.action_seed).get_state()

    @torch.inference_mode()
    def propose(self, view):
        before = self.counts.copy()
        distributions = []

        def record(module, inputs, output):
            distributions.append(output)

        # Upstream FixedNormal.sample() uses the default CPU generator. Swap
        # state only for this call so the opponent never consumes action draws.
        with torch.random.fork_rng(devices=[]), self.actor.act.action_out.register_forward_hook(record):
            torch.set_rng_state(self.rng_state)
            mapped = super().propose(view)
            dist, = distributions
            raw = self.buf[-1][-3:-1]
            # For mean runs this is a diagnostic draw only, after the decision.
            sample = dist.sample()[0].tolist() if self.action == 'mean' else raw.tolist()
            self.rng_state = torch.get_rng_state()

        mapping, = [k for k in ('direct', 'mapped', 'fallback') if self.counts[k] > before[k]]
        velocity = SPEED[2 + view.agent_id] * np.tanh(raw)
        requested = command(view, velocity)
        self.trace = dict(
            action=self.action, action_seed=self.action_seed, draw_index=int(view.time),
            mean=dist.mean[0].tolist(), std=dist.stddev[0].tolist(), sample=sample,
            raw=raw.tolist(), velocity=velocity.tolist(), log_prob=float(self.buf[-1][-1]),
            requested=requested.endpoint.tolist(), requested_through=bool(requested.through),
            requested_duration=requested.duration, mapped=mapped.endpoint.tolist(),
            mapped_through=bool(mapped.through), mapped_duration=mapped.duration, mapping=mapping)
        return mapped


@contextmanager
def installed(sim, arm, weight, seed, c):
    """Install fresh local policies for one sim.play call in an isolated worker."""
    name, action = arm['policy'], arm['action']
    if name not in ('A1C', 'A2C') or action not in ('mean', 'sample') or seed != 771:
        raise ValueError((name, action, seed))
    digest = ev.r.sha(weight)
    net = ev.network(name, weight)
    agents = {}

    def factory(i, s):
        agents[i] = LoggedPolicy(name, net, action, s, c, i)
        return agents[i]

    method = ev.r.Method(arm['name'], 'p07', factory, digest)

    class Car(ev.r._cars(sim, method, seed)):
        def propose(self, obs, detections):
            plan, track, info = super().propose(obs, detections)
            info['ppo'] = agents[self.i].trace
            return plan, track, info

    with patch.object(sim, 'actor', lambda seed: (None, digest)), patch.object(sim, 'Pursuer', Car):
        yield
