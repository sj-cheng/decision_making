"""In-memory checks against E87-P3. No training, file mutations or game simulations."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
sys.path.insert(0, str(Path.cwd()))
import e87_ext_roll as roll
import e87_ntelocal as nte
import e87_psto_train as psto
from e87_body_motion import Request, reserve
from e87_p1.api import LocalView, Track


def test_psto():
    w = roll.ROOT/'A6/771/policy_00157.pt'
    actor = psto.Ground().eval()
    actor.load_state_dict(torch.load(w, map_location='cpu', weights_only=True)['actor'])
    idx = torch.arange(10)
    mask = idx[None] <= idx[:, None]
    h = torch.zeros(10,10,4)
    h[mask] = torch.tensor([3.1,-4.1,0.,1.])
    h[:,:,0] += .1*(idx[None]-idx[:,None])*mask
    last = h[idx,idx][:,None]
    single = torch.cat([actor.lstm(h[i:i+1,:i+1]) for i in range(10)]).view(10,10,3)
    padded = actor.lstm(h,mask).view(10,10,3)
    fixed = actor.lstm(torch.where(mask[:,:,None], h, last),mask).view(10,10,3)
    expected_shift = last[:,:,:3] - h[:,-1:,:3]
    residual = (single-padded-expected_shift).abs().max().item()
    error = (fixed-single).abs().max().item()
    assert residual < 1e-5 and error < 1e-5
    return dict(checkpoint_sha256=roll.sha(w), lengths=list(range(1,11)),
                shift_xy_length2=(single-padded)[1,0,:2].tolist(),
                shift_residual_max_m=residual, prototype_vs_unpadded_max_m=error)


def test_nte():
    start = np.zeros((3,2))
    view = SimpleNamespace(position=start[0],velocity=start[1],acceleration=start[2])
    a = np.array([1.,0.])
    cmd = nte.decode(view,a)
    tr = reserve(start, Request(cmd.endpoint, cmd.duration, cmd.through), 1.125)
    assert tr is not None
    vel = nte.limit(start[1]+a,1.125)
    pos = start[0]+.5*(vel+start[1])
    v = LocalView(0,5.,np.array([7.8,0.]),np.array([.9,0.]),np.zeros(2),0.,
                  np.arange(256)*2*np.pi/256, np.full(256,10.),np.empty((0,2)),
                  np.empty((0,2)),None,(Track(0,5.,np.array([8.99,0.]),np.zeros(2)),),())
    net = nte.Network().eval()
    for p in net.parameters():
        p.zero_()
    captures, features, nodes, cls = [], nte.features, [], nte.Node
    def record(*args, **kwargs):
        node = cls(*args, **kwargs)
        nodes.append(node)
        return node
    def observe(s, ego, root):
        x = features(s, ego, root)
        if s[0,5] < 0:
            captures.append((float(np.linalg.norm(s[ego,:2]-s[0,:2])),float(x[7]),float(x[6])))
        return x
    with patch.object(nte,'features',observe), patch.object(nte,'Node',record):
        nte.search(v,net,np.random.default_rng(771000),0.)
    edges = [(float(np.linalg.norm(child.s[2,:2]-child.s[0,:2])), float(child.reward))
             for parent in nodes for child in parent.children
             if parent.s[0,5] > 0 and child.s[0,5] < 0]
    return dict(tree_x_vx=[float(pos[0]),float(vel[0])], reserve_x_vx=tr[100,:2,0].tolist(),
                simulated_capture_edges=len(edges), overlapping_capture_edges=sum(d<.6 for d,_ in edges),
                capture_distance_reward=edges,
                captured_leaf_calls=len(captures), overlap_calls=sum(d<.6 for d,_,_ in captures),
                stale_capture_calls=sum(abs(c-.5)>1e-6 for _,c,_ in captures),
                min_distance_m=min((d for d,_,_ in captures),default=None))


def test_dac():
    actor = roll.networks('A4')[0].eval()
    compare = roll.dac.checkpoint_q(roll.CODES/'Results/4000.pt')
    rng = np.random.default_rng(771)
    xs = []
    for i in range(128):
        peer = rng.uniform(-1000,1000,2) if i%2 else None
        obs = rng.uniform(-1200,1200,2) if i%3 else None
        field = roll.dac.FieldInput(rng.uniform(-2000,2000,2),obs,peer,rng.uniform(-3.,3.))
        xs.append(roll.dac.encode(field))
    a = actor(torch.from_numpy(np.stack(xs)))[0].numpy()
    b = np.stack([compare(x) for x in xs])
    return dict(samples=len(xs), max_abs_q_difference=float(np.max(np.abs(a-b))),
                different_argmax=int(np.sum(a.argmax(1)!=b.argmax(1))))


if __name__ == '__main__':
    with torch.inference_mode():
        print(json.dumps(dict(A4=test_dac(), A5=test_nte(), A6=test_psto()), indent=2))
