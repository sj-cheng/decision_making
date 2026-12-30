"""E77 team value learned from E76's four paired continuations per state."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e76_networks as e

from experiment_paths import output as experiment_output

OUT = experiment_output("E077") / "value"
KINDS = ('independent', 'additive', 'joint')
SEEDS = (771, 772, 773)


class TeamValue(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.encode = nn.Sequential(nn.Linear(62, 64), nn.LayerNorm(64), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(128, 48), nn.LayerNorm(48), nn.SiLU())
        self.local = nn.Linear(48, 1)
        if kind == 'joint':
            self.factors = nn.Linear(48, 16)
            self.interaction = nn.Parameter(torch.ones(16) / 4)

    def forward(self, menus, counts, ids=None):
        # Menus have [batch, car, option, feature]. Every real option contributes
        # to the representation, including options without a continuation label.
        encoded = self.encode(menus)
        mask = torch.arange(menus.shape[2], device=menus.device) < counts[..., None]
        mean = (encoded * mask[..., None]).sum(2) / counts[..., None]
        if ids is not None:
            encoded = encoded.gather(2, ids[..., None].expand(-1, -1, -1, encoded.shape[-1]))
        expanded = mean.unsqueeze(2).expand_as(encoded)
        context = self.context(torch.cat((encoded, expanded), dim=-1))
        local = self.local(context).squeeze(-1)
        matrix = (local[:, 0, :, None] + local[:, 1, None, :]) / 2
        if self.kind == 'joint':
            factors = self.factors(context)
            matrix = matrix + (factors[:, 0] * self.interaction) @ factors[:, 1].transpose(1, 2)
        return matrix, local


def dataset(cases, device):
    menus, counts, indices, outcomes = [], [], [], []
    for c in cases:
        name = c['case']
        with np.load(e.OUT / 'menus' / (name + '.npz')) as f:
            x, n, orig = f['x'], f['n'], f['teacher']
        for g in e.read(e.OUT / 'joint' / (name + '.json')):
            rows = np.array([2*g['t'], 2*g['t']+1])
            ix = np.stack((orig[rows], g['alt']), axis=1)
            assert np.all((ix >= 0) & (ix < n[rows,None])) and np.all(ix[:,0] != ix[:,1])
            menus.append(x[rows])
            counts.append(n[rows])
            indices.append(ix)
            # File order is 00,10,01,11. Row denotes car 0, column car 1.
            outcomes.append((np.asarray(g['captures']).reshape(2,2).T == 2).astype(np.float32))
    return tuple(torch.as_tensor(np.stack(v), device=device) for v in (menus, counts, indices, outcomes))


def map_keys(cases):
    return {json.dumps(e.read(Path(c['path']))['map'], sort_keys=True) for c in cases}


def audit():
    train, valid = e.camp.fit.TRAIN, e.base.VALID
    train_maps, valid_maps = map_keys(train), map_keys(valid)
    assert train_maps.isdisjoint(valid_maps)
    assert {c['case'] for c in train}.isdisjoint(c['case'] for c in valid)
    output = {}
    for split,cases in [('train',train), ('validation',valid)]:
        x,n,ids,y = dataset(cases,'cpu')
        delta = y[:,1]-y[:,0]
        output[split] = dict(cases=len(cases), maps=len(map_keys(cases)), states=len(x),
                             strict_flip=int((delta.prod(1)<0).sum()))
        for kind in KINDS:
            model = TeamValue(kind)
            z, _ = model(x[:4],n[:4],ids[:4])
            full, _ = model(x[:4],n[:4])
            bi = torch.arange(len(z))[:,None,None]
            assert torch.allclose(z, full[bi,ids[:4,0,:,None],ids[:4,1,None,:]], atol=2e-6)
            swapped, _ = model(x[:4].flip([1]),n[:4].flip([1]),ids[:4].flip([1]))
            torch.testing.assert_close(z, swapped.transpose(1,2))
    OUT.mkdir(parents=True, exist_ok=True)
    e.save(OUT/'audit.json', output)
    return output


def diagnostics(scores, y):
    # Conditional comparisons vary one action and hold its teammate fixed.
    dz = torch.cat((scores[:,1]-scores[:,0],scores[:,:,1]-scores[:,:,0]),1)
    dy = torch.cat((y[:,1]-y[:,0],y[:,:,1]-y[:,:,0]),1)
    informative = dy != 0
    prod = (dz*dy)[informative]
    pick = scores.flatten(1).argmax(1)
    return dict(bce=float(F.binary_cross_entropy_with_logits(scores,y)),
                paired_accuracy=float(((prod>0).float()+.5*(prod==0).float()).mean()),
                informative_comparisons=int(informative.sum()),
                chosen_success=float(y.flatten(1).gather(1,pick[:,None]).mean()))


def fit(kind, seed):
    dest = OUT/f'{kind}_{seed}.json'
    if dest.exists():
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3':
        raise RuntimeError('set CUDA_VISIBLE_DEVICES=3 for E77 training')
    if not (OUT/'audit.json').exists():
        raise RuntimeError('run audit first')
    torch.manual_seed(seed)
    train, valid = [dataset(cs,'cuda') for cs in (e.camp.fit.TRAIN,e.base.VALID)]
    model = TeamValue(kind).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
    best = None
    for step in range(1,1201):
        batch = torch.randint(len(train[0]),(64,),device='cuda')
        x,n,ids,y = [v[batch] for v in train]
        z,local = model(x,n,ids)
        if kind == 'independent':
            # Local supervision marginalizes over the teammate's two actions.
            loss = F.binary_cross_entropy_with_logits(local,torch.stack((y.mean(2),y.mean(1)),dim=1))
        else:
            loss = F.binary_cross_entropy_with_logits(z,y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step % 50 == 0:
            with torch.no_grad():
                val = diagnostics(model(*valid[:3])[0],valid[3])
            order = (-val['paired_accuracy'],val['bce'])
            if best is None or order < best:
                best = order
                summary = dict(kind=kind,seed=seed,step=step,**val)
                e.chunks.atomic(model.state_dict(),OUT/f'{kind}_{seed}.pt')
    e.save(dest,summary)


def select():
    records = [e.read(OUT/f'{kind}_{seed}.json') for kind in KINDS for seed in SEEDS]
    # Family selected by validation mean. Deployment seed fixed before trials.
    key = lambda kind: (-np.mean([r['paired_accuracy'] for r in records if r['kind']==kind]),
                        np.mean([r['bce'] for r in records if r['kind']==kind]),kind)
    winner = min(KINDS,key=key)
    e.save(OUT/'selected.json',dict(kind=winner,seed=SEEDS[0],validation=records))


def load_scorer(kind, seed, device='cpu'):
    model = TeamValue(kind).to(device)
    model.load_state_dict(torch.load(OUT/f'{kind}_{seed}.pt',map_location=device,weights_only=True))
    return model.eval()


@torch.inference_mode()
def score_matrix(model,x,y):
    """Score two FULL menus. Using both real-time menus requires communication."""
    device = next(model.parameters()).device
    a,b = len(x),len(y)
    if min(a,b)==0:
        return np.empty((a,b),np.float32)
    menus = torch.zeros(1,2,max(a,b),62,device=device)
    menus[0,0,:a] = torch.as_tensor(x,device=device)
    menus[0,1,:b] = torch.as_tensor(y,device=device)
    scores,_ = model(menus,torch.tensor([[a,b]],device=device))
    return scores[0,:a,:b].cpu().numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=('audit','fit','select'))
    parser.add_argument('--kind',choices=KINDS)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.phase=='audit':
        print(audit())
    elif args.phase=='fit':
        fit(args.kind,args.seed)
    else:
        select()
