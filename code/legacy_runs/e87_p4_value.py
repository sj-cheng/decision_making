"""Rank locally feasible E87 reservations using three-second branch outcomes.

Train on TITAN with python e87_p4_value.py dataset.npz OUTPUT_DIR.
The branch subset determines only the training pairs and internal validation
comparisons. ValueCar ranks the complete safe menu at deployment.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from e87_p4_safety import SafetyCar, FEATURE_NAMES

FORMAT = 'e87-p4-pairwise-v1'
SEED = 771
WIDTH = len(FEATURE_NAMES)
PAIRS = np.triu_indices(4, 1)
TIE = 1e-6
CONFIG = dict(seed=SEED, epochs=100, patience=12, batch=128, lr=.001,
              weight_decay=.01, grad_clip=1., holdout_fraction=.2,
              gap_quantile=.75, tie_epsilon=TIE, feature_clip=6.,
              hidden=[64, 32], loss='within-state weighted pairwise logistic')


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(WIDTH))
        self.register_buffer('std', torch.ones(WIDTH))
        a, b = CONFIG['hidden']
        self.net = nn.Sequential(nn.Linear(WIDTH, a), nn.SiLU(),
                                 nn.Linear(a, b), nn.SiLU(), nn.Linear(b, 1, bias=False))

    def forward(self, x):
        z = (x - self.mean) / self.std
        limit = CONFIG['feature_clip']
        return self.net(z.clamp(-limit, limit)).squeeze(-1)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sources():
    return {p.name: _sha(p) for p in (Path(__file__), Path(__file__).with_name('e87_p4_safety.py'))}


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        x, y, valid, maps = (data[k] for k in ('x', 'y', 'valid', 'maps'))
    n = len(x)
    if (x.shape != (n, 4, WIDTH) or y.shape != (n, 4) or valid.shape != y.shape
            or maps.shape != (n,) or x.dtype != np.float32 or y.dtype != np.float32
            or valid.dtype != np.bool_ or maps.dtype.kind != 'U' or np.any(maps == '')):
        raise ValueError('expected float32 x[N,4,41] and y[N,4], bool valid[N,4], Unicode maps[N]')
    if not np.isfinite(x[valid]).all() or not np.isfinite(y[valid]).all():
        raise ValueError('nonfinite branch features or outcomes')
    # The contents of padding slots must affect neither statistics nor gradients.
    x[~valid] = 0.
    y[~valid] = 0.
    return x, y, valid, maps


def _partition(maps):
    layouts = np.unique(maps)
    if len(layouts) < 2:
        raise ValueError('at least two independent maps required')
    rng = np.random.default_rng(SEED)
    count = max(1, round(CONFIG['holdout_fraction']*len(layouts)))
    heldout = rng.permutation(layouts)[:count]
    mask = np.isin(maps, heldout)
    return ~mask, mask


def _pairs(y, valid):
    a, b = PAIRS
    diff = y[:, a] - y[:, b]
    return np.where(valid[:, a] & valid[:, b] & (np.abs(diff) > TIE), diff, 0.)


def _loss(scores, gaps, scale):
    # Divide by comparable pairs per decision so larger menus do not dominate.
    # Tiny outcome differences have low weight. Outlier magnitudes are capped
    # at the training set's 75th percentile, with no heldout label statistics.
    a, b = PAIRS
    delta = scores[:, a] - scores[:, b]
    weight = (gaps.abs() / scale).clamp(max=1.)
    cost = F.softplus(-gaps.sign() * delta) * weight
    return (cost.sum(-1) / (gaps != 0.).sum(-1).clamp(min=1)).mean()


def _compare(x, y, valid, predicted):
    """Per-state choice quality on the evaluated subset, including outcome ties."""
    ids = x[:, :, FEATURE_NAMES.index('index')]
    best = np.where(valid, y, -np.inf).max(1)
    gaps = _pairs(y, valid)
    counts = (gaps != 0.).sum(1)
    a, b = PAIRS

    def summary(scores):
        masked = np.where(valid, scores, -np.inf)
        tied = masked == masked.max(1, keepdims=True)
        # Reproduce the deployment tie break even when branch slots are shuffled.
        chosen = np.where(tied, ids, np.inf).argmin(1)
        result = y[np.arange(len(y)), chosen]
        diff = scores[:, a] - scores[:, b]
        correct = (np.sign(diff) * np.sign(gaps) + 1.) * .5 * (gaps != 0.)
        rates = correct.sum(1) / np.maximum(counts, 1)
        return dict(mean_reward=float(result.mean(dtype=np.float64)),
                    mean_regret=float((best-result).mean(dtype=np.float64)),
                    top1=float(np.mean(best-result <= TIE)),
                    pair_accuracy=float(rates[counts > 0].mean()))

    random_reward = np.where(valid, y, 0.).sum(1) / valid.sum(1)
    return dict(F0=summary(-ids), F1=summary(x[:, :, FEATURE_NAMES.index('f1')]),
                F2=summary(x[:, :, FEATURE_NAMES.index('f2')]), V1=summary(predicted),
                oracle=summary(y), random=dict(mean_reward=float(random_reward.mean()),
                                              mean_regret=float((best-random_reward).mean())))


def load_ranker(checkpoint):
    """Load only tensor weights and plain metadata. Leave simulator RNG untouched."""
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (saved['format'] != FORMAT or saved['seed'] != SEED
            or tuple(saved['feature_names']) != FEATURE_NAMES
            or saved['sources'] != _sources()):
        raise ValueError('incompatible ranking checkpoint or changed sources')
    with torch.random.fork_rng(devices=[]):
        net = Ranker()
    net.load_state_dict(saved['net'])
    if not all(torch.isfinite(v).all() for v in net.state_dict().values()) or (net.std <= 0).any():
        raise ValueError('invalid ranking weights or normalization')
    return net.eval().requires_grad_(False)


def fit(dataset, output, device='cuda'):
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(format=FORMAT, seed=SEED, dataset_sha256=_sha(dataset), sources=_sources())
    done = output/'done.json'
    if done.exists():
        saved = json.loads(done.read_text())
        if (any(saved[k] != v for k, v in identity.items())
                or saved['model_sha256'] != _sha(output/'model.pt')
                or saved['metrics_sha256'] != _sha(output/'metrics.json')):
            raise ValueError('output already contains a different or damaged run')
        return saved
    x, y, valid, maps = _read(dataset)
    train, held = _partition(maps)
    gaps = _pairs(y, valid)
    informative = (gaps != 0.).any(axis=1)
    tr, va = train & informative, held & informative
    if not tr.any() or not va.any():
        raise ValueError('each split needs within-state outcome differences')
    scale = float(np.quantile(np.abs(gaps[tr][gaps[tr] != 0.]), CONFIG['gap_quantile']))
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = Ranker()
    points = x[tr][valid[tr]].astype(np.float64)
    model.mean.copy_(torch.from_numpy(points.mean(0)))
    std = points.std(0)
    model.std.copy_(torch.from_numpy(np.where(std > 1e-6, std, 1.)))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    tx, tg, vx, vg = [torch.as_tensor(a, device=device) for a in (x[tr], gaps[tr], x[va], gaps[va])]
    best, history = None, []
    for epoch in range(1, CONFIG['epochs'] + 1):
        model.train()
        total = torch.zeros((), device=device)
        order = torch.as_tensor(rng.permutation(len(tx)), device=device)
        for rows in order.split(CONFIG['batch']):
            opt.zero_grad(set_to_none=True)
            loss = _loss(model(tx[rows]), tg[rows], scale)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'], error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(rows)
        model.eval()
        with torch.no_grad():
            val = float(_loss(model(vx), vg, scale))
        if not np.isfinite(val):
            raise ValueError('nonfinite validation loss')
        history.append(dict(epoch=epoch, train_loss=float(total)/len(tx), val_loss=val))
        if best is None or val < best['val_loss']:
            best = dict(best_epoch=epoch, val_loss=val)
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best['best_epoch'] >= CONFIG['patience']:
            break

    def counts(mask):
        return dict(maps=np.unique(maps[mask]).tolist(), states=int(mask.sum()),
                    branches=int(valid[mask].sum()), ranked_states=int((mask & informative).sum()),
                    pairs=int((gaps[mask] != 0.).sum()))

    metadata = dict(**identity, **best, config=CONFIG, feature_names=list(FEATURE_NAMES),
                    train=counts(train), validation=counts(held), gap_scale=scale,
                    epochs_run=epoch, device=str(device), torch_version=str(torch.__version__))
    # Validate the actual CPU inference artifact before publishing a completion marker.
    with TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        path = folder/'model.pt'
        torch.save(dict(**metadata, net=weights), path)
        loaded = load_ranker(path)
        compare = held & (valid.sum(1) >= 2)
        with torch.inference_mode():
            predicted = loaded(torch.from_numpy(x[compare])).numpy()
        comparison = _compare(x[compare], y[compare], valid[compare], predicted)
        metrics = dict(**metadata, history=history, comparison=comparison,
                       comparison_states=int(compare.sum()),
                       scope='held-out maps, only replayed branches, at least two per state')
        report = folder/'metrics.json'
        report.write_text(json.dumps(metrics, allow_nan=False, indent=2)+'\n')
        result = dict(**identity, **best, epochs_run=epoch, model_sha256=_sha(path),
                      metrics_sha256=_sha(report), status='complete')
        marker = folder/'done.json'
        marker.write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
        for item in (path, report, marker):
            item.replace(output/item.name)
    return result


class ValueCar(SafetyCar):
    """Apply the learned score only after S9 hard checks, retaining stop fallback."""
    def __init__(self, i, case, net, *, checkpoint):
        super().__init__(i, case, net, arm='F2')
        self.ranker = load_ranker(checkpoint)

    @torch.inference_mode()
    def propose(self, o, detections):
        plan, _, _ = super().propose(o, detections)
        self._audit['arm'] = 'V1'
        if self.candidates:
            x = np.stack([c.features for c in self.candidates])
            scores = self.ranker(torch.from_numpy(x)).tolist()
            if not np.isfinite(scores).all():
                raise ValueError('nonfinite learned scores')
            self.candidates = tuple(replace(c, score=s) for c, s in zip(self.candidates, scores))
            for c in self.candidates:
                self._audit['candidates'][c.index]['score'] = c.score
        best = max(self.candidates, key=lambda c: c.score, default=None)
        motion, info = self.select(best.index if best is not None else -1)
        return plan, motion, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(fit(args.dataset, args.output, device=args.device)), flush=True)
