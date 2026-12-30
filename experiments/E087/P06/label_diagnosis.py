"""Read-only CPU rescore of existing P06 branch menus and P06 holdout totals."""
from pathlib import Path
import os
import csv
import json
from collections import Counter

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parents[3] / 'current/E系列实验输出/e56_1000_cruise/e87/body_r030/parallel6'
OUT = ROOT / 'analysis'
TIE = 1e-6
A, B = np.triu_indices(4, 1)


def read(path):
    return json.loads(path.read_text())


def compare(y, valid):
    diff = y[:, A] - y[:, B]
    return np.where(valid[:, A] & valid[:, B] & (abs(diff) > TIE), diff, 0.)


def rates(y, scores, valid, selection):
    regret = np.where(valid, y, -np.inf).max(1) - y[np.arange(len(y)), selection]
    sign = np.sign(compare(y, valid))
    n = (sign != 0).sum(1)
    agreement = (1 + np.sign(scores[:, A] - scores[:, B]) * sign) / 2
    return dict(top1=(regret <= TIE).mean(), regret=regret.mean(),
                pair=((agreement * (sign != 0)).sum(1)[n > 0] / n[n > 0]).mean())


@torch.inference_mode()
def score(path, x):
    # Same CPU inference as code/e56/e87_p4_value.py, without simulator imports.
    w = torch.load(path, map_location='cpu', weights_only=True)['net']
    z = ((torch.from_numpy(x) - w['mean']) / w['std']).clamp(-6, 6)
    for i in (0, 2):
        z = F.silu(F.linear(z, w[f'net.{i}.weight'], w[f'net.{i}.bias']))
    return F.linear(z, w['net.4.weight']).squeeze(-1).numpy()


def summarize(mode, results):
    suffix = 'fix' if mode == 'fixed' else ''
    data = ROOT / 'value/full' / mode
    with np.load(data / 'dataset.npz') as f:
        d = dict(f)
    x, valid, y, short = (d[k] for k in ('x', 'valid', 'y', 'y3'))
    with np.load(ROOT / 'inputs/full' / ('V3team' + suffix) / 'dataset.npz') as f:
        team = f['y']
        assert np.array_equal(f['x'], x)
    models = ROOT / 'models'
    base = read(models / ('V3' + suffix) / '771/metrics.json')
    held = np.isin(d['maps'], base['validation']['maps'])
    long = d['horizon'] > 3
    out = dict(strata=read(data / 'ready.json')['strata'], n=int(len(x)), valid_n=int(held.sum()),
               quotas=dict(Counter(d['quota'].tolist())), after50=int((d['cycle'] > 50).sum()),
               one_captured=int(d['captured'].sum()))
    groups = {'all': np.ones(len(x), bool), 'long': long, 'late': d['cycle'] > 50,
              'fallback': d['stratum'] == 'random_fallback', 'long_validation': long & held}
    for name in np.unique(d['stratum']):
        groups['stratum_' + name] = d['stratum'] == name
    for k, labels in [('short', short), ('mixed', y)]:
        o = d['outcomes3' if k == 'short' else 'outcomes']
        diff = np.abs(compare(labels, valid))
        scale = np.quantile(diff[(diff > 0) & ~held[:, None]], .75)
        weight = np.minimum(diff / scale, 1.) / (diff > 0).sum(1, keepdims=True).clip(min=1)
        cap, veto = (o[:, A, i] != o[:, B, i] for i in range(2))
        tr = ~held[:, None]
        out[k] = dict(gap_scale=float(scale), branch_means=o[valid].mean(0, dtype=float).tolist(),
                      cap_variable=int((cap & (diff > 0)).any(1).sum()),
                      veto_variable=int((veto & (diff > 0)).any(1).sum()),
                      train_cap_diff_weight=float(weight[cap & tr].sum() / weight[~held].sum()),
                      train_progress_only_weight=float(weight[~cap & ~veto & tr].sum() / weight[~held].sum()))
    for key, first, second in [('horizon', short, y), ('team', y, team)]:
        u, v = compare(first, valid), compare(second, valid)
        both = (u != 0) & (v != 0)
        # Disjoint sets of best actions, allowing ties on either side.
        def best(labels):
            return valid & (labels >= np.where(valid, labels, -np.inf).max(1, keepdims=True) - TIE)
        changed = ~(best(first) & best(second)).any(1)
        out[key] = {g: dict(states=int(m.sum()), pairs=int(both[m].sum()),
                            pair_flips=int(((u[m] * v[m]) < 0).sum()), best_flips=int(changed[m].sum()))
                    for g, m in groups.items()}

    valid, x, y, short, team = (a[held] for a in (valid, x, y, short, team))
    row = np.arange(len(x))
    out['validation_maps_in_V2_train'] = {}
    for seed in (771, 772, 773):
        for kind in ('V2', 'V3short', 'V3', 'V3team', 'V3mask'):
            arm = kind + suffix
            folder = ROOT.parent / 'parallel5/value/fit' / str(seed) if kind == 'V2' else models / arm / str(seed)
            feat = x.copy()
            if kind == 'V3mask':
                feat[..., 30:39] = 0
                feat[..., 40] = 0
            scores = score(folder / 'model.pt', feat)
            tied = valid & (scores == np.where(valid, scores, -np.inf).max(1, keepdims=True))
            selected = np.where(tied, x[..., 0], np.inf).argmin(1)
            if kind == 'V2':
                v2 = selected
            original = read(folder / 'metrics.json')
            if kind == 'V2':
                overlap = set(base['validation']['maps']) & set(original['train']['maps'])
                out['validation_maps_in_V2_train'][seed] = len(overlap)
                assert not overlap
            result = dict(mode=mode, arm=arm, seed=seed, n=len(x), changed_vs_V2=(selected != v2).mean())
            for target, label in [('mixed', y), ('short', short), ('team', team)]:
                stat = rates(label, scores, valid, selected)
                result.update({target + '_' + k: v for k, v in stat.items()})
                if kind != 'V2' and target == {'V3short': 'short', 'V3team': 'team'}.get(kind, 'mixed'):
                    assert set(original['validation']['maps']) == set(base['validation']['maps'])
                    np.testing.assert_allclose(stat['top1'], original['comparison']['V1']['top1'])
                    np.testing.assert_allclose(stat['pair'], original['comparison']['V1']['pair_accuracy'])
            for k, val in zip(('captures', 'vetoes', 'progress'), d['outcomes'][held][row, selected].mean(0, dtype=float)):
                result['mixed_' + k] = val
            holdout = read(ROOT / 'eval' / f'holdout_{seed}_{arm}/scores.json')[arm]
            result.update({'holdout_' + k: v for k, v in holdout.items()})
            results.append(result)
    return out


if __name__ == '__main__':
    rows = []
    info = {mode: summarize(mode, rows) for mode in ('dynamic', 'fixed')}
    OUT.mkdir(exist_ok=True)
    (OUT / 'label_summary.json').write_text(json.dumps(info, indent=2) + '\n')
    with (OUT / 'label_validation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
