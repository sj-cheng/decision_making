"""P07 B. Repeat the P05 full fit with explicit peer inputs zeroed before normalization."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))  # Run from code/e56 on both machines.
import e87_p4_value as value
from e87_r_maps import OUT, read, sha, write

SEED = 771
SPLIT = 875099
MASK = [*range(30, 39), 40]
DATA_SHA = 'b5fd2bfa584db85c0b4f8c17514dd282e22e06f9bb4d0db710e310e710e1dbcd'
SCHEDULE_SHA = '85d27dbec58a7be2d84ca953b754f49ce8cb38e3a94fa1a306398083837a8418'


def partitioner(schedule):
    if sha(schedule) != SCHEDULE_SHA:
        raise ValueError('expected original P05 training schedule')
    layouts = np.unique([c['map_hash'] for c in read(schedule)[50:]])
    if len(layouts) != 5000:
        raise ValueError('expected 5000 source maps')
    held = np.random.default_rng(SPLIT).permutation(layouts)[:1000]

    def partition(maps):
        if len(maps) != 20000 or not np.isin(maps, layouts).all():
            raise ValueError('unexpected P05 training maps or state count')
        valid = np.isin(maps, held)
        return ~valid, valid

    return partition


def fit(dataset, out, device, schedule):
    if sha(dataset) != DATA_SHA:
        raise ValueError('expected P05 full dataset')
    if value.FEATURE_NAMES[30:] != (
            'peer_present', 'peer_age', 'peer_distance', 'peer_next_distance',
            'peer_dx', 'peer_dy', 'peer_vx', 'peer_vy', 'marginal_coverage', 'f1', 'f2'):
        raise ValueError('unexpected P05 feature order')
    partition = partitioner(schedule)
    original_read, original_compare = value._read, value._compare
    reference = {}

    def masked_read(path):
        x, y, valid, maps = original_read(path)
        # P4 reports its F2 baseline on held maps with >=2 replayed branches.
        # Keep this reference outside the masked inputs used for the entire fit.
        compare = partition(maps)[1] & (valid.sum(1) >= 2)
        reference['f2'] = x[compare, :, 40]
        x[..., MASK] = 0.
        return x, y, valid, maps

    def compare(x, y, valid, predicted):
        raw = x.copy()
        raw[..., 40] = reference['f2']
        return original_compare(raw, y, valid, predicted)

    config = dict(seed=SEED, arm='V2_without_peer_features', mask_indices=MASK,
                  split_seed=SPLIT, schedule_sha256=SCHEDULE_SHA, fit_code=sha(Path(__file__)))
    with patch.object(value, 'SEED', SEED), patch.dict(value.CONFIG, **config), \
            patch.object(value, '_partition', partition), patch.object(value, '_read', masked_read), \
            patch.object(value, '_compare', compare):
        if (out / 'done.json').exists() and read(out / 'metrics.json')['config'] != value.CONFIG:
            raise ValueError('output belongs to a different training configuration')
        proof = value.fit(dataset, out, device)
        model = value.load_ranker(out / 'model.pt')
        metrics = read(out / 'metrics.json')
        if (metrics['config'] != value.CONFIG or (model.mean[MASK] != 0).any()
                or (model.std[MASK] != 1).any()):
            raise ValueError('inconsistent masked model or configuration')
        protocol = dict(**config, dataset=DATA_SHA, model=proof['model_sha256'],
                        device=torch.cuda.get_device_name() if device == 'cuda' else device)
        if not (out / 'protocol.json').exists():
            write(out / 'protocol.json', protocol)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--schedule', type=Path, default=OUT / 'schedule.json')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(fit(args.dataset, args.out, args.device, args.schedule)), flush=True)
