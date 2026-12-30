"""Read TITAN's E87-P3 artifacts. Run from parallel3 with NumPy only, stdout is JSON."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def signature(s):
    return s['case'], s['map_hash'], s['case_seed']


def sample_stats(arm):
    d = Path(arm, '771')
    last = read(sorted((d/'ready').glob('*.json'))[-1])
    summary = read(d/'collect.json')
    assert summary['phase'] == 'complete' and last['steps'] == summary['steps']
    result = dict(steps=last['steps'], episodes=summary['episodes'])
    if arm in ('A1', 'A2'):
        logs = Path('logs', 'fit_'+arm+'.log').read_text().splitlines()
        errors = [float(l.split()[-1]) for l in logs if 'pre-update max logp difference' in l]
        assert len(errors) == last['batch'] + 1
        result.update(batches=len(errors), max_abs_logp_diff=max(errors))
    if arm not in ('A3', 'A4', 'A6'):
        return result
    total, valid, offsets, lengths = 0, 0, [], []
    files = sorted((d/'data').glob('*.npz'))
    assert len(files) == result['episodes']
    batches = {int(f.stem): read(f)['hash'] for f in (d/'ready').glob('*.json')}
    indices = set()
    for path in files:
        with np.load(path) as f:
            assert str(f['hash']) == batches[int(path.stem.split('_')[0])]
            assert int(f['seed']) == 771 and int(f['idx']) >= 50
            indices.add(int(f['idx']))
            x = f['x']
        total += len(x) * 2
        if arm in ('A3', 'A4'):
            valid += int((x[:, :, 9] >= 0).sum())
            continue
        z = x[x[:, :, 1497] >= 0]
        valid += len(z)
        n = z[:, 1496].astype(int)
        h = z[:, 1456:1496].reshape(-1, 10, 4)
        assert np.all((n >= 1) & (n <= 10)) and not h[n < 10, -1].any()
        last_xy = h[np.arange(len(n)), n-1, :2]
        lengths.extend(n)
        offsets.extend(np.linalg.norm(last_xy-h[:, -1, :2], axis=1)[n < 10])
    assert len(indices) == len(files) and total == 2 * result['steps']
    result.update(car_steps=total, valid_rows=valid)
    if arm == 'A6':
        result.update(history_counts_1_to_10=np.bincount(lengths)[1:].tolist(),
                      short_history=len(offsets), nonzero_offset=int(np.count_nonzero(offsets)),
                      median_offset_m_short=float(np.median(offsets)))
    else:
        result.update(last_collection_epsilon=last['epsilon'])
    return result


def pierson():
    root = Path('validation/A7')
    result = {}
    for name, expected in read(root/'scores.json').items():
        keys, versions = set(), Counter()
        stats = Counter()
        for f in (root/'P1-local-disc-common-v1'/name).glob('*/run.json'):
            s = read(f)['summary']
            assert s['arm'] == name and s['seed'] == 771 and s['radius'] == .30
            assert s['min_centre_distance'] >= .6 and s['min_static_gap'] >= s['buffer']
            assert s['link']['bytes_sent'] == 710*s['cycles']
            keys.add(signature(s))
            versions[(s['revision'], s['interface_sha256'])] += 1
            veto = sum(s['vetoes'].get(p, 0) for p in ('P0', 'P1'))
            n = len(s['events'])
            stats.update(first=int(n>0), double=int(n==2), clean=int(n==2 and not veto),
                         veto=veto, cycles=s['cycles'])
        assert len(keys) == sum(versions.values()) == 50 and dict(stats) == expected
        result[name] = dict(stats, versions=[dict(revision=r, interface=i, cases=n)
                                             for (r,i),n in sorted(versions.items())],
                            panel=hashlib.sha256(json.dumps(sorted(keys)).encode()).hexdigest())
    return result


if __name__ == '__main__':
    data = {'A'+str(i): sample_stats('A'+str(i)) for i in range(1, 7)}
    data['A7'] = pierson()
    print(json.dumps(data, indent=2))
