"""From code/e56, replay logged requests without launching a simulator or learner."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from e87_ext_roll import ROOT, sha, read
from e87_body_motion import Request, reserve

out = ROOT / 'analysis'
assert out.resolve() == Path(__file__).resolve().parent


def external():
    folder = ROOT / 'validation' / '100000'
    result = {}
    revision = sha(Path('e87_ext_validation.py'))
    interface = sha(Path('e87_p1/evaluation.py'))
    for arm in sorted(read(folder/'scores.json')):
        counts = Counter()
        panel = set()
        speeds = []
        for f in sorted((folder/'P1-local-disc-common-v1'/arm).glob('*/run.json')):
            data = read(f)
            s = data['summary']
            assert s['interface_sha256'] == interface and s['revision'] == revision
            panel.add((s['case'],s['map_hash'],s['case_seed']))
            with np.load(f.with_name('motion.npz')) as a:
                hist = a['history']
            for t in data['logs']:
                for i, p in enumerate(('P0','P1')):
                    l = t['local'][p]
                    k = t['cycle']*100
                    counts['car_steps'] += 1
                    selected = l['choice'] == 'policy'
                    counts['local_policy'] += int(selected)
                    counts['executed_policy'] += int(selected and p not in t['vetoed'])
                    speeds.append(np.linalg.norm(hist[k+100, i+2, 1]))
                    if selected:
                        continue
                    request = Request(np.array(l['requested']),l['duration'],l['through'])
                    tr = reserve(hist[k, i+2], request, 1.125)
                    if tr is None:
                        counts['rejected_dynamics_or_stop'] += 1
                        assert l['rejected']['dynamics'] > 0
                    elif np.max(np.abs(tr[:, 0])) > 9.:
                        counts['rejected_domain'] += 1
                        assert l['rejected']['static'] > 0
                    else:
                        counts['rejected_local_clearance'] += 1
                        assert l['rejected']['static']+l['rejected']['vehicles'] > 0
        assert len(panel) == 50
        digest = hashlib.sha256(json.dumps(sorted(panel)).encode()).hexdigest()
        assert all(r['panel'] == digest for r in read(out/'titan_stats.json')['A7'].values())
        assert counts['car_steps'] == counts['local_policy'] + sum(
            v for k,v in counts.items() if k.startswith('rejected'))
        result[arm] = dict(counts, executed_fraction=counts['executed_policy']/counts['car_steps'],
                           mean_speed_at_cycle_end=float(np.mean(speeds)), panel=digest)
    return result


def divergence():
    records = list(csv.DictReader((out/'B2_S9.csv').open()))
    assert len(set(r['key'] for r in records)) == 480
    result = {k:Counter() for k in ('gain','loss','all_S9_car_steps')}
    for r in records:
        d = read(ROOT/'runs/S9'/r['key']/'run.json')
        total = result['all_S9_car_steps']
        for t in d['logs']:
            for p in ('P0','P1'):
                l = t['local'][p]
                total[l['choice']] += 1
                # Some rejected candidates might be AFTER the winner.
                # A positive difference guarantees an earlier feasible option.
                if l['selected_index'] > sum(l['rejected'].values()):
                    total['skipped_feasible_lower_bound'] += 1
        if r['outcome'] not in ('gain','loss'):
            continue
        t = d['logs'][int(r['cycle'])]
        info = t['local'][r['car']]
        assert info['choice'] == r['S9_choice']
        stats = result[r['outcome']]
        stats['cases'] += 1
        stats['same_request'] += int(r['same_request'])
        stats['before_first'] += int(r['before_first'])
        stats['no_veto_at_change_for_car'] += int(r['B2_veto_now']==r['S9_veto_now']=='0')
        stats['no_S9_veto_all_episode'] += int(r['S9_veto']=='0')
        stats['choice_search'] += int(info['choice']=='search')
        stats['skipped_feasible_lower_bound'] += int(info['selected_index'] > sum(info['rejected'].values()))
    return result


if __name__ == '__main__':
    print(json.dumps(dict(safety=divergence(), execution=external()), indent=2))
