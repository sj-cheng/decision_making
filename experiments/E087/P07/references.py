"""Collect P07 paired audit controls from the preflight's local records."""
import json
from pathlib import Path
import sys
import shutil


def decisions(logs):
    return [[row['vetoed'], *[[row['local'][p]['choice'], row['local'][p].get('selected_index')]
                                for p in ('P0','P1')]] for row in logs]


def collect(root):
    plan = json.loads((root/'inputs/pilot_inputs.json').read_bytes())
    cases = json.loads((root/'inputs/panel.json').read_bytes())
    for arm, path in plan['references'].items():
        if arm == 'V3':
            continue
        for c in cases:
            if not c['case'].endswith('_s00') and arm not in ('A1C', 'A2C'):
                continue
            src = Path(path)/c['case']
            dst = root/'controls'/arm/c['case']
            dst.mkdir(parents=True, exist_ok=True)
            run = json.loads((src/'run.json').read_bytes())
            s = run['summary']
            assert (s['world_sha256'],s['seed'],s['arm']) == (c['sha'],771,arm)
            info = dict(events=s['events'], actions=decisions(run['logs']), weight=s['checkpoint_sha256'],
                        requests=[[z['local'][p]['requested'] for p in ('P0','P1')] for z in run['logs']])
            (dst/'record.json').write_text(json.dumps(info, allow_nan=False))
            shutil.copyfile(src/'motion.npz', dst/'motion.npz')
    print('prepared',len(list((root/'controls').glob('*/*/record.json'))),'reference episodes')


if __name__ == '__main__':
    collect(Path(sys.argv[1]))
