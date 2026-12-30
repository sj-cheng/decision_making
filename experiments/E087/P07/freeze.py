"""Lock the 63 x 120 formal queue to a single verified replay environment."""
import hashlib
import json
from pathlib import Path
import sys


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(d):
    data=d/'inputs'
    base=read(data/'pilot_inputs.json')
    comm=read(data/'comm_inputs.json')
    checks=read(d/'meta/main-checks.json')
    assert checks['completed']==checks['total']==96
    assert set(checks['passed'])==set(comm['reference_5hz'])|{'A1C','A2C'}
    arms={a['name']:a for a in base['arms']}
    arms.update({a['name']:dict(a,line='communication') for a in comm['arms']})
    cases=[c['case'] for c in read(data/'panel.json')]
    assert len(arms)==63 and len(set(cases))==120
    assert len(list((d/'controls').glob('*/*/motion.npz')))==312
    files=[d/'meta/main-checks.json']
    for parent in ('inputs','snapshot','models'):
        files.extend(f for f in (d/parent).rglob('*') if f.is_file()
                     and f.suffix in ('.py','.sh','.pt','.json','.npz','.so'))
    trained=d/'models/V2_without_peer_features/771'
    assert read(trained/'done.json')['model_sha256']==sha(trained/'model.pt')
    assert read(trained/'done.json')['metrics_sha256']==sha(trained/'metrics.json')
    assert read(trained/'protocol.json')['fit_code']==sha(d/'snapshot/experiments/E087/P07/peer_fit.py')
    manifest=dict(experiment='E87 P07',run_id=d.name,arms=arms,seed=771,
                  protocol='E87-P07-disc-v1',cycles=80,simulation_hz=100,discs_m=.30,
                  training='titan',formal_trajectories='main',replay_check='titan',
                  totals=dict(main=len(arms)*len(cases),titan=0),
                  commands=['bash snapshot/experiments/E087/P07/run.sh '+arg for arg in ('fit','check','eval')],
                  assignment={a:dict.fromkeys(cases,'main') for a in arms},
                  files={str(f.relative_to(d)):sha(f) for f in sorted(files)})
    out=d/'meta/plan.json'
    if out.exists():
        assert read(out)==manifest
    else:
        with out.open('x') as f:
            json.dump(manifest, f, ensure_ascii=False, sort_keys=True)
    print('frozen',manifest['totals'],len(files),'files',sha(out))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Requires assertions')
    freeze(Path(sys.argv[1]))
