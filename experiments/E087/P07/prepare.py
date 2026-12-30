"""P07 protocol and input preflight. No worker, simulator or network is started."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
BASE = REPO/'current/E系列实验输出/e56_1000_cruise'
BODY = BASE/'e87/body_r030'
P4, P5, P6, P7 = (BODY/f'parallel{i}' for i in range(4,8))
DOCS = P7/'docs'

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build():
    dev = P4/'development/verified.json'
    cases = read(dev)
    assert len(cases) == len({c['case'] for c in cases}) == 120
    maps = Counter(c['map_hash'] for c in cases)
    assert len(maps) == 12 and set(maps.values()) == {10}
    for c in cases:
        assert sha(BASE/c['path']) == c['sha']
    exclusions = [P5/'holdout/verified.json', P6/'holdout/verified.json', BODY/'rebuild_5hz_v1/schedule.json']
    for path in exclusions:
        assert not maps.keys() & {c['map_hash'] for c in read(path)}
    inputs = [dev, *exclusions, BODY/'models/771.pt', P5/'value/dataset.npz',
              P5/'value/fit/771/model.pt', P6/'models/V3/771/model.pt', P6/'eval/plan.json']
    assert sha(inputs[5]) == read(P5/'value/ready.json')['sha']
    assert sha(inputs[6]) == read(P5/'value/fit/771/done.json')['model_sha256']
    assert sha(inputs[7]) == read(P6/'models/V3/771/done.json')['model_sha256']
    assert sha(dev) == read(P6/'eval/plan.json')['panels']['development']
    for name in ('A1C','A2C'):
        ck = read(P4/'titan'/f'{name}_30000.json')
        w = P4/'titan'/ck['path']
        assert ck['seed'] == 771 and sha(w) == ck['sha256']
        inputs.append(w)
    # References are development records only. No P05/P06 test layout is a pilot input.
    refs={}
    for name,info in read(P6/'eval/plan.json')['reused'].items():
        arm = name.split('_')[-1]
        if arm not in ('V2','V2fix','F2','F2fix'):
            continue
        folder=BASE/info['path']
        assert sha(folder/'scores.json')==info['scores'] and sha(folder/'manifest.json')==info['manifest']
        refs[arm]=folder
    for a in ('F2spread','F2spreadfix','V3'):
        refs[a]=P6/'eval'/f'development_771_{a}'
    for a in ('A1C','A2C'):
        refs[a]=P6/'external/eval'/f'development_771_{a}'
    for a,d in refs.items():
        assert {f.parent.name for f in (d/a).glob('*/run.json')}=={c['case'] for c in cases}
        file=d/'manifest.json'
        meta=read(file)
        if a=='F2':
            assert meta['weights']['F2']==sha(BODY/'models/771.pt')
        elif a in ('A1C','A2C'):
            assert meta['weight']==read(P4/'titan'/f'{a}_30000.json')['sha256']
        else:
            assert meta['weight']==sha(BODY/'models/771.pt')
            if a.startswith('V'):
                assert meta['ranker']==sha(P6/'models/V3/771/model.pt' if a=='V3' else P5/'value/fit/771/model.pt')
        inputs.append(file)
    arms = []
    for mm in (20,30):
        for method in ('V2','F2','F2spread'):
            arms.append(dict(line='clearance',name=f'{method}_floor{mm}',policy=method,
                             static_floor_mm=mm,static_cap_mm=50))
    arms.append(dict(line='peer',name='V2_without_peer_features',policy='V2',
                     refit='P05',mask_indices=[*range(30,39),40]))
    for car in (0,1):
        for duration in ('first_disagreement','all'):
            arms.append(dict(line='feedback',name=f'V3_P{car}_{duration}',policy='V2',
                             diagnostic_substitution='V3',car=car,duration=duration))
    for a in ('A1C','A2C'):
        for action in ('mean','sample'):
            arms.append(dict(line='ppo',name=f'{a}_{action}',policy=a,action=action,log_pre_and_post_mapping=True))
    assert len({a['name'] for a in arms})==len(arms)==15
    rel=lambda path:str(path.relative_to(REPO))
    sources={REPO/'code/e56'/f:h for f,h in read(P6/'eval/plan.json')['files'].items()}
    for k in ('e87_p4_agents.py','e87_p1/rmappo.py'):
        path=REPO/'code/e56'/k
        sources[path]=read(P6/'external/dev/plan.json')['files'][k]
    for path,h in sources.items():
        assert sha(path)==h, path
    base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    return dict(experiment='E87 P07',status='proposed_not_launched',base_commit=base_commit,
                source_note='HEAD is not the working tree. Pin runtime files separately before execution.',
                preflight_sha256=sha(HERE),command='python experiments/E087/P07/prepare.py',
                panel=rel(dev),cases=len(cases),layouts=len(maps),seed=771,confirmation_seeds=[771,772,773],
                protocol=dict(radius_m=.30,capture_lt_m=1.0,line_of_sight=True,link_hz=5,
                              simulation_hz=100,max_seconds=80,phase_switch=False),
                output=rel(P7),references={a:rel(d/a) for a,d in refs.items()},
                inputs={rel(f):sha(f) for f in inputs},prior_sources={rel(f.resolve()):v for f,v in sources.items()},
                arms=arms,planned_new_games=len(cases)*len(arms))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O to check input assertions.')
    plan=build()
    if sys.argv[1:] == ['--write']:
        DOCS.mkdir(parents=True,exist_ok=True)
        file=DOCS/'pilot_inputs.json'
        if file.exists() and read(file)!=plan:
            raise RuntimeError('Existing plan differs. Preserve it and create a new revision.')
        if not file.exists():
            with file.open('x') as f:json.dump(plan,f,ensure_ascii=False,indent=2)
    elif sys.argv[1:]:raise SystemExit('Optional flag: --write')
    print(plan['status'],plan['cases'],'starts',len(plan['arms']),'arms',plan['planned_new_games'],'planned games')
