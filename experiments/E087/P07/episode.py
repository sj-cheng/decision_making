"""One isolated P07 episode, shared by replay checks and the two CPU queues."""
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import e87_p4_eval as ev
import e87_p6_policy as strategies
import abc_policy
import comm_runtime
import ppo_policy
from references import decisions
from e87_r_maps import read, sha, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HOST = os.environ['P07_HOST']
DATA = ROOT/'inputs'
PEER = ROOT/'models/V2_without_peer_features/771/model.pt'
BASE = read(DATA/'pilot_inputs.json')
COMM = read(DATA/'comm_inputs.json')
CASES = {c['case']: c for c in read(DATA/'panel.json')}
ARMS = {a['name']:a for a in BASE['arms']}
ARMS.update({a['name']:dict(a,line='communication') for a in COMM['arms']})
CHECKS = {a:dict(name=a+'__ref5',policy=a,line='communication',link='ref5')
          for a in COMM['reference_5hz']}
CHECKS.update({a:ARMS[a+'_mean'] for a in ('A1C','A2C')})
HASH = {p.stem:sha(p) for p in DATA.glob('*.pt')}
SEED=771


def preflight():
    if not __debug__:
        raise ValueError('Assertions must be enabled')
    assert len(CASES)==120 and len(ARMS)==63
    assert COMM['parent_sha256']==sha(DATA/'pilot_inputs.json')
    assert sha(HERE/'comm_plan.py')==COMM['script_sha256']
    assert sha(HERE/'prepare.py')==BASE['preflight_sha256']
    assert sha(ev.B2)==HASH['B2']
    for f, digest in BASE['prior_sources'].items():
        assert sha(ROOT/'snapshot'/f)==digest, f
    for p in DATA.iterdir():
        if p.suffix in ('.npz','.pt') or p.name in ('panel.json','schedule.json'):
            assert sha(p) in BASE['inputs'].values(), p
    for c in CASES.values():
        assert sha(DATA/'worlds'/(c['case']+'.json'))==c['sha']
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def simulate(a,c,n=80):
    p=a['policy']
    case=dict(c,path=str(DATA/'worlds'/(c['case']+'.json')))
    with ExitStack() as stack:
        if a['line']=='communication':
            stack.enter_context(comm_runtime.installed(ev.sim,c,a['link']))
            car=strategies.build(p, DATA/'V2.pt' if p.startswith('V2') else None)
            stack.enter_context(patch.object(ev.sim,'Pursuer',car))
        elif a['line']=='ppo':
            stack.enter_context(ppo_policy.installed(ev.sim,a,DATA/(p+'.pt'),SEED,c))
        else:
            stack.enter_context(abc_policy.installed(ev.sim,a,DATA/'V2.pt',DATA/'V3.pt',PEER))
        stack.enter_context(ev.speed.fast())
        s,logs,arrays=ev.sim.play(case,SEED,n)
    assert s['seed']==SEED and s['case_seed']==c['seed'] and s['map_hash']==c['map_hash']
    assert s['checkpoint_sha256']==HASH[p if a['line']=='ppo' else 'B2']
    assert s['hz']==100 and s['radius']==.3 and (s['cycles']==n or len(s['events'])==2)
    if a['line']!='communication':
        assert s['link']['bytes_sent']==710*s['cycles']
    if a['line']=='ppo':
        assert all(r['local'][k]['ppo']['action']==a['action'] for r in logs for k in ('P0','P1'))
    return s,logs,arrays


def compare(src,s,logs,arrays):
    info=read(src/'record.json')
    assert s['checkpoint_sha256']==info['weight']
    events=lambda es: [(round(e['time']*100),e['pursuer'],e['evader']) for e in es]
    req=np.array([[z['local'][p]['requested'] for p in ('P0','P1')] for z in logs])
    err=lambda x,y: float(np.abs(x-y).max(initial=0)) if x.shape==y.shape else None
    with np.load(src/'motion.npz',allow_pickle=False) as ref:
        diffs={k:err(arrays[k],ref[k]) for k in ref.files}
    diffs['requests']=err(req,np.asarray(info['requests']))
    same_actions=decisions(logs)==info['actions']
    same_events=events(s['events'])==events(info['events'])
    return dict(ok=same_actions and same_events and all(v is not None and v<=1e-7 for v in diffs.values()),
                same_actions=same_actions,same_events=same_events,max_abs=diffs)


def replay(job):
    name,case=job
    s,logs,arrays=simulate(CHECKS[name],CASES[case])
    result=compare(ROOT/'controls'/name/case,s,logs,arrays)
    result.update(method=name,case=case,host=HOST,cycles=s['cycles'])
    write(ROOT/'checks'/f'{HOST}_{name}_{case}.json',result)
    return result


def one(job):
    name,case,revision=job
    a,c=ARMS[name],CASES[case]
    dst=ROOT/'eval'/name/case
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        s,logs,arrays=simulate(a,c)
        if a.get('action')=='mean':
            s['comparison']=compare(ROOT/'controls'/a['policy']/case,s,logs,arrays)
        s.update(arm=name,policy=a['policy'],line=a['line'],host=HOST,revision=revision,
                 world_sha256=c['sha'],protocol='E87-P07-disc-v1')
        with tempfile.TemporaryDirectory(dir=dst.parent,prefix='.partial-') as tmp:
            stage=Path(tmp)/'episode'
            stage.mkdir()
            np.savez_compressed(stage/'motion.npz',**arrays)
            write(stage/'run.json',dict(summary=s,logs=logs))
            ev.load_run(stage)
            stage.rename(dst)
    else:
        s=ev.load_run(dst)['summary']
    assert (s['arm'],s['world_sha256'],s['host'],s['revision'])==(name,c['sha'],HOST,revision)
    veto=sum(s['vetoes'].get(p,0) for p in ('P0','P1'))
    n=len(s['events'])
    return dict(games=1, first=int(n>0),double=int(n==2),clean=int(n==2 and not veto),
                veto=veto, cycles=s['cycles'], replay_mismatch=int(not s.get('comparison',{}).get('ok',True)))
