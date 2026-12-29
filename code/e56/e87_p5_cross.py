"""Add V1 on the 50 common starts and three common policies on P4 development."""
import random
from pathlib import Path
from unittest.mock import patch
import torch
import e87_p4_eval as ev
from e87_p4_train import ROOT as P4, r, sources
from e87_p4_value_run import setup as value_setup, MODEL
from e87_r_maps import BASE
ROOT=P4.parent/'parallel5'
original=ev.setup

def setup(ctx,arm,weight,digest):
    (value_setup if arm=='V1' else original)(ctx,arm,weight,digest)

def jobs(group,*args):
    folder=ROOT/'eval'/group
    folder.mkdir(exist_ok=True,parents=True)
    ck=r.read(P4/'titan/A5F_100000.json')
    weights={'A5L3':ev.OLD,'B2-common':ev.B2,'A5F':P4/'titan'/ck['path'],'V1':ev.B2}
    digest={a:r.sha(w) for a,w in weights.items()}
    assert digest['A5F']==ck['sha256'] and r.sha(MODEL)==r.read(MODEL.parent/'done.json')['model_sha256']
    val=r.read(r.PREV/'schedule.json')[:50]
    dev=r.read(P4/'development/verified.json')
    assert len(dev)==120 and not set(x['map_hash'] for x in val)&set(x['map_hash'] for x in dev)
    for c in val+dev:assert r.sha(BASE/c['path'])==c['sha']
    src=sources('A5F')
    for f in ['e87_p5_cross.py','e87_p4_value.py','e87_p4_safety.py','e87_p4_eval.py','e87_p4_value_run.py','e87_body_replay.py']:
        src[f]=r.sha(Path(f))
    meta=dict(group=group,files=src,seed=771,policy=digest,ranker=r.sha(MODEL),panels=dict(V1=val,common=dev),protocol='P4-disc-5Hz')
    file=folder/'manifest.json'
    if file.exists():assert r.read(file)==meta
    else:r.write(file,meta)
    rev=r.sha(file)
    random.Random(87501).shuffle(dev)
    tasks=[]
    for i,c in enumerate(dev):
        if i<len(val):tasks.append((group,'V1',val[i],ev.B2,digest['V1'],rev))
        for a in ['B2-common','A5L3','A5F']:tasks.append((group,a,c,weights[a],digest[a],rev))
    return tasks
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with patch.object(ev,'ROOT',ROOT),patch.object(ev,'jobs',jobs),patch.object(ev,'setup',setup):
        ev.batch('cross',84)
