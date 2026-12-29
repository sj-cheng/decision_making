"""Train the candidate ranker after collection and compare on the exact P0-4 panel."""
import sys, shlex, time
from pathlib import Path
import subprocess as sp
from unittest.mock import patch
from functools import partial
import e87_p4_eval as ev
from e87_p4_train import ROOT,SEED,r,torch
from e87_p3_validate import HOST,SSH
from e87_p4_value import ValueCar,load_ranker

OUT=ROOT/'value'
REMOTE=str(OUT).replace('/data2/','/data1/',1)
CODE=str(Path(__file__).resolve().parent).replace('/data2/','/data1/',1)
MODEL=OUT/'fit/model.pt'

def transfer():
    ready=r.read(OUT/'ready.json')
    assert ready['states']==2000 and ready['sha']==r.sha(OUT/'dataset.npz')
    shell=lambda cmd:sp.run(SSH+[HOST,cmd],check=True,timeout=600)
    def rsync(*paths):
        sp.run(['rsync','-a','--timeout=60','--checksum','-e',shlex.join(SSH),*paths],
               check=True,timeout=180)
    shell('mkdir -p '+shlex.quote(REMOTE))
    rsync(OUT/'manifest.json',OUT/'dataset.npz',OUT/'ready.json',HOST+':'+REMOTE+'/')
    cmd=['bash','e87_p4.sh','fit_value','2','e87_p4_value.py',REMOTE+'/dataset.npz',REMOTE+'/fit']
    shell('cd '+shlex.quote(CODE)+' && '+shlex.join(cmd))
    MODEL.parent.mkdir(exist_ok=True)
    rsync(HOST+':'+REMOTE+'/fit/',str(MODEL.parent)+'/')
    proof=r.read(MODEL.parent/'done.json')
    assert proof['status']=='complete' and proof['dataset_sha256']==ready['sha']
    assert proof['model_sha256']==r.sha(MODEL) and proof['metrics_sha256']==r.sha(MODEL.parent/'metrics.json')
    load_ranker(MODEL)
    print('TITAN fit verified',proof)

def panel():
    dev=ROOT/'eval/dev'
    source=r.read(dev/'manifest.json')
    assert source['weights']['B2']==r.sha(ev.B2)
    assert r.sha(ROOT/'development/verified.json')==source['panel']
    assert all(r.sha(Path(p))==h for p,h in source['files'].items())
    folder=ROOT/'eval/value'
    folder.mkdir(parents=True,exist_ok=True)
    identity=dict(panel=source['panel'],policy=source['weights']['B2'],model=r.sha(MODEL),
                  dev=r.sha(dev/'manifest.json'),runner=r.sha(Path(__file__)),seed=SEED)
    meta=folder/'manifest.json'
    if meta.exists():assert r.read(meta)==identity
    else:r.write(meta,identity)
    rev=r.sha(meta)
    return [('value','V1',c,ev.B2,source['weights']['B2'],rev)
            for c in r.read(ROOT/'development/verified.json')]

def setup(ctx,arm,weight,digest):
    assert arm=='V1'
    def build(i,case,net):
        car=ValueCar(i,case,net,checkpoint=MODEL)
        propose=car.propose
        def measured(o,detections):
            t=time.perf_counter()
            plan,motion,info=propose(o,detections)
            info['total_ms']=(time.perf_counter()-t)*1000
            return plan,motion,info
        car.propose=measured
        return car
    ctx.enter_context(patch.object(ev.sim,'Pursuer',build))

def main():
    print(time.ctime(),'waiting for paired branch data',OUT)
    while not (OUT/'ready.json').exists():time.sleep(12)
    for attempt in range(12):
        try:
            transfer()
            break
        except (sp.SubprocessError,OSError) as exc:
            print(time.ctime(),exc)
            if attempt==11:raise
            time.sleep(30)
    while not (ROOT/'eval/dev/scores.json').exists():time.sleep(15)
    jobs=panel()
    assert len(jobs)==120
    with patch.object(ev,'setup',setup),patch.object(ev,'jobs',lambda *_: jobs):
        ev.batch('value',32)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
