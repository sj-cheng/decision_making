"""Matched E87 student check when all 5000 games first became available."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import fcntl
import multiprocessing as mp
from pathlib import Path
import tempfile
import time
import traceback
from unittest.mock import patch
import numpy as np
import torch
from e87_scale_eval import (OUT, BASE, BASE_PROTOCOL, ARMS, panel, P0Car, b2, sim, sha,
                            read, measure, report, load_run)

ROOT=OUT/'student_dev_15000'
STEP=15000
MODELS=OUT/f'step_{STEP}'
PROTOCOL='E87-joint5000-step15000-v1'
WORKERS=70


def run_one(arm,key,seed,c,digest):
    dest=ROOT/'episodes'/arm/key
    if dest.exists():
        s=load_run(dest)['summary']
    else:
        tag=f'{arm}_{seed}'
        p=MODELS/(tag+'.pt')
        assert sha(p)==digest
        ck=torch.load(p,weights_only=True,map_location='cpu')
        assert (ck['model'],ck['games'],ck['step'])==(tag,5000,STEP)
        net=sim.build('A4')
        net.load_state_dict(ck['net'])
        start=time.monotonic()
        with sim.enable('cpu'),patch.object(sim,'Pursuer',partial(P0Car,arm='safe05')), \
                patch.object(sim,'actor',lambda _:(net.eval(),digest)):
            s,logs,arrays=sim.play(c,seed,80)
        assert s['cycles']==80 or len(s['events'])==2
        assert s['link']['bytes_sent']==710*s['cycles']
        s.update(arm=arm,protocol=PROTOCOL,layout=c['layout'],controller='safe05',
                 wall_seconds=time.monotonic()-start,step=STEP)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path=Path(tmp)/'run'
            path.mkdir()
            np.savez_compressed(path/'motion.npz',**arrays)
            b2.write(path/'run.json',dict(summary=s,logs=logs))
            load_run(path)
            path.rename(dest)
    assert (s['case'],s['case_seed'],s['map_hash'],s['arm'],s['seed'],s['checkpoint_sha256'])==(
        c['case'],c['seed'],c['map_hash'],arm,seed,digest)
    return s['cycles']


def main():
    base=read(BASE/'eval_manifest.json')
    cfg=read(OUT/'teacher.json')
    src=Path(__file__).resolve().parent
    assert all(sha(src/k)==v for k,v in cfg['files'].items())
    games=panel()
    assert [k for k,s,c in games]==base['keys']
    hashes={c['map_hash'] for c in read(OUT/'schedule.json')['cases']}
    assert all(c['map_hash'] not in hashes and sha(Path(c['path']))==base['worlds'][c['case']]
               for k,s,c in games)
    models=read(MODELS/'checkpoints.json')
    manifest=dict(protocol=PROTOCOL,code=sha(Path(__file__)),models=models,keys=base['keys'],
                  base=sha(BASE/'eval_manifest.json'),source=sha(OUT/'teacher.json'))
    stamp=ROOT/'manifest.json'
    if stamp.exists():
        assert read(stamp)==manifest
    else:
        b2.write(stamp,manifest)
    for a in ARMS:
        (ROOT/'episodes'/a).mkdir(exist_ok=True,parents=True)
    done,failed=Counter(),{}
    started=time.time()
    cycles=0
    def update(phase):
        state=dict(started=started,time=time.time(),phase=phase,workers=WORKERS,completed=sum(done.values()),
                   total=len(games)*len(ARMS),per_arm=done,failed=list(failed),cycles=cycles)
        b2.write(ROOT/'progress.json',state)
        if sum(done.values())%20==0:
            print(time.ctime(),state,flush=True)
    update('evaluating')
    with patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(WORKERS,mp_context=mp.get_context('fork')) as pool:
        for attempt in range(2):
            jobs={pool.submit(run_one,a,k,s,c,models[f'{a}_{s}']):(a,k)
                  for k,s,c in games for a in ARMS if not attempt or a+'_'+k in failed}
            for f in as_completed(jobs):
                a,k=jobs[f]
                try:
                    cycles+=f.result()
                    done[a]+=1
                    failed.pop(a+'_'+k,None)
                except Exception:
                    failed[a+'_'+k]=traceback.format_exc()
                    b2.write(ROOT/'errors.json',failed)
                    print(failed[a+'_'+k],flush=True)
                update('evaluating')
            if not failed:
                break
    assert not failed and sum(done.values())==480
    update('audit')
    rows={'A0':[measure(BASE/'episodes/frozen'/k,'frozen',k,BASE_PROTOCOL,
                        base['models']['frozen'][str(s)]) for k,s,c in games]}
    for r in rows['A0']:
        r['arm']='A0'
    for a in ARMS:
        rows[a]=[measure(ROOT/'episodes'/a/k,a,k,PROTOCOL,models[f'{a}_{s}']) for k,s,c in games]
    report(ROOT,'联合教师蒸馏 15,000 步对照',rows,[(a,'A0') for a in ARMS],
           '数据采集结束时的中期检查点。每组使用相同的 40 个开发起点和三个种子，执行器均为 safe05。'
           'A0 复用原始冻结模型。此组仅用来诊断继续训练的影响，不参与选模。',120)
    update('complete')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'mid.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
