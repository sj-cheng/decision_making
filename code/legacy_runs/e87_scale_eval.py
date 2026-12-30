"""Teacher diagnostics and post-training paired replay. The student never runs the expert."""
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

from e87_scale_collect import OUT, SRC, b2, sim, read, sha, Expert, load_run
from e87_follow import P0Car
from e87_follow_report import measure, report
from e87_full_eval import OUT as BASE, panel, PROTOCOL as BASE_PROTOCOL

PROTOCOL='E87-joint5000-eval-v1'
CHECKPOINT=OUT/'step_50000'
ARMS=('A1','A2','A3','A4')


def episode(root,arm,key,seed,c,digest):
    dest=root/'episodes'/arm/key
    if dest.exists():
        s=load_run(dest)['summary']
    else:
        start=time.monotonic()
        with sim.enable('cpu'):
            if arm=='teacher':
                s,logs,arrays,_=Expert().play(c,seed)
            else:
                tag=f'{arm}_{seed}'
                path=CHECKPOINT/(tag+'.pt')
                assert sha(path)==digest
                ck=torch.load(path,weights_only=True,map_location='cpu')
                assert (ck['model'],ck['games'],ck['step'])==(tag,5000,50000)
                net=sim.build('A4')
                net.load_state_dict(ck['net'])
                with patch.object(sim,'Pursuer',partial(P0Car,arm='safe05')), \
                        patch.object(sim,'actor',lambda _:(net.eval(),digest)):
                    s,logs,arrays=sim.play(c,seed,80)
        assert s['cycles']==80 or len(s['events'])==2
        assert s['link']['bytes_sent']==710*s['cycles']
        assert s['checkpoint_sha256']==digest
        s.update(arm=arm,layout=c['layout'],protocol=PROTOCOL,wall_seconds=time.monotonic()-start,
                 controller='joint_expert' if arm=='teacher' else 'safe05')
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path=Path(tmp)/'episode'
            path.mkdir()
            np.savez_compressed(path/'motion.npz',**arrays)
            b2.write(path/'run.json',dict(summary=s,logs=logs))
            load_run(path)
            path.rename(dest)
    assert (s['case'],s['case_seed'],s['map_hash'],s['arm'],s['seed'],s['checkpoint_sha256'])==(
        c['case'],c['seed'],c['map_hash'],arm,seed,digest)
    return s['cycles']


def evaluate(teacher):
    root=OUT/('teacher_dev' if teacher else 'student_dev')
    root.mkdir(exist_ok=True)
    arms=('teacher',) if teacher else ARMS
    workers=5 if teacher else 68
    base=read(BASE/'eval_manifest.json')
    schedule=read(OUT/'schedule.json')
    training={c['map_hash'] for c in schedule['cases']}
    games=[(k,s,c) for k,s,c in panel() if s==771 or not teacher]
    assert len(games)==(40 if teacher else 120)
    assert all(k in base['keys'] and c['map_hash'] not in training and
               base['worlds'][c['case']]==sha(Path(c['path'])) for k,s,c in games)
    assert read(BASE/'eval_progress.json')['phase']=='complete'
    cfg=read(OUT/'teacher.json')
    assert all(sha(SRC/f)==h for f,h in cfg['files'].items())
    done,errors=Counter(),{}
    cycles=0
    def progress(phase):
        state=dict(phase=phase,time=time.time(),workers=workers,total=len(games)*len(arms),
                   completed=sum(done.values()),per_arm=done,cycles=cycles,failed=list(errors))
        b2.write(root/'progress.json',state)
        print(time.ctime(),state,flush=True)
    progress('preparing')
    if teacher:
        models={'teacher_771':cfg['checkpoint']}
    else:
        progress('waiting_for_final_models')
        while read(OUT/'fit_progress.json')['phase']!='complete':
            time.sleep(30)
        models=read(CHECKPOINT/'checkpoints.json')
        assert len(models)==12
    stamp=root/'manifest.json'
    m=dict(protocol=PROTOCOL,code=sha(Path(__file__)),source=sha(OUT/'teacher.json'),
           keys=[k for k,s,c in games],arms=list(arms),models=models,base=sha(BASE/'eval_manifest.json'))
    if stamp.exists():
        assert read(stamp)==m
    else:
        b2.write(stamp,m)
    for a in arms:
        (root/'episodes'/a).mkdir(parents=True,exist_ok=True)
    progress('evaluating')
    with patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        for attempt in range(2):
            jobs={(a,k):(pool.submit(episode,root,a,k,s,c,models[f'{a}_{s}']))
                  for k,s,c in games for a in arms if not attempt or a+'_'+k in errors}
            futures={v:k for k,v in jobs.items()}
            for f in as_completed(futures):
                a,k=futures[f]
                try:
                    cycles+=f.result()
                    done[a]+=1
                    errors.pop(a+'_'+k,None)
                except Exception:
                    errors[a+'_'+k]=traceback.format_exc()
                    print(errors[a+'_'+k],flush=True)
                    b2.write(root/'errors.json',errors)
                progress('evaluating')
            if not errors:
                break
    assert not errors and sum(done.values())==len(arms)*len(games)
    progress('audit')
    ref=[measure(BASE/'episodes/frozen'/k,'frozen',k,BASE_PROTOCOL,base['models']['frozen'][str(s)])
         for k,s,c in games]
    for row in ref:
        row['arm']='A0'
    rows={'A0':ref}
    for a in arms:
        rows[a]=[measure(root/'episodes'/a/k,a,k,PROTOCOL,models[f'{a}_{s}']) for k,s,c in games]
    if teacher:
        for row in rows['teacher']:
            log=read(root/'episodes/teacher'/row['key']/'run.json')['logs']
            events=[(t['local'][j]['choice'],j in t['vetoed']) for t in log for j in ('P0','P1')]
            row['direct']=sum(c=='joint_local' and not v for c,v in events)
            row['alternative']=sum(c!='joint_local' for c,v in events)
            row['stop']=sum(c=='joint_brake' or v for c,v in events)
    comparisons=[(a,'A0') for a in arms]
    if teacher:
        title='教师诊断'
        description='仅种子 771。教师有联合规划权限、地图和当前车辆状态，A0 只用本地观测。用于诊断示范质量，不能与学生或外部方法作公平排名。教师的首选执行统计沿用了局部提议且全局保护放行的次数，包含局部自行绕行，与 A0 口径有差异。'
    else:
        title='5000 局联合教师蒸馏'
        description='A0 为原模型，A1 从旧权重继续训练，A2 从零训练，A3 在 A2 上提高双捕局权重，A4 再加相对位移和目标净距损失。各学生 50000 步、三个种子，同用 safe05 及本地观测。A0 复用已经回放核验的冻结组。'
        comparisons.extend([('A2','A1'),('A3','A2'),('A4','A3')])
    report(root,title,rows,comparisons,description,len(games))
    seed_metrics={}
    for a,group in rows.items():
        seed_metrics[a]={}
        for seed in sorted({s for k,s,c in games}):
            block=[r for r in group if r['key'].startswith(f'{seed}_')]
            seed_metrics[a][str(seed)]={k:sum(r[k] for r in block) for k in
                                        ('first','double','p_vetoes','p_clean_double','early_miss')}
    b2.write(root/'by_seed.json',seed_metrics)
    progress('complete')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OUT/'eval.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        evaluate(True)
        evaluate(False)
