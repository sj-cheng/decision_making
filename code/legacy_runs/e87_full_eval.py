"""Paired, body-aware full-network adaptation on previously unused pilot starts."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from functools import partial
import fcntl
import multiprocessing as mp
from pathlib import Path
import random
import tempfile
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

from e87_full_data import OUT, SCREEN, SRC, b2, sim, sha, read
from e87_follow import P0Car, load_run
from e87_follow_report import measure, report

PROTOCOL='E87-full-tune-v1'
ARMS=('frozen','point','disc','team','post')
SAMPLE=870403
WORKERS=72


def panel():
    old=read(SCREEN/'manifest.json')
    excluded={k.split('_',1)[1] for k in old['keys']}
    rng=random.Random(SAMPLE)
    cases=sim.development_cases()
    subset=[]
    for layout in sorted({c['layout'] for c in cases}):
        available=sorted([c for c in cases if c['layout']==layout and c['case'] not in excluded],
                         key=lambda c:c['case'])
        assert len(available)==8
        subset+=rng.sample(available,2)
    assert len({c['case'] for c in subset})==40
    jobs=[(f"{s}_{c['case']}",s,c) for c in subset for s in b2.SEEDS]
    rng.shuffle(jobs)
    return jobs


class SwitchingCar(P0Car):
    def __init__(self,i,case,net,*,adapted):
        super().__init__(i,case,net,arm='safe05')
        self.original=net
        self.adapted=adapted

    def propose(self,obs,detections):
        switch=len(obs.belief.captured)==1
        self.planner.brain=self.adapted if switch else self.original
        plan,motion,info=super().propose(obs,detections)
        info['adapted']=switch
        return plan,motion,info


def prepare(jobs,models):
    old=read(SCREEN/'manifest.json')
    train=read(OUT/'data_manifest.json')
    assert all(sha(SRC/k)==h for k,h in train['code'].items())
    train_cfg=read(OUT/'training.json')
    assert sha(SRC/'e87_full_train.py')==train_cfg['script']
    digests={}
    for a in ARMS:
        digests[a]={}
        for s in b2.SEEDS:
            base=old['models'][str(s)]
            assert sim.actor(s)[1]==base
            if a=='frozen':
                digest=base
            else:
                name=f"{'team' if a=='post' else a}_{s}"
                digest=sha(OUT/'models'/f'{name}.pt')
                assert digest==models[name]
            digests[a][str(s)]=digest
    worlds={}
    for _,seed,c in jobs:
        if c['case'] in worlds:
            continue
        worlds[c['case']]=sha(Path(c['path']))
        boxes,state,_=sim.load_world(c)
        p=state[4:6,0].copy()
        np.testing.assert_array_equal(b2.lidar.raycast_lidar(p, boxes), b2.fast_scan(
            p,boxes,num_rays=256,max_range=10.,angle_offset=0.,noise_std=0.,rng=None))
    m=dict(keys=[item[0] for item in jobs],arms=list(ARMS),seed=SAMPLE,models=digests,
           worlds=worlds,protocol=PROTOCOL,script=sha(Path(__file__)),
           train=sha(OUT/'training.json'),sources=sha(OUT/'disc_sources.json'))
    path=OUT/'eval_manifest.json'
    if path.exists():
        assert read(path)==m
    else:
        b2.write(path,m)
    for a in ARMS:
        (OUT/'episodes'/a).mkdir(exist_ok=True,parents=True)
    return digests


def episode(arm,key,seed,c,digest):
    dest=OUT/'episodes'/arm/key
    if dest.exists():
        s=load_run(dest)['summary']
    else:
        net,base=sim.actor(seed)
        car=partial(P0Car,arm='safe05')
        if arm!='frozen':
            model='team' if arm=='post' else arm
            path=OUT/'models'/f'{model}_{seed}.pt'
            assert sha(path)==digest
            state=torch.load(path,map_location='cpu',weights_only=True)
            assert (state['arm'],state['seed'],state['base'])==(model,seed,base)
            if arm=='post':
                adapted,_=sim.actor(seed)
                adapted.load_state_dict(state['net'])
                car=partial(SwitchingCar,adapted=adapted.eval())
            else:
                net.load_state_dict(state['net'])
        else:
            assert digest==base
        start=time.monotonic()
        with sim.enable('cpu'),patch.object(sim,'Pursuer',car), \
                patch.object(sim,'actor',lambda _:(net.eval(),digest)):
            s,logs,arrays=sim.play(c,seed,80)
        s.update(arm=arm,layout=c['layout'],protocol=PROTOCOL,base_sha256=base,
                 wall_seconds=time.monotonic()-start,controller='safe05')
        assert s['cycles']==80 or len(s['events'])==2
        assert s['link']['bytes_sent']==710*s['cycles']
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            path=Path(tmp)/'episode'
            path.mkdir()
            np.savez_compressed(path/'motion.npz',**arrays)
            b2.write(path/'run.json',dict(summary=s,logs=logs))
            load_run(path)
            path.rename(dest)
    assert (s['case'],s['case_seed'],s['arm'],s['map_hash'],s['checkpoint_sha256'],s['seed'])==(
        c['case'],c['seed'],arm,c['map_hash'],digest,seed)
    return s['cycles']


def verify_switch(key):
    base=OUT/'episodes/frozen'/key
    post=OUT/'episodes/post'/key
    first=read(base/'run.json')['summary']['events'][:1]
    run=read(post/'run.json')
    assert first==run['summary']['events'][:1]
    time_first=first[0]['time'] if first else 80.
    stop=round(time_first*100)+1
    with np.load(base/'motion.npz') as a,np.load(post/'motion.npz') as b:
        np.testing.assert_array_equal(a['history'][:stop],b['history'][:stop])
    for r in run['logs']:
        for name in ('P0','P1'):
            info=r['local'][name]
            assert info['adapted']==(len(info['captured'])==1)
            assert not info['adapted'] or r['cycle']>=time_first
    return sum(r['local'][j]['adapted'] for r in run['logs'] for j in ('P0','P1'))


def summarize(jobs,digests):
    switches=sum(verify_switch(k) for k,_,_ in jobs)
    assert switches>0
    rows={a:[measure(OUT/'episodes'/a/k,a,k,PROTOCOL,digests[a][str(seed)]) for k,seed,c in jobs]
          for a in ARMS}
    comparisons=[('post','frozen'),('team','frozen'),('team','disc'),('disc','point'),
                 ('point','frozen'),('disc','frozen')]
    report(OUT,'全网络微调',rows,comparisons,
           '20 张开发地图各抽两个未参与输出层微调评测的起点，每起点三个种子，全部启用 safe05。'
           'frozen 为原模型，point 与 disc 分别用质点、圆车轨迹训练。team 加入成功收尾样本加权、'
           '相对位移和目标净距损失。post 仅在本车已知首捕后切换至 team，主要比较 post 与 frozen。'
           f'逐局核对首捕前四车轨迹，累计切换后决策 {switches} 次。各项均为开发集结果。',120)
    brief={}
    for a,group in rows.items():
        brief[a]={}
        for seed in b2.SEEDS:
            block=[r for r in group if r['key'].startswith(str(seed)+'_')]
            brief[a][str(seed)]={k:sum(r[k] for r in block) for k in
                                 ('first','double','p_vetoes','p_clean_double','early_miss')}
    b2.write(OUT/'by_seed.json',brief)


def run():
    jobs=panel()
    counts=Counter()
    errors={}
    cycles=0
    start=time.time()
    def publish(phase):
        data=dict(phase=phase,started=start,time=time.time(),workers=WORKERS,
                  total=len(jobs)*len(ARMS),per_arm=counts,completed=sum(counts.values()),
                  cycles=cycles,failed=list(errors))
        b2.write(OUT/'eval_progress.json',data)
        print(time.ctime(),data,flush=True)
    publish('waiting_for_checkpoints')
    while True:
        fit=read(OUT/'fit_progress.json')
        if fit['phase']=='complete':
            break
        if time.time()-fit['time']>1200:
            raise RuntimeError('training stalled')
        time.sleep(5)
    digests=prepare(jobs,fit['models'])
    start=time.time()
    publish('evaluate')
    with patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(WORKERS,mp_context=mp.get_context('fork')) as pool:
        waiting={pool.submit(episode,a,k,s,c,digests[a][str(s)]):(a,k)
                 for k,s,c in jobs for a in ARMS}
        for task in as_completed(waiting):
            a,k=waiting[task]
            try:
                cycles+=task.result()
                counts[a]+=1
            except Exception:
                errors[a+'_'+k]=traceback.format_exc()
                print(errors[a+'_'+k],flush=True)
                b2.write(OUT/'errors.json',errors)
            publish('evaluate')
    assert not errors and sum(counts.values())==600
    publish('audit')
    summarize(jobs,digests)
    publish('complete')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OUT/'eval.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
