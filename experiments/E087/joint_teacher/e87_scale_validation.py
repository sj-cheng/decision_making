"""Fixed-trajectory validation on the joint teacher's held-out development episodes."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from unittest.mock import patch
import numpy as np
import torch
from pathlib import Path
import sys

_CRUISE = Path(__file__).resolve().parents[3] / "code" / "legacy_runs"
sys.path.insert(0, str(_CRUISE))

from e87_scale_eval import OUT, b2, sim, read, sha, panel, P0Car, ARMS
from e87_follow_report import atomic

VAL=OUT/'validation'
DEV=OUT/'teacher_dev'


def labels(frame,positions):
    n=len(frame)
    assert frame.shape==(n,2,432) and positions.shape==(n+1,4,2)
    np.testing.assert_allclose(frame[:,:,256:258]*10,positions[:-1,2:],rtol=0,atol=3e-6)
    t=np.arange(n-3)
    lag=np.arange(3,-1,-1)
    index=t[:,None]-lag*(t[:,None]>=lag)
    h=frame[index].transpose(0,2,1,3).reshape(-1,4,432)
    y=(positions[t+4,2:]-positions[t,2:]).reshape(-1,2)
    return h,y


@torch.inference_mode()
def replay(c):
    key='771_'+c['case']
    folder=DEV/'episodes'/'teacher'/key
    run=read(folder/'run.json')
    s=run['summary']
    with np.load(folder/'motion.npz',allow_pickle=False) as f:
        h,boxes=f['history'],f['boxes']
    model,digest=sim.actor(771)
    assert digest==s['checkpoint_sha256'] and c['map_hash']==s['map_hash']
    cars=[P0Car(i,c,model,arm='safe05') for i in range(2)]
    trackers,beliefs,maps=([getattr(car,k) for car in cars] for k in ('tracker','belief','local_map'))
    link=sim.Experiment('B2',{i:car.planner for i,car in enumerate(cars)},c,771)
    active=np.ones(2,dtype=bool)
    frames=[]
    for t,row in enumerate(run['logs']):
        start=h[t*100]
        poses=start[:,0]
        link.deliver(t)
        observations,plans={},{}
        for i,car in enumerate(cars):
            o,_=car.observe(t,start[i+2],poses[:2],active,boxes,link.receive(i,t))
            observations[i]=o
            plans[i],_,info=car.propose(o,sim.sensed_cars(i+2,poses,boxes))
            saved=row['local']['P'+str(i)]
            for name in ('camera','detections','captured'):
                assert info[name]==saved[name]
            for name in ('requested','learned'):
                np.testing.assert_allclose(info[name],saved[name],atol=1e-7,rtol=0)
            frames.append(car.planner.memory[i].sequence(t).copy())
        path=h[t*100:t*100+101,:,0]
        events=[ev for ev in s['events'] if round(ev['time']*100)-ev['sample']==100*t]
        link.advance(t,path[:,2:],path[:,:2],active.copy(),events,observations,plans,
                     trackers,beliefs,maps,boxes,sim.RAYS)
        for ev in events:
            beliefs[ev['pursuer']].capture(ev['evader'])
            active[ev['evader']]=False
        for i,car in enumerate(cars):
            car.executed(path[:,i+2])
    link.check(s['cycles'])
    frames=np.stack(frames)
    x,y=labels(frames[:,-1].reshape(-1,2,432),h[::100,:,0])
    np.testing.assert_array_equal(frames[:len(x)],x)
    np.savez_compressed(VAL/(key+'.npz'),x=x,y=y)
    return key


def prepare():
    VAL.mkdir(exist_ok=True)
    cases=[c for k,s,c in panel() if s==771]
    assert len(cases)==40 and read(DEV/'progress.json')['phase']=='complete'
    with patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        keys=[]
        for k in pool.map(replay,cases):
            keys.append(k)
            print(len(keys),k,flush=True)
    b2.write(VAL/'sources.json',{k:sha(VAL/(k+'.npz')) for k in keys})


def dataset(development):
    xs,ys=[],[]
    if development:
        keys=read(VAL/'sources.json')
        for k,d in keys.items():
            path=VAL/(k+'.npz')
            assert sha(path)==d
            with np.load(path) as f:
                xs.append(f['x'])
                ys.append(f['y'])
    else:
        # The first 500 entries contain one randomly chosen start on each training layout.
        cases=read(OUT/'schedule.json')['cases'][:500]
        assert len({c['map_hash'] for c in cases})==500
        for c in cases:
            with np.load(OUT/'episodes'/c['case']/'data.npz') as f:
                x,y=labels(f['frame'],f['positions'])
                xs.append(x)
                ys.append(y)
    return torch.from_numpy(np.concatenate(xs)),torch.from_numpy(np.concatenate(ys))


@torch.inference_mode()
def score():
    sets={k:dataset(k=='dev') for k in ('train','dev')}
    stats={}
    for step in (0,15000,50000):
        folder=OUT/f'step_{step}'
        if step and not (folder/'checkpoints.json').exists():
            continue
        for arm in (ARMS if step else ['A0']):
            for seed in (771,772,773):
                name=f'{arm}_{seed}'
                if step:
                    ck=folder/(name+'.pt')
                    assert read(folder/'checkpoints.json')[name]==sha(ck)
                    net=sim.build('A4')
                    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['net'])
                else:
                    net=sim.actor(seed)[0]
                net.eval()
                result={}
                for split,(x,y) in sets.items():
                    pred=torch.cat([net(chunk) for chunk in x.split(512)])
                    assert torch.isfinite(pred).all()
                    dist=(pred-y).norm(dim=1)
                    after=x[:,-1,276]==1
                    result[split]=dict(n=len(x),error=float(dist.mean()),after=float(dist[after].mean()),
                                       first=float(dist[~after].mean()))
                stats[f'{step}_{name}']=result
    b2.write(VAL/'scores.json',stats)
    lines=['# E87 固定教师轨迹上的预测误差','',
           '按车、按秒汇总预测的四秒位移与教师实际位移之间的欧氏距离，单位为米。仅统计有完整四秒标签的时刻，各模型的三个种子等权。'
           '训练样本取固定顺序前 500 局，每图一个起点。开发样本取 40 局独立地图上的教师轨迹。重放时核对了相机、捕获信息、模型目标和原始请求。'
           '模型只用本地观测。误差反映在教师经过的状态上能否还原教师动作，不能代替闭环双捕率。','',
           '| 组别 | 步数 | 训练样本 | 开发样本 | 开发首捕前 | 开发已知首捕后 |',
           '|---|---:|---:|---:|---:|---:|']
    for step in (0,15000,50000):
        for a in (ARMS if step else ['A0']):
            rows=[v for k,v in stats.items() if k.startswith(f'{step}_{a}_')]
            if not rows:
                continue
            values=[np.mean([r[k][m] for r in rows]) for k,m in
                    [('train','error'),('dev','error'),('dev','first'),('dev','after')]]
            lines.append(f'| {a} | {step} | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    atomic(VAL/'report.md','\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not (VAL/'sources.json').exists():
        prepare()
    score()
