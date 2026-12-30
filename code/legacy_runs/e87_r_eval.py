"""Evaluate transferred and retrained policies only on the main host with B2 disc geometry."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from collections import Counter,deque
import time,random,tempfile,traceback,sys,multiprocessing as mp
import numpy as np
import torch
from e87_r_maps import OUT,BASE,ROOT,TITAN,read,write,sha
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E087/rebuild"))
from e87_r_fit import SEEDS,PLAN,EXPORT
from e87_body_replay import load_run
from e87_link import Experiment
import e87_body_batch as batch
from e87_body_batch import sim

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E087/P00"))

from e87_p0_report import paired,BOOTSTRAPS,BOOT_SEED

DEV=OUT/'evaluation'
# R0 uses the existing 600 B2 disc-v2 replays, never the safe05 small panel.
ARMS={'R1':['B2'],'R2':['B2'],'R3':['B2'],'R4':['B2','B3','B1'],
      'R5':['B5','B6','B4'],'R6':['A2','A3','A4','D6','A1'],
      'oldA7':['B5','B6'],'oldB1':['A2','A3','A4'],'oldA4':['B3']}
FREQ={k:0 if k in ('B1','B4','A1') else 10 if k=='D6' else 5 for v in ARMS.values() for k in v}
BASELINE={'B2':'R0_B2','B5':'oldA7_B5','B6':'oldA7_B6','B3':'oldA4_B3',
          'A2':'oldB1_A2','A3':'oldB1_A3','A4':'oldB1_A4'}

def source(a,s):
    if a=='oldA7': return OUT/'oldA7'/f'{s}.pt'
    if a=='oldB1': return BASE/'e85'/ROOT.name/'B1'/f'{s}.pt'
    if a=='oldA4': return OUT.parent/'models'/f'{s}.pt'
    return EXPORT/f'{a}_{s}.pt'

@lru_cache(10)
def actor(a,s):
    p=source(a,s)
    ck=torch.load(p,map_location='cpu',weights_only=True)
    if a in PLAN:
        g,n,it,_=PLAN[a]
        assert (ck['arm'],ck['seed'],ck['model'],ck['games'],ck['steps'],ck['run'])==(a,s,g,n,it,sha(OUT/'teacher.json'))
        keys=['valid']+[str(k) for k in (5000,20000,50000) if k<=n]
        assert ck['data']==[read(OUT/'cache'/(k+'.json'))['sha'] for k in keys]
    net=sim.build('A7' if a in ('oldA7','R5') else 'A4')
    net.load_state_dict(ck['net'])
    return net.eval(),sha(p)

def run(a,conf,seed,c,cycles):
    model=actor(a,seed)
    with patch.object(sim,'actor',lambda _:model),patch.object(sim,'Experiment',lambda _,*args: Experiment(conf,*args)):
        s,logs,arrays=sim.play(c,seed,cycles)
    assert s['link']['packets']==2*FREQ[conf]*s['cycles'] and s['link']['bytes_sent']==71*s['link']['packets']
    s.update(config=conf,arm=a,layout=c['layout'],protocol='E87-R-eval-v1',comm_hz=FREQ[conf])
    return s,logs,arrays

def episode(job):
    a,conf,seed,c=job
    p=DEV/(a+'_'+conf)/(str(seed)+'_'+c['case'])
    if not p.exists():
        s,logs,arrays=run(a,conf,seed,c,80)
        with tempfile.TemporaryDirectory(dir=DEV) as d:
            tmp=Path(d)/'episode'
            tmp.mkdir()
            np.savez_compressed(tmp/'motion.npz',**arrays)
            write(tmp/'run.json',dict(summary=s,logs=logs))
            load_run(tmp)
            tmp.rename(p)
    else:
        s=read(p/'run.json')['summary']
    assert (p/'motion.npz').stat().st_size>0
    assert (s['arm'],s['config'],s['checkpoint_sha256'])==(a,conf,actor(a,seed)[1])
    return s

def measure(s):
    ev=s['events']
    assert s['cycles']==80 or len(ev)==2
    assert s['radius']==.3 and s['hz']==100 and s['min_centre_distance']>=.6 and s['min_static_gap']>=s['buffer']
    veto=sum(s['vetoes'].get(k,0) for k in ('P0','P1'))
    win=len(ev)==2
    return dict(key=str(s['seed'])+'_'+s['case'],layout=s['layout'],map_hash=s['map_hash'],case_seed=s['case_seed'],
        first=int(bool(ev)),double=int(win),clean_double=int(win and not s['vetoes']),p_clean_double=int(win and not veto),
        double_s=ev[-1]['time'] if win else 80.,veto_case=int(bool(s['vetoes'])),p_veto_case=int(bool(veto)),
        veto=veto,cycles=s['cycles'])

def report():
    tables={'R0_B2':[measure(REF[k]) for k in sorted(REF)]}
    assert sum(r['double'] for r in tables['R0_B2'])==420
    for p in sorted(DEV.glob('*.json')):
        if p.stem not in GROUPS: continue
        cells=read(p)
        assert sorted(cells)==sorted(REF)
        tables[p.stem]=[measure(cells[k]) for k in sorted(REF)]
    samples=np.random.default_rng(BOOT_SEED).integers(20,size=(BOOTSTRAPS,20))
    lines=['# E87 车体重训开发集评测','','每组 20 张图、200 个起点、3 个种子。表中仅列完整组。双捕耗时按 80 秒封顶，否决仅计追捕车。'
           '双捕率差按 20 张地图配对重采样，括号内为 95% 区间，未校正多重比较。','',
           '| 模型与通信 | Hz | 首捕 | 双捕 | 双捕率 | 无否决双捕 | 每百周期否决 | 均时 (秒) | 相对 R0 (百分点) | 同通信旧模型差 (百分点) |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag,rows in tables.items():
        arm,g=tag.split('_')
        def total(k): return sum(r[k] for r in rows)
        def change(ref):
            if ref not in tables or ref==tag: return '—'
            d=paired(rows,tables[ref],samples)['win_pp']
            return f"{d['change']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        lines.append(f"| {tag} | {FREQ[g]} | {total('first')} | {total('double')} | {total('double')/6:.2f}% | "
                     f"{total('p_clean_double')} | {100*total('veto')/total('cycles'):.2f} | {total('double_s')/600:.2f} | "
                     f"{change('R0_B2')} | {change(BASELINE.get(g)) if arm in PLAN else '—'} |")
    tmp=DEV/'report.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(DEV/'report.md')

GROUPS=[a+'_'+g for rank in range(5) for a,conf in ARMS.items() for g in conf[rank:rank+1]]
def panel():
    global REF
    REF=read(batch.OUT/'complete.json')
    assert len(REF)==600
    cases=sim.development_cases()
    assert len(cases)==200 and len({c['map_hash'] for c in cases})==20
    for c in cases:
        for s in SEEDS:
            b=REF[str(s)+'_'+c['case']]
            assert (b['map_hash'],b['case_seed'],b['layout'])==(c['map_hash'],c['seed'],c['layout'])
    return cases

def evaluate(tag,cases,workers):
    a,g=tag.split('_')
    (DEV/tag).mkdir(exist_ok=True)
    jobs=[(a,g,s,c) for s in SEEDS for c in cases]
    random.Random(870608).shuffle(jobs)
    queue=deque(jobs)
    done={}
    pending={}
    attempts=Counter()
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        while pending or queue:
            while queue and len(pending)<workers*2:
                job=queue.popleft()
                pending[pool.submit(episode,job)]=job
            for future in wait(pending,return_when=FIRST_COMPLETED)[0]:
                job=pending.pop(future)
                key=str(job[2])+'_'+job[3]['case']
                try: s=future.result()
                except Exception:
                    traceback.print_exc()
                    attempts[key]+=1
                    if attempts[key]>=2: raise
                    queue.append(job)
                    continue
                measure(s)
                done[key]=s
            write(DEV/'progress.json',dict(phase='evaluating',tag=tag,completed=len(done),workers=workers,time=time.time(),
                 finished=[k for k in GROUPS if (DEV/(k+'.json')).exists()]))
    assert sorted(done)==sorted(REF)
    write(DEV/(tag+'.json'),done)
    report()

if __name__=='__main__':
    assert not TITAN
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases=panel()
    DEV.mkdir(exist_ok=True)
    with sim.enable('cpu'),patch.object(batch.lidar,'raycast_lidar',batch.fast_scan):
        if sys.argv[1]=='test':
            for a,g in [('oldA7','B5'),('oldB1','A3'),('oldA4','B1'),('oldB1','D6'),('oldA7','B6')]:
                s,_,_=run(a,g,771,cases[0],2)
                print(a,g,s['link'])
        else:
            report()
            sim.play(cases[0],771,2)
            while True:
                waitlist=[k for k in GROUPS if not (DEV/(k+'.json')).exists()]
                if not waitlist: break
                ready=[k for k in waitlist if all(source(k.split('_')[0],s).exists() for s in SEEDS)]
                if ready:
                    full=(OUT/'cache/50000.json').exists()
                    evaluate(ready[0],cases,80 if full else 14)
                else:
                    write(DEV/'progress.json',dict(phase='waiting',unfinished=waitlist,time=time.time()))
                    time.sleep(30)
            write(DEV/'progress.json',dict(phase='complete',groups=len(GROUPS),episodes=len(GROUPS)*600))
