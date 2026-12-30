"""Audit completed E87 disc replays while the batch runs. Report only a full set."""
import csv
import fcntl
import json
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code" / "legacy_runs"))

from e87_body_replay import load_run

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "experiments"))
from E087.locations import stage

OUT = stage("B2/evaluation")
OLD = stage("point") / 'analysis_1228/titan.csv'


def save(path, content):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(content)
    tmp.replace(path)


def audit(folder):
    s = load_run(folder)['summary']
    assert s['requested_cycles']==80 and (len(s['events'])==2 or s['cycles']==80)
    assert s['protocol']=='B2-disc-0.30-v2'
    assert folder.name == str(s['seed'])+'_'+s['case']
    return s


def compare(old, results):
    rows = []
    for key, r in sorted(old.items()):
        s = results[key]
        assert (s['seed'], s['case'], s['map_hash'], s['layout'], s['case_seed']) == (
            int(r['seed']), r['case'], r['hash'], int(r['layout']), int(r['case_seed']))
        events = s['events']
        vetoes = s['vetoes']
        rows.append(dict(case=s['case'], seed=s['seed'], layout=s['layout'],
            old_double=int(int(r['captures'])==2), new_double=int(len(events)==2),
            old_capped_s=float(r['double']), new_capped_s=events[-1]['time'] if len(events)==2 else 80.,
            old_first_s=float(r['first']), new_first_s=events[0]['time'] if events else 80.,
            captures=len(events), min_static_m=s['min_static_gap'], min_center_m=s['min_centre_distance'],
            min_pursuer_center_m=s['gaps']['pairs']['P0-P1']+.6, cycles=s['cycles'],
            vetoes=sum(vetoes.values()), pursuer_vetoes=sum(vetoes.get(j,0) for j in ('P0','P1'))))
    assert len(rows)==600 and len(set(r['layout'] for r in rows))==20
    def col(k):
        return np.array([r[k] for r in rows])
    win, base = col('new_double'), col('old_double')
    assert base.sum()==501
    delta = win-base
    def interval(x):
        means = np.array([x[col('layout')==i].mean() for i in sorted(set(col('layout')))])
        samples = np.random.default_rng(870103).choice(means, (50000,20)).mean(axis=1)
        return np.percentile(samples, [2.5,97.5])
    lo, hi = interval(delta*100)
    with (OUT/'pairs.tmp').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUT/'pairs.tmp').replace(OUT/'pairs.csv')
    veto = col('vetoes')
    report = f"""# B2 圆形车体复评

同一批 20 张开发地图，每图 10 个起点，每个起点使用 771、772、773 三个模型种子。600 局轨迹均已复核。车体半径 0.30 米，捕获仍要求车心距小于 1 米且无遮挡。捕获时间按 80 秒截尾。

| 指标 | 旧点模型 | 圆形车体 |
|---|---:|---:|
| 80 秒内双捕 | {base.sum()}/600 | {win.sum()}/600 |
| 双捕率 | {100*base.mean():.2f}% | {100*win.mean():.2f}% |
| 首捕平均时间 | {col('old_first_s').mean():.2f} 秒 | {col('new_first_s').mean():.2f} 秒 |
| 双捕平均时间 | {col('old_capped_s').mean():.2f} 秒 | {col('new_capped_s').mean():.2f} 秒 |

双捕率变化 {100*delta.mean():+.2f} 个百分点。按地图配对重采样 50,000 次，95% 区间为 [{lo:+.2f}, {hi:+.2f}] 个百分点。旧版未双捕而新版双捕 {(delta>0).sum()} 局，反向 {(delta<0).sum()} 局。

四车最小中心距 {col('min_center_m').min():.6f} 米，两追捕车最小中心距 {col('min_pursuer_center_m').min():.6f} 米。最小静态净距 {col('min_static_m').min():.6f} 米，包含出生时刻。

仿真器在 {(veto>0).sum()} 局中否决了 {veto.sum()} 个动作，追捕车占 {col('pursuer_vetoes').sum()} 个。全程无需全局否决且双捕 {((win==1)&(veto==0)).sum()}/600 局。全局保护不能当作本地策略独立保证安全的证据。

本次同时改变了双方车体约束、避让和被捕后停车规则。旧结果来自开发集点模型，不能用差值单独归因于车体半径，也不能据此推断实车表现。详见 [逐局配对结果](pairs.csv)。
"""
    save(OUT/'report.md', report)
    print(report, flush=True)


def main():
    with (OUT/'audit.lock').open('a') as lock, OLD.open() as f:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = {r['seed']+'_'+r['case']: r for r in csv.DictReader(f) if r['arm']=='B2'}
        assert len(old)==600
        manifest = json.loads((OUT/'manifest.json').read_text())
        results = {}
        with ProcessPoolExecutor(4) as pool:
            while len(results)<len(old):
                todo = [p for p in (OUT/'episodes').iterdir() if p.name not in results]
                for path, s in zip(todo, pool.map(audit, todo)):
                    assert path.name in old and s['checkpoint_sha256']==manifest['models'][str(s['seed'])]
                    results[path.name] = s
                    save(OUT/'audit.json', json.dumps(dict(verified=len(results), total=len(old), time=time.time())))
                if not todo:
                    status = json.loads((OUT/'progress.json').read_text())
                    if time.time()-status['time']>600 or (status['failed'] and not status['running']):
                        raise RuntimeError('batch stalled or incomplete')
                    time.sleep(4)
        compare(old, results)


if __name__ == '__main__':
    main()
