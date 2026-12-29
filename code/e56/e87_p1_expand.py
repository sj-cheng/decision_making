"""Complete the existing 40-start bounded-search screen on 160 other matched starts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
from pathlib import Path
import time
from unittest.mock import patch

import torch

import e87_p1_search as search
from e87_follow import ROOT, SRC, PROTOCOL, b2, sim, sha, read
from e87_follow_report import measure, report

OUT = ROOT/'search_expand_v1'
BASE = ROOT/'P1'
PILOT = ROOT/'search'


def run(workers):
    primary = read(BASE/'manifest.json')
    pilot = read(PILOT/'manifest.json')
    for root,total in [(BASE,600),(PILOT,80)]:
        p=read(root/"progress.json")
        assert p["completed"]==p["total"]==total and not p["failed"]
    assert sha(BASE/'manifest.json') == pilot['control']
    assert all(sha(SRC/name)==digest for name,digest in pilot['hashes'].items())
    assert all(sha(Path(c['path']))==primary['worlds'][c['case']] for c in sim.development_cases())
    for arm in search.BASES:
        assert search.build(arm).weights==primary['weights'][arm]
    assert [search.build(a).name for a in search.BASES]==pilot['arms']
    order = primary['keys']
    screen = set(pilot['keys'])
    keys = [k for k in order if k not in screen]
    assert len(set(order))==200 and len(keys)==160 and len(screen)==40
    manifest = dict(added=keys, pilot=sha(PILOT/'manifest.json'), runner=sha(Path(__file__)))
    if (OUT/'manifest.json').exists():
        assert read(OUT/'manifest.json')==manifest
    else:
        b2.write(OUT/'manifest.json',manifest)
    # Redirect only new cases. The old search script and pilot outputs stay frozen.
    search.OUT = OUT
    done = Counter()
    def status(phase,failed=None):
        b2.write(OUT/'progress.json',dict(phase=phase,workers=workers,total=2*len(keys),
                 time=time.time(),completed=sum(done.values()),per_arm=done,failed=failed or []))
    status('evaluating')
    with patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        jobs={pool.submit(search.evaluate,arm,key):(arm,key) for key in keys for arm in search.BASES}
        for f in as_completed(jobs):
            try:
                done[f.result()]+=1
            except Exception:
                status('failed',[jobs[f]])
                raise
            status('evaluating')
    status('pairing')
    rows={}
    contrasts=[]
    for arm in ('B2-common',*search.BASES):
        digest=primary['models']['771'] if arm=='B2-common' else primary['weights'][arm]
        rows[arm]=[measure(BASE/PROTOCOL/arm/k,arm,k,PROTOCOL,digest) for k in order]
        if arm=='B2-common':
            continue
        m=search.build(arm)
        rows[m.name]=[]
        for k in order:
            folder=(PILOT if k in screen else OUT)/PROTOCOL/m.name/k
            s=read(folder/'run.json')['summary']
            assert s['revision']==m.revision and s['interface_sha256']==sha(SRC/'e87_p1/evaluation.py')
            rows[m.name].append(measure(folder,m.name,k,PROTOCOL,digest))
        contrasts.extend([(m.name,arm),('B2-common',m.name)])
    note=('每个起点每种方法一次。B2-common 使用 771，Pierson 为固定算法，DACOOP-A 用作者单一权重。'
          '统一 5 Hz 通信、1 Hz 决策和圆盘执行层，去掉 B2 私有备用菜单。'
          'bounded 仅把无目标搜索射线截到规划域，并按航向打破并列。'
          '均为本地适配版本，开发图上验证，不能直接推断论文原任务表现。')
    subset={a:[r for r in data if r['key'] not in screen] for a,data in rows.items()}
    report(OUT,'外部基线新增 160 起点',subset,contrasts,'剔除之前的 40 个初筛起点。'+note,160)
    report(OUT/'combined','外部基线全部 200 起点',rows,contrasts,'含初筛 40 个起点。'+note,200)
    status('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=48)
    n=parser.parse_args().workers
    assert n>0
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(n)
