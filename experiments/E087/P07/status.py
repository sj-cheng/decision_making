"""Read a local E87 P07 run. This never starts a simulator or opens SSH."""
import argparse
import json
import time
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "experiments"))
from E087.locations import stage

ROOT = stage("P07")
LINES=dict(clearance='A 安全余量',peer='B 队友信息',feedback='C 连续决策',ppo='D 外部策略',communication='E 通信压力')


def status(folder):
    def read(path):
        return json.loads((folder/path).read_bytes())
    plan=read('meta/plan.json')
    p=read('meta/main-progress.json')
    now=time.time()
    print('E87 P07',folder.name,time.strftime('%F %T',time.localtime(p['time'])),
          p['state'],f"进度距今 {max(0,int(now-p['time']))} 秒")
    for key,title in LINES.items():
        names=[a for a,arm in plan['arms'].items() if arm['line']==key]
        done=sum(p['scores'][a].get('games',0) for a in names)
        live=sum(p['live_by_arm'].get(a,0) for a in names)
        total=sum(p['counts'][a] for a in names)
        print(f"{title}  {done:4d} / {total:4d}   执行中 {live:3d}")
    busy='等待采样' if p['busy'] is None else f"{100*p['busy']:.1f}%"
    print(f"主机已复核 {p['completed']} / {p['total']}  执行中 {p['live']}  CPU {busy}  "
          f"重试 {p['retries']}  失败 {len(p['errors'])}")
    mismatches=sum(x.get('replay_mismatch',0) for x in p['scores'].values())
    if mismatches:
        print('需复核的外部策略均值对局',mismatches)
    if (folder/'analysis/progress.json').is_file():
        r=read('analysis/progress.json')
        assert p['revision']==r['revision']
        print(f"TITAN 独立复核 {r['completed']} / {r['total']}  {r['state']}  连续失败 {r['failures']}  "
              f"更新距今 {max(0,int(now-r['time']))} 秒")
    if (folder/'models/V2_without_peer_features/771/done.json').is_file():
        model=read('models/V2_without_peer_features/771/done.json')
        print('B 组训练',model['status'],'最佳轮次',model['best_epoch'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='20261230_1048')
    status(ROOT/'runs'/parser.parse_args().run)
