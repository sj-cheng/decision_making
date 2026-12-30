"""Paired reports for E87 followup. Only compare fully matched panels."""
import argparse
from collections import Counter
import csv
import json

import numpy as np
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E087/P00"))

from e87_p0_report import ROOT as BODY, BOOTSTRAPS, BOOT_SEED, check, paired
from e87_p1.evaluation import PROTOCOL

ROOT = BODY/'followup_v1'
OLD = BODY/'P0_screen_v1'
BASE = BODY/'B2_600_v2'
CARS = ('P0','P1')


def read(path):
    return json.loads(path.read_text())


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(value)
    tmp.replace(path)


def measure(path,arm,key,protocol,digest):
    run = read(path/'run.json')
    s,log = run['summary'],run['logs']
    n,ev = s['cycles'],s['events']
    check((path/'motion.npz').stat().st_size and s['protocol']==protocol and
          s.get('arm','B2')==arm and f"{s['seed']}_{s['case']}"==key and
          s['checkpoint_sha256']==digest, f'inconsistent identity {path}')
    check(len(log)==n and (n==80 or len(ev)==2) and 1<=n<=80 and
          (s['radius'],s['hz'],s['requested_cycles'])==(.30,100,80) and
          s['link']['bytes_sent']==710*n and s['link']['packets']==10*n and
          min(s['gaps']['static'].values())>=s['buffer'] and
          min(s['gaps']['pairs'].values())>=s['buffer'],f'bad episode {path}')
    veto=Counter(j for t in log for j in t['vetoed'])
    check(veto==Counter(s['vetoes']), f'inconsistent veto count {path}')
    pv=sum(veto[j] for j in CARS)
    win=len(ev)==2
    first=ev[0]['time'] if ev else 80.
    moves=[(t['local'][j],j in t['vetoed']) for t in log for j in CARS]
    conflicts=[t['conflicts'][j] for t in log for j in t['vetoed'] if j in CARS]
    row=dict(key=key,arm=arm,layout=s['layout'],map_hash=s['map_hash'],case_seed=s['case_seed'],
             cycles=n,first=int(bool(ev)),first_s=first,double=int(win),
             double_s=ev[1]['time'] if win else 80.,early_miss=int(len(ev)==1 and first<=30),
             clean_double=int(win and not veto),p_clean_double=int(win and not pv),
             veto_case=int(bool(veto)),p_veto_case=int(bool(pv)),p_vetoes=pv,
             static_veto=sum('static' in c for c in conflicts),
             vehicle_veto=sum(any(i!='static' for i in c) for c in conflicts),
             direct=sum(x['choice']=='policy' and not v for x,v in moves),
             alternative=sum(x['choice']!='policy' for x,v in moves),
             stop=sum(x['choice']=='reserve' or v for x,v in moves),
             block=sum(x.get('role')=='block' for x,v in moves),
             block_executed=sum(x.get('role')=='block' and not v for x,v in moves),
             attempted=sum('refine_candidates' in x for x,v in moves),
             p_static_gap=min(s['gaps']['static'][i] for i in CARS),
             p_car_gap=min(g for k,g in s['gaps']['pairs'].items() if 'P' in k))
    if protocol==PROTOCOL:
        row.update(short=sum(x['duration']<2.-1e-8 for x,v in moves),
                   through=sum(x['through'] for x,v in moves),
                   camera=sum(bool(x['camera']) for x,v in moves),
                   policy_ms=sum(x['policy_ms'] for x,v in moves))
    return row


def summarize(rows):
    keys=['cycles','first','double','early_miss','clean_double','p_clean_double',
          'p_veto_case','p_vetoes','static_veto','vehicle_veto','direct','alternative',
          'stop','block','block_executed','attempted','short','through','camera','policy_ms']
    sums={k:sum(r[k] for r in rows) for k in keys if k in rows[0]}
    sums.update(n=len(rows),pct=100*sums['double']/len(rows),
                direct_pct=50*sums['direct']/sums['cycles'],
                stop_pct=50*sums['stop']/sums['cycles'],
                p_veto_per100=100*sums['p_vetoes']/sums['cycles'],
                first_s=sum(r['first_s'] for r in rows)/len(rows),
                double_s=sum(r['double_s'] for r in rows)/len(rows),
                p_static_gap=min(r['p_static_gap'] for r in rows),
                p_car_gap=min(r['p_car_gap'] for r in rows))
    return sums


def report(directory,name,arms,comparisons,description,expected):
    reference=next(iter(arms.values()))
    check(len(reference)==expected==len({r['key'] for r in reference}), 'missing keys')
    check(len({r['layout'] for r in reference})==20 and
          sorted(Counter(r['map_hash'] for r in reference).values())==[expected//20]*20,
          'need twenty equally weighted maps')
    for rows in arms.values():
        for a,b in zip(rows,reference,strict=True):
            check(all(a[k]==b[k] for k in ('key','layout','map_hash','case_seed')), 'pair mismatch')
    samples=np.random.default_rng(BOOT_SEED).integers(20,size=(BOOTSTRAPS,20))
    stats={arm:summarize(rows) for arm,rows in arms.items()}
    delta={f'{a} vs {b}':paired(arms[a],arms[b],samples) for a,b in comparisons}
    lines=['# E87 '+name,'',description,'',
           '每车半径 0.30 米。捕获要求中心距小于 1 米且无遮挡。时间按未成功计 80 秒。'
           '表中无否决仅统计追捕方，实际执行仍有全局保护。首选执行指局部过滤选择 policy 且未被全局否决。'
           '停车指退回上次制动预案，包括局部无可行解与全局否决。','',
           '| 组别 | 至少首捕 | 双捕 | 双捕率 | 双捕均时 (秒) | 无否决双捕 | 否决局数 | 每百周期否决 | 静态 / 车间否决 | 首选执行 | 停车 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in stats.items():
        lines.append(f"| {arm} | {r['first']} | {r['double']}/{r['n']} | {r['pct']:.2f}% | "
                     f"{r['double_s']:.2f} | {r['p_clean_double']} | {r['p_veto_case']} | "
                     f"{r['p_veto_per100']:.2f} | {r['static_veto']} / {r['vehicle_veto']} | "
                     f"{r['direct_pct']:.2f}% | {r['stop_pct']:.2f}% |")
    lines+=['','按地图成对重采样 50,000 次给出 95% 区间。比例差单位为百分点。'
            '每百周期按团队决策时钟计，静态和车间冲突可重叠。开发集结果未校正多重比较。','',
            '| 配对差 | 新增 / 丢失双捕 | 双捕率 | 无否决双捕率 | 双捕时间 (秒) |',
            '|---|---:|---:|---:|---:|']
    def ci(stat):
        return f"{stat['change']:+.2f} [{stat['lo']:+.2f}, {stat['hi']:+.2f}]"
    for label,r in delta.items():
        lines.append(f"| {label} | {r['new_wins']} / {r['lost_wins']} | {ci(r['win_pp'])} | "
                     f"{ci(r['p_clean_pp'])} | {ci(r['double_s'])} |")
    if 'short' in stats[next(iter(stats))]:
        lines+=['','## 接口诊断','','| 方法 | 请求短于 2 秒 | 穿越式请求 | 决策时相机可见 |',
                '|---|---:|---:|---:|']
        for arm,r in stats.items():
            lines.append('| '+arm+' | '+' | '.join(f"{50*r[k]/r['cycles']:.2f}%" for k in
                         ('short','through','camera'))+' |')
        lines+=['','相机可见率按车、按秒统计，不能推算控制器实际调用网络的频率。'
                '双方共用物理约束和保护层，但高层动作空间及目标记忆时长存在差异。'
                '外部策略保留或增加的搜索、速度到曲线的转换都会影响表现。']
    if 'refine05' in stats:
        r=stats['refine05']
        lines+=['',f"按车每秒统计，拦截重排尝试 {r['attempted']} 次，"
                f"局部通过 {r['block']} 次，最终执行 {r['block_executed']} 次。"]
    directory.mkdir(exist_ok=True,parents=True)
    with (directory/'pairs.tmp').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=reference[0])
        writer.writeheader()
        for rows in arms.values():
            writer.writerows(rows)
    (directory/'pairs.tmp').replace(directory/'pairs.csv')
    atomic(directory/'summary.json',json.dumps(dict(arms=stats,paired=delta),indent=2,allow_nan=False))
    atomic(directory/'report.md','\n'.join(lines)+'\n')
    print(directory/'report.md')


def main(batch):
    out=ROOT/batch
    m=read(out/'manifest.json')
    status=read(out/'progress.json')
    if batch=='pilot':
        check(status['phase']=='complete' and status['completed']==130 and not status['failed'],
              'incomplete pilot')
        fit=read(out/'fit.json')
        rows={'safe05':[measure(OLD/'episodes/safe05'/k,'safe05',k,'P0-screen-v1',m['base'])
                        for k in m['keys']]}
        for arm in ('point','disc'):
            rows[arm]=[measure(out/'episodes'/arm/k,arm,k,m['protocol'],fit[arm]['sha256'])
                       for k in m['keys']]
        report(out,'P0 输出层微调对照',rows,[('disc','safe05'),('disc','point'),('point','safe05')],
               f"从 25 张训练图各取两个起点，两组均使用 {fit['disc']['games']} 对轨迹，"
               "只更新 A4 最后的线性层 200 步，回归四秒后位移。point 用原点车教师，"
               "disc 用圆车体和可行拦截产生的轨迹。另列未微调的 safe05。"
               "三组都用相同的 safe05 执行器，评测时无额外拦截。"
               "只测种子 771 的 40 个开发起点。教师策略和轨迹分布一同改变，"
               "无法单独识别半径的因果作用，也不能外推到全网络重训。",40)
        return
    check(not status['failed'] and status['completed']==status['total']==len(m['keys'])*len(m['arms']),
          'incomplete panel')
    def get(arm,keys,folder):
        rows=[]
        for key in keys:
            digest=m['models'][key.split('_')[0]]
            if batch=='P1':
                protocol=PROTOCOL
                if arm!='B2-common':
                    digest=m['weights'][arm]
            else:
                protocol='B2-disc-0.30-v2' if arm=='B2' else 'P0-screen-v1'
            rows.append(measure(folder/key,arm,key,protocol,digest))
        return rows
    keys=m['keys']
    if batch=='P1':
        arms={a:get(a,keys,out/PROTOCOL/a) for a in m['arms']}
        report(out,'P1 局部迁移初测',arms,[('B2-common',a) for a in arms if a!='B2-common'],
               '每种方法只计 200 个不同起点各一次。B2 使用种子 771，DACOOP-A 使用作者单份发布权重，'
               'Pierson 为确定性方法。去掉 B2 私有备用菜单。两种外部方法均为本场景适配版，'
               '不能据此推断原任务的表现或 SOTA。',200)
    elif batch=='P0':
        arms={'B2':get('B2',keys,BASE/'episodes'),
              'intercept':get('intercept',keys,out/'episodes/intercept')}
        comparisons=[('intercept','B2')]
        report(out,'P0 分工拦截扩样',arms,comparisons,
               '仅含未参与首轮筛选的 480 局。每图 8 个新起点，每起点 3 个模型种子。'
               '逐局核验到首捕帧的轨迹。地图与初筛相同。',480)
        old=read(OLD/'manifest.json')['keys']
        check(not set(old)&set(keys),'screen overlap')
        for a in arms:
            folder=BASE/'episodes' if a=='B2' else OLD/'episodes'/a
            arms[a]+=get(a,old,folder)
        report(out/'combined','P0 分工拦截全开发集',arms,comparisons,
               '合并已参与筛选的 120 局和新增 480 局。主要分析请查看上级目录的新增样本。',600)
    else:
        arms={a:get(a,keys,OLD/'episodes'/a) for a in ('safe05','joint05')}
        arms['refine05']=get('refine05',keys,out/'episodes/refine05')
        report(out,'P0 可行拦截初筛',arms,[('refine05','safe05'),('refine05','joint05')],
               '在初筛 120 局上只对首捕后的拦截车重排已有候选。'
               '局部制动检查通过且下一秒比原动作更接近拦截点超过 5 厘米才切换。'
               '复用 safe05 和 joint05 已审计数据。refine05 的首选执行率将主动切换计为改选。',120)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('batch',choices=['P0','P1','refine','pilot'])
    main(ap.parse_args().batch)
