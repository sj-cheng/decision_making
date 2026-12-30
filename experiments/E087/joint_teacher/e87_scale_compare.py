"""Pair all E87 student checkpoints with A0 and separate first-capture and closing effects."""
import csv
import io
import json
from collections import Counter
import numpy as np
from pathlib import Path
import sys

_CRUISE = Path(__file__).resolve().parents[3] / "code" / "legacy_runs"
sys.path.insert(0, str(_CRUISE))

from e87_follow_report import BODY, BOOTSTRAPS, BOOT_SEED, atomic, measure, paired, read, summarize

ROOT=BODY/'joint5000_v1'
BASE=BODY/'full_tune_v1'
ARMS=['A1','A2','A3','A4']


def table(folder,base):
    control=folder==BASE
    stage=0 if control else (15000 if folder.name.endswith('15000') else 50000)
    assert read(folder/('eval_progress.json' if control else 'progress.json'))['phase']=='complete'
    meta=read(folder/('eval_manifest.json' if control else 'manifest.json'))
    assert base['keys']==meta['keys'] and len(set(meta['keys']))==120
    rows={}
    for a in (['frozen'] if control else ARMS):
        result=[]
        for key in meta['keys']:
            seed,name=key.split('_',1)
            digest=base['models'][a][seed] if control else meta['models'][f'{a}_{seed}']
            folder_case=folder/'episodes'/a/key
            row=measure(folder_case,a,key,meta['protocol'],digest)
            log=read(folder_case/'run.json')
            s=log['summary']
            assert s['controller']=='safe05' and s['case']==name
            if not control:
                assert read(ROOT/f'step_{stage}'/'checkpoints.json')[f'{a}_{seed}']==digest
            ev=s['events']
            row['post_cycles']=0
            row['post_veto']=0
            row['post_visible']=0
            row['post_local_change']=0
            row['post_reserve']=0
            row['saw_late']=0
            row['early_first']=0
            row['p_veto_peer']=0
            row['p_veto_enemy']=0
            row['late_seen_count']=0
            for t in log['logs']:
                for j in t['vetoed']:
                    if j in ('P0','P1'):
                        conflicts=t['conflicts'][j]
                        row['p_veto_peer']+=int(any(k.startswith('P') for k in conflicts))
                        row['p_veto_enemy']+=int(any(k.startswith('E') for k in conflicts))
            if ev:
                post=[t for t in log['logs'] if t['cycle']>=ev[0]['time']]
                row['post_cycles']=len(post)
                row['post_veto']=sum(j.startswith('P') for t in post for j in t['vetoed'])
                choices=Counter(t['local'][j]['choice'] for t in post for j in ('P0','P1'))
                row['post_local_change']=2*len(post)-choices['policy']
                row['post_reserve']=choices['reserve']
                target=1-ev[0]['evader']
                visible=[any(target in t['local'][j]['camera'] for j in ('P0','P1')) for t in post]
                row['post_visible']=sum(visible)
                row['early_first']=int(ev[0]['time']<=30)
                if row['early_miss']:
                    count=sum(visible[-20:])
                    row['saw_late']=int(count>=10)
                    row['late_seen_count']=count
            row['only_first']=row['first']-row['double']
            row['fail_no_p_veto']=int(not row['double'] and not row['p_vetoes'])
            result.append(row)
        rows['A0' if control else a]=result
    return rows


def aggregate(group):
    stats=summarize(group)
    for field in ('only_first','fail_no_p_veto','post_veto','post_cycles','early_first',
                  'saw_late','p_veto_peer','p_veto_enemy','post_visible','post_local_change','post_reserve'):
        stats[field]=sum(r[field] for r in group)
    stats['closing_s']=stats['double_s']-stats['first_s']
    stats['seed_wins']=[sum(r['double'] for r in group if r['seed']==seed) for seed in (771,772,773)]
    return stats


def compare(x,y,samples):
    assert all((i['layout'],i['map_hash'],i['case_seed'])==(j['layout'],j['map_hash'],j['case_seed'])
               for i,j in zip(x,y,strict=True))
    d=paired(x,y,samples)
    losses=[i for i,j in zip(x,y) if not i['double'] and j['double']]
    d['lost_but_first']=sum(i['first'] for i in losses)
    d['lost_early']=sum(i['early_first'] for i in losses)
    d['lost_early_seen']=sum(i['saw_late'] for i in losses)
    d['lost_without_p_veto']=sum(i['fail_no_p_veto'] for i in losses)
    return d


def export_flips(path,tables):
    out=io.StringIO()
    writer=csv.writer(out)
    writer.writerow(['step','arm','key','layout','win_change','A0_first_s','A0_double_s',
                     'first_s','double_s','post_cycles','post_visible','post_local_change',
                     'post_reserve','post_veto','p_vetoes'])
    for step,arms in tables.items():
        for a,rows in arms.items():
            for r,b in zip(rows,tables[0]['A0'],strict=True):
                if r['double']!=b['double']:
                    writer.writerow([step,a,r['key'],r['layout'],r['double']-b['double'],
                                     b['first_s'],b['double_s'],r['first_s'],r['double_s'],
                                     r['post_cycles'],r['post_visible'],r['post_local_change'],
                                     r['post_reserve'],r['post_veto'],r['p_vetoes']])
    atomic(path/'flips.csv',out.getvalue())


def run():
    base=read(BASE/'eval_manifest.json')
    tables={0:table(BASE,base),15000:table(ROOT/'student_dev_15000',base)}
    final=read(ROOT/'student_dev/progress.json')['phase']=='complete'
    if final:
        tables[50000]=table(ROOT/'student_dev',base)
    for cells in tables.values():
        for group in cells.values():
            for r in group:
                r['seed']=int(r['key'].split('_')[0])
            assert sorted(Counter(r['map_hash'] for r in group).values())==[6]*20
    stats={step:{a:aggregate(g) for a,g in t.items()} for step,t in tables.items()}
    samples=np.random.default_rng(BOOT_SEED).integers(20,size=(BOOTSTRAPS,20))
    tests={}
    for step in (15000,50000):
        if step not in tables:
            continue
        for a in ARMS:
            tests[f'{a} {step} vs A0']=compare(tables[step][a],tables[0]['A0'],samples)
            if step==50000:
                tests[f'{a} 50000 vs 15000']=compare(tables[step][a],tables[15000][a],samples)
    path=ROOT/('comparison' if final else 'comparison_mid')
    path.mkdir(exist_ok=True)
    export_flips(path,tables)
    atomic(path/'summary.json',json.dumps(dict(arms=stats,contrasts=tests),indent=2,allow_nan=False))
    lines=['# E87 学生闭环对照','',
           '每组 40 个开发起点，三个模型种子，120 局。同一 A0 对照只计一次。A1 继续训练，A2 从零训练，'
           'A3 为成功局加权，A4 再加协作和目标净距损失。所有方法沿用同一套安全执行器。'
           '表中否决仅统计追捕车受到的全局保护干预，局部避障仍可能改写动作。','',
           '| 组别 | 每模型步数 | 双捕 | 双捕率 | 各种子双捕 771 / 772 / 773 | 至少首捕 | 仅首捕 | 无否决双捕 | 否决动作 | 每百周期否决 | 双捕均时 (秒) |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for step,arms in stats.items():
        for a,r in arms.items():
            seeds=' / '.join(map(str,r['seed_wins']))
            lines.append(f"| {a} | {step} | {r['double']} | {r['pct']:.2f}% | {seeds} | {r['first']} | {r['only_first']} | {r['p_clean_double']} | {r['p_vetoes']} | {r['p_veto_per100']:.2f} | {r['double_s']:.2f} |")
    lines+=['','## 逐局配对','',
            '新增和丢失按双捕结果翻转计数。差值按 20 张地图成对重采样 50,000 次给出 95% 区间。'
            '比例差单位为百分点，均时中未双捕计 80 秒。这是开发集探索性分析，未校正多重比较。','',
            '[与 A0 结果不同的逐局清单](flips.csv) 中，win_change 为 1 表示新增双捕，为 -1 表示丢失双捕。','',
            '| 比较 | 新增 / 丢失 | 丢失中已首捕 | 丢失中早捕 | 丢失中无追方否决 | 双捕率差 | 无否决双捕率差 | 双捕时间差 (秒) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    def ci(s):
        return f"{s['change']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]"
    for k,d in tests.items():
        lines.append(f"| {k} | {d['new_wins']} / {d['lost_wins']} | {d['lost_but_first']} | {d['lost_early']} | {d['lost_without_p_veto']} | {ci(d['win_pp'])} | {ci(d['p_clean_pp'])} | {ci(d['double_s'])} |")
    lines+=['','## 失败局与避障','',
            '早捕指在前 30 秒内完成首捕。末段可见指早捕后未双捕的局中，最后 20 个决策时刻至少有 10 次任一追捕车的相机看见剩余目标。'
            '这项统计不等于持续跟踪。不同策略经历不同状态，不能据此认定失败原因。一次动作可能有多种冲突。','',
            '| 组别 | 步数 | 早捕 | 早捕未双捕 | 其中末段可见 | 未双捕且无追方否决 | 首捕后否决 | 涉及队友 / 逃逸车 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for step,arms in stats.items():
        for a,r in arms.items():
            lines.append(f"| {a} | {step} | {r['early_first']} | {r['early_miss']} | {r['saw_late']} | {r['fail_no_p_veto']} | {r['post_veto']} | {r['p_veto_peer']} / {r['p_veto_enemy']} |")
    lines+=['','## 首捕与后续追击','',
            '首捕和双捕时间均在 80 秒封顶，分段均值以所有局为分母。未首捕的局计首捕 80 秒、后续 0 秒。'
            '首捕后按真实判捕时间划分。可见率按团队决策周期统计，至少一车看见剩余目标即算可见。'
            '局部改选按追捕车动作统计，包含局部过滤器退回制动预案的情况。全局否决另计。','',
            '| 组别 | 步数 | 首捕均时 (秒) | 后续均时 (秒) | 首捕后周期 | 剩余目标可见率 | 局部改选率 | 退回制动率 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for step,arms in stats.items():
        for a,r in arms.items():
            n=r['post_cycles']
            lines.append(f"| {a} | {step} | {r['first_s']:.2f} | {r['closing_s']:.2f} | {n} | "
                         f"{100*r['post_visible']/n:.2f}% | {50*r['post_local_change']/n:.2f}% | "
                         f"{50*r['post_reserve']/n:.2f}% |")
    atomic(path/'report.md','\n'.join(lines)+'\n')
    print(path/'report.md')


if __name__=='__main__':
    run()
