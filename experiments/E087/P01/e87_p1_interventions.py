"""Attribute logged interventions by motion source. No policy calls or new simulations."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import json

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "experiments"))
from E087.locations import stage

OUT = stage("P01")/'search_expand_v1'
P = ('P0','P1')


def read(p):
    return json.loads(p.read_text())


def episode(path):
    run=read(path/'run.json')
    s=run['summary']
    assert path.name==f"{s['seed']}_{s['case']}" and s['radius']==.3
    assert len(run['logs'])==s['cycles'] and (s['cycles']==80 or len(s['events'])==2)
    counts=defaultdict(Counter)
    for row in run['logs']:
        for agent in P:
            source=row['local'][agent]['choice']
            x=counts[source]
            x['decisions']+=1
            if agent in row['vetoed']:
                reasons=row['conflicts'][agent]
                x['veto']+=1
                x['static']+=int('static' in reasons)
                x['peer']+=int(any(a in reasons for a in P))
                x['evader']+=int(any(a in reasons for a in ['E0','E1']))
    total=sum(counts.values(),Counter())
    assert total['decisions']==2*s['cycles']
    assert total['veto']==sum(s['vetoes'].get(i,0) for i in P)
    win=int(len(s['events'])==2)
    return path.name,counts,dict(case_seed=s['case_seed'],map_hash=s['map_hash'],weight=s['checkpoint_sha256'],
            win=win,clean=int(win and total['veto']==0),veto=int(total['veto']>0),veto_all=int(bool(s['vetoes'])))


def main():
    primary=stage("P01")/'P1'
    cases=read(primary/'manifest.json')['keys']
    rooms={'B2':stage("B2/evaluation")/'episodes','B3':stage("rebuild")/'evaluation/oldA4_B3',
           'R4':stage("rebuild")/'evaluation/R4_B2','safe05':stage("P00")/'episodes/safe05',
           'common':primary/'P1-local-disc-common-v1/B2-common'}
    pilot=read(stage("P00")/'manifest.json')['keys']
    summaries={}
    table={}
    for name,folder in rooms.items():
        with ThreadPoolExecutor(4) as pool:
            data={k:(c,s) for k,c,s in pool.map(episode,sorted(folder.glob('*_*')))}
        assert len(data)=={'safe05':120,'common':200}.get(name,600)
        table[name]=data
    select={'B2全量':('B2',list(table['B2'])),'B3全量':('B3',list(table['B2'])),
            'R4全量':('R4',list(table['B2'])),'B2同种子':('B2',cases),'B2-common':('common',cases),
            'B2初筛':('B2',pilot),'safe05初筛':('safe05',pilot)}
    headings=['# E87 全局干预与本地动作来源','',
        '除四车合计列外，否决统计只涉及追捕方。每个决策周期两辆车各计一次。全局安全检查由仿真器保留，计数针对选定的本地动作。动作来源按最终送入保护层的方案归类。无追捕方否决双捕要求整局没有否决过追捕车动作。',
        '', '| 组别 | 局数 | 双捕 | 无追捕方否决双捕 | 追捕方被否决局数 | 四车任一被否决局数 | 追捕方每百团队周期否决 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    lines=['','## 动作统计','',
        '| 组别 | 动作来源 | 单车决策数 | 占比 | 被否决 | 该类被否决率 | 静态 | 队友 | 逃逸车 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,(tag,keys) in select.items():
        sums=defaultdict(Counter)
        results=Counter()
        for k in keys:
            counts,s=table[tag][k]
            assert all(s[f]==table['B2'][k][1][f] for f in ('case_seed','map_hash'))
            if tag!='R4':
                assert s['weight']==table['B2'][k][1]['weight']
            for a,x in counts.items():
                sums[a].update(x)
            results.update({f:s[f] for f in ['win','clean','veto','veto_all']})
        total=sum(sums.values(),Counter())
        summaries[label]=dict(n=len(keys),counts=results,actions=sums)
        n=total['decisions']
        headings.append(f"| {label} | {len(keys)} | {results['win']} | {results['clean']} | {results['veto']} | {results['veto_all']} | {total['veto']*200/n:.2f} |")
        for a,x in sorted(sums.items(),key=lambda z:-z[1]['decisions']):
            desc={'policy':'首选','search':'候选菜单改选','avoid':'通用绕行','reserve':'延续制动','tangent':'沿障碍切向'}[a]
            m=x['decisions']
            lines.append(f"| {label} | {desc} | {m} | {100*m/n:.2f}% | {x['veto']} | {100*x['veto']/m:.2f}% | {x['static']} | {x['peer']} | {x['evader']} |")
    foot=['','静态、队友、逃逸车三类冲突可能重叠。制动预案无需再次提议，不能和普通动作比较被否决率。备用动作通常出现在首选已不可行的局面，表中差别不能解释为因果效应。','',
          '全量每种 600 局。同种子比较只取 771 的 200 个起点。B2-common 取消专有备选菜单，统一将请求端点作为绕行参考。它与完整 B2 的差异不能全归因于菜单。safe05 在 120 局初筛中全程使用同一套局部安全逻辑，包含点云连边、静态余量、邻车预测和切向备选。没有启用首捕后切换算法。']
    (OUT/'interventions.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2))
    (OUT/'interventions.md').write_text('\n'.join(headings+lines+foot)+'\n')
    print('\n'.join(headings+lines[:9]))


if __name__=='__main__':
    main()
