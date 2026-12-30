"""Read completed paired panels and audit aggregates, then publish a comparison in Chinese."""
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "experiments"))
from E087.locations import stage

OUT=stage("P01") / 'search_expand_v1'
BASE=OUT.parent/'P1'


def load(p):
    return json.loads(p.read_text())


def main():
    state=load(OUT/'progress.json')
    assert state['phase']=='complete' and state['total']==state['completed']==320 and not state['failed']
    raw=load(BASE/'diagnostics/summary.json')
    audit=load(OUT/'diagnostics/summary.json')
    assert raw['matched']==200 and audit['episodes']==400
    allrows=load(OUT/'combined/summary.json')
    new=load(OUT/'summary.json')
    counts=defaultdict(Counter)
    with (OUT/'combined/pairs.csv').open() as f:
        for row in csv.DictReader(f):
            counts[row['arm']].update({k:int(row[k]) for k in ['veto_case','clean_double','p_veto_case','p_clean_double','double','cycles']})
    assert len(counts)==5
    for a,r in allrows['arms'].items():
        for k,v in counts[a].items():
            if k!='veto_case':
                assert v==r[k]
        assert r['n']==200 and new['arms'][a]['n']==160
    front=['# E87 外部方法在圆盘场景下的适配对照','',
        '[三种方法同起点回放](replay.html) · [200 起点完整结果](combined/report.md) · [剔除初筛后的 160 起点](report.md) · [逐局记录](combined/pairs.csv) · [全局干预来源](interventions.md)','',
        '## 实际比较的任务','',
        '20 张开发图，每图 10 个起点。四辆车均为 0.30 米圆盘，车心距严格小于 1 米且无遮挡判捕。执行完整制动，被捕车停车后继续占位。对手为同一 HMCTS32。80 秒内双捕计为成功。10 Hz 感知、5 Hz 通信、1 Hz 决策、100 Hz 轨迹核验。','',
        '每辆车独立接收本车状态、局部激光、匿名车辆检测、相机目标轨迹、已送达的队友状态及捕获标记。决策层不读全图。所有组共用局部避让、制动及使用真值的仿真器全局保护。追捕算法全程保持不变，已捕获目标移出候选集。','',
        '- B2-common 固定原 A4 种子 771，去掉自有备用菜单，和外部方法共用通用的减步、绕行、停车方案。完整 B2 的 600 局不能直接填入本表。外部方法每起点只计一次。','- Pierson 将 Voronoi 邻接与公共边中点法接入本地目标估计，使用 1.25 秒内的跟踪，障碍由局部执行器处理。','- DACOOP-A 使用作者 4000.pt，单队友输入、第二邻居槽屏蔽，长度按车体半径换算。选最近的有效目标，目标有效期为 0.1 秒。使用已发布权重进行迁移，未在本场景重训。','- 两个外部方法的速度指令都转换为两秒 MINCO 请求，执行第一秒。初版无有效目标时按最长激光射线搜索。修正版将射线截到规划域，并列时优先靠近当前航向。追击规则未改变。','',
        '## 全部 200 起点','',
        '| 方案 | 至少首捕 | 双捕 | 双捕率 | 追方无否决双捕 | 追方被否决局数 | 四车任一被否决局数 | 追方每百团队周期否决 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    diag=['','## 执行层是否保留原始动作','',
          '逐局重建传感和消息，复算两种外部方法的原始请求并逐动作比对。各项占全部追捕车决策的比例。局部拒绝统计只计首个原因。越界表示请求及其制动段超出规划域。无目标指观测超过该方法的有效期或缺失。','',
          '| 方案 | 原样执行 | 越界 | 动力学或制动 | 静态障碍 | 车间冲突 | 首选被全局否决 | 无目标搜索 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    labels={'B2-common':'B2-common','Pierson-local':'Pierson 初版','Pierson-local-bounded':'Pierson 修正版',
            'DACOOP-A-local':'DACOOP-A 初版','DACOOP-A-local-bounded':'DACOOP-A 修正版'}
    for a,label in labels.items():
        r=allrows['arms'][a]
        front.append(f"| {label} | {r['first']} | {r['double']} | {r['pct']:.2f}% | {r['p_clean_double']} | {r['p_veto_case']} | {counts[a]['veto_case']} | {r['p_veto_per100']:.2f} |")
        group=a.removesuffix('-bounded')
        x=(audit if a!=group else raw)['arms'][group]
        assert x['actions']==2*r['cycles'] and x['direct']==r['direct']
        cols=['direct','boundary','dynamics','static','vehicles','veto']
        assert sum(x.get(k,0) for k in cols)==x['actions']
        cells=[f"{100*x.get(k,0)/x['actions']:.2f}%" for k in cols+['search']]
        if group=='B2-common':
            cells[-1]='—'
        diag.append('| '+label+' | '+' | '.join(cells)+' |')
    front+=['','每局中只要任一追捕车被仿真器否决过一次，便不计入追方无否决双捕。局部改选仍然允许。否决是仿真器改用已验证的制动预案，不能作为实际碰撞数。','',
            '## 修正是否有效','',
            '初筛 40 个起点参与过设计。下表在其余 160 个起点按地图配对重采样，区间为 95% 区间，未校正多重比较。全部起点均属于开发集。','']
    for a in ('Pierson-local','DACOOP-A-local'):
        after=a+'-bounded'
        x=new['arms'][a]
        y=new['arms'][after]
        ci=new['paired'][after+' vs '+a]['win_pp']
        front.append(f"- {a} 首选原样执行率由 {x['direct_pct']:.2f}% 到 {y['direct_pct']:.2f}%，双捕 {x['double']}/160 到 {y['double']}/160，相差 {ci['change']:+.2f} 个百分点 [{ci['lo']:+.2f}, {ci['hi']:+.2f}]。")
    native=load(OUT/'checks/native.json')
    check=load(OUT/'checks/components.json')
    assert len(native)==20 and sum(r['disagreements'] for r in native)==0 and check['single_peer_states']==480 and check['voronoi_pairs']==1000
    end=['','## 实现核验与适用范围','',
        f"独立核查了 1,000 对 Voronoi 点的邻接与公共边中点，含 {check['voronoi_edges']} 条公共边。DACOOP-A 的 480 个单邻居状态覆盖所有 24 个动作，输入编码、方向与作者实现一致。作者原环境 3 追 1、10 Hz 的 20 局小测试中，抽查 {sum(i['n'] for i in native):,} 次网络选动作，一致率 100%。[原环境记录](checks/native.json)仅用于核验代码，未混入上面的 2 对 2 表格。[组件记录](checks/components.json)。",'',
        '本轮衡量特定迁移配置在统一执行器下的性能。两种外部方法需要额外的无目标搜索，且观测记忆、原生频率、训练任务和动作空间与 B2 存在差别。不能推断原论文的性能上限，尚不能据此声称 SOTA。R-MAPPO、NTE 和 PSTO 缺少本场景训练完成的策略，不计入排名。','',
        '## 全程共享的安全规划','',
        '完整 B2 的 68,856 次单车决策中，备用菜单改选占 10,349 次，其中 289 次被否决，涉及静态障碍的有 207 次。首选动作的否决率为 0.52%，备用菜单改选为 2.79%。由于备用动作通常用于困难局面，不能从该比例判断删除菜单能否改善性能。','',
        '建议在首选和备用候选排序前使用同一套圆盘净距与刹停可行性检查，全程按可见邻车和已知活动目标集合计算，避免按已捕获数量切换规划器。用追方无否决双捕率、总双捕率、每百周期否决及停车比例共同判断。原仿真保护继续作为独立检查。现有 2 对 2 接口含固定槽位，5 对 5 还需扩展接口、网络和仿真并单独验证。']
    (OUT/'comparison.md').write_text('\n'.join(front+diag+end)+'\n')


if __name__=='__main__':
    main()
