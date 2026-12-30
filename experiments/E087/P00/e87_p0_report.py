"""Offline paired P0 screening report. Read the complete declared panel or fail."""
import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "experiments"))
from E087.locations import BODY, CURRENT, stage

# e87_follow_report imports ROOT to locate historical sibling directories.
ROOT = CURRENT / BODY
OUT = stage("P00")
LABELS = {'B2': 'B2 圆形车体', 'safe05': '避障 5 cm', 'safe10': '避障 10 cm',
          'intercept': '分工拦截', 'joint05': '避障 5 cm + 拦截'}
MATCH = ('case', 'case_seed', 'seed', 'layout', 'map_hash', 'checkpoint_sha256',
         'vehicle_order', 'radius', 'hz', 'buffer', 'requested_cycles')
BOOTSTRAPS = 50000
BOOT_SEED = 870103


def check(condition, message):
    if not condition:
        raise ValueError(message)


def matched_keys(manifest):
    keys = manifest['keys']
    arms = manifest['arms']
    check(len(arms) == 4 and set(arms) == set(LABELS) - {'B2'}, 'incomplete arm set')
    check(len(keys) == len(set(keys)) == 120, 'expected 120 distinct keys')
    seeds = defaultdict(set)
    for key in keys:
        seed, case = key.split('_', 1)
        check(Path(key).name == key and case.startswith('e87dev'), 'invalid key')
        seeds[case].add(seed)
    check(len(seeds) == 40 and all(s == {'771', '772', '773'} for s in seeds.values()),
          'expected each selected start paired over all three model seeds')
    return sorted(keys)


def metrics(run, arm, key):
    s, logs = run['summary'], run['logs']
    n, ev = s['cycles'], s['events']
    name = f'{arm}/{key}'
    check(f"{s['seed']}_{s['case']}" == key, f'wrong key in {name}')
    if arm == 'B2':
        check(s['protocol'] == 'B2-disc-0.30-v2', 'wrong B2 protocol')
    else:
        check(s['arm'] == arm and s['protocol'] == 'P0-screen-v1', f'wrong protocol or arm in {name}')
    check((s['radius'], s['hz'], s['requested_cycles']) == (.3, 100, 80), f'protocol mismatch {name}')
    check(1 <= n <= 80 and len(logs) == n and all(t['cycle'] == k for k, t in enumerate(logs)),
          f'cycle mismatch {name}')
    check(len(ev) <= 2 and (n == 80 or len(ev) == 2) and
          len({e['evader'] for e in ev}) == len(ev) and
          all(0 <= e['time'] <= n and .6 <= e['distance'] < 1 for e in ev) and
          (len(ev) < 2 or (ev[0]['time'] <= ev[1]['time'] and ev[1]['time'] >= n-1)),
          f'bad termination or capture {name}')
    check(s['link']['packets'] == 10*n and s['link']['bytes_sent'] == 710*n,
          f'B2 communication budget mismatch {name}')
    veto = Counter(v for t in logs for v in t['vetoed'])
    check(veto == Counter(s['vetoes']), f'veto mismatch {name}')
    pv = veto['P0'] + veto['P1']
    conflicts = [t['conflicts'][j] for t in logs for j in t['vetoed'] if j.startswith('P')]
    roles = Counter(t['local'][j].get('role', 'base') for t in logs for j in ('P0', 'P1'))
    check(not set(roles)-{'base', 'press', 'block'}, f'unknown role {name}')
    check(all(t['cycle'] >= ev[0]['time'] if ev else False
              for t in logs for j in ('P0', 'P1') if t['local'][j].get('role','base') != 'base'),
          f'role selected before capture {name}')
    first = ev[0]['time'] if ev else 80.
    win = len(ev) == 2
    second = ev[-1]['time'] if win else 80.
    early_miss = len(ev) == 1 and first <= 30
    # Diagnostic at the 1 Hz decision clock, not the full 10 Hz camera stream.
    visible_last20 = -1
    if early_miss:
        target = 1 - ev[0]['evader']
        visible_last20 = sum(any(target in t['local'][j]['camera'] for j in ('P0', 'P1'))
                             for t in logs[-20:])
    static = s['gaps']['static']
    pair = s['gaps']['pairs']
    check(len(static) == 4 and len(pair) == 6 and min(static.values()) >= 0 and min(pair.values()) >= 0
          and np.isclose(min(static.values()), s['min_static_gap'])
          and np.isclose(min(pair.values())+.6, s['min_centre_distance']), f'gap mismatch {name}')
    return dict(key=key, arm=arm, case=s['case'], seed=s['seed'], layout=s['layout'],
                case_seed=s['case_seed'], map_hash=s['map_hash'], cycles=n, captures=len(ev),
                double=int(win), first_s=first, double_s=second,
                after_first_s=second-first if ev else None, early_miss=int(early_miss),
                early_miss_visible_last20=visible_last20,
                vetoes=sum(veto.values()), p_vetoes=pv,
                static_veto=sum('static' in c for c in conflicts),
                car_veto=sum(any(k != 'static' for k in c) for c in conflicts),
                teammate_veto=sum(any(k.startswith('P') for k in c) for c in conflicts),
                evader_veto=sum(any(k.startswith('E') for k in c) for c in conflicts),
                press=roles['press'], block=roles['block'], block_case=int(roles['block']>0),
                veto_case=int(bool(veto)), p_veto_case=int(pv > 0),
                clean_double=int(win and not veto), p_clean_double=int(win and not pv),
                static_m=min(static.values()), p_static_m=min(static['P0'], static['P1']),
                center_m=s['min_centre_distance'], pair_gap_m=min(pair.values()),
                teammate_gap_m=pair['P0-P1'],
                p_pair_gap_m=min(v for k,v in pair.items() if 'P' in k))


def check_prefix(candidate, reference, events, paths, key):
    """Post-capture changes must not alter the common trajectory up to the first hit."""
    a, b = events[candidate][:1], events[reference][:1]
    name = f'{candidate} vs {reference}, {key}'
    check(len(a) == len(b) and (not a or all(a[0][i] == b[0][i]
          for i in ('time', 'evader', 'pursuer', 'sample'))), f'first capture mismatch {name}')
    stop = round((a[0]['time'] if a else 80.) * 100) + 1
    with np.load(paths[candidate], allow_pickle=False) as va, np.load(paths[reference], allow_pickle=False) as vb:
        x, y = va['history'][:stop], vb['history'][:stop]
    check(x.shape == y.shape == (stop, 4, 3, 2) and np.allclose(x, y, rtol=0., atol=1e-8),
          f'pre-capture trajectory mismatch {name}')


def read_panel(out, baseline):
    manifest = json.loads((out/'manifest.json').read_text())
    keys = matched_keys(manifest)
    rows = {arm: [] for arm in LABELS}
    for key in keys:
        paths, events = {}, {}
        for arm in rows:
            root = baseline/'episodes' if arm == 'B2' else out/'episodes'/arm
            run = json.loads((root/key/'run.json').read_text())
            s = run['summary']
            paths[arm] = root/key/'motion.npz'
            events[arm] = s['events']
            if arm == 'B2':
                ref = s
                check(s['checkpoint_sha256'] == manifest['models'][str(s['seed'])], f'wrong model for {key}')
            else:
                for field in MATCH:
                    check(s[field] == ref[field], f'{field} differs for {arm}/{key}')
            rows[arm].append(metrics(run, arm, key))
        check_prefix('intercept', 'B2', events, paths, key)
        check_prefix('joint05', 'safe05', events, paths, key)
    layouts = defaultdict(set)
    for row in rows['B2']:
        layouts[row['layout']].add(row['map_hash'])
    check(len(layouts) == 20 and all(len(m) == 1 for m in layouts.values()) and
          sorted(Counter(x['map_hash'] for x in rows['B2']).values()) == [6]*20,
          'expected 20 distinct maps with two starts and three seeds each')
    return rows


def aggregate(rows):
    def column(field):
        return np.array([x[field] for x in rows])
    cycles = int(column('cycles').sum())
    firsts = int((column('captures') > 0).sum())
    doubles = int(column('double').sum())
    fields = ('vetoes', 'p_vetoes', 'veto_case', 'p_veto_case', 'clean_double', 'p_clean_double',
              'early_miss', 'press', 'block', 'block_case', 'static_veto', 'car_veto',
              'teammate_veto', 'evader_veto')
    gaps = ('static_m', 'p_static_m', 'pair_gap_m', 'center_m', 'teammate_gap_m', 'p_pair_gap_m')
    return dict(n=len(rows), cycles=cycles, firsts=firsts, doubles=doubles, pct=100*doubles/len(rows),
                first_s=float(column('first_s').mean()), double_s=float(column('double_s').mean()),
                after_first_s=(float((column('double_s')-column('first_s')).sum()/firsts)
                               if firsts else None),
                first_only=firsts-doubles, early_miss_seen10=int((column('early_miss_visible_last20') >= 10).sum()),
                **{key: int(column(key).sum()) for key in fields},
                **{key+'_per100': float(100*column(key).sum()/cycles) for key in ('vetoes','p_vetoes')},
                **{'min_'+key: float(column(key).min()) for key in gaps},
                p_static_under_cm=int((column('p_static_m') < .01).sum()))


def paired(rows, ref, samples):
    """Within-case contrasts, grouped by map before paired cluster bootstrap."""
    check([x['key'] for x in rows] == [x['key'] for x in ref], 'unpaired rows')
    layouts = np.array([r['layout'] for r in ref])
    def delta(key):
        return np.array([r[key]-b[key] for r, b in zip(rows, ref)])
    def interval(key, scale=100.):
        diff = delta(key)*scale
        means = np.array([diff[layouts == m].mean() for m in np.unique(layouts)])
        bounds = np.percentile(means[samples].mean(axis=1), [2.5, 97.5])
        return dict(change=float(means.mean()), lo=float(bounds[0]), hi=float(bounds[1]))
    return dict(new_wins=int((delta('double') > 0).sum()), lost_wins=int((delta('double') < 0).sum()),
                win_pp=interval('double'), clean_pp=interval('clean_double'),
                p_clean_pp=interval('p_clean_double'), veto_pp=interval('veto_case'),
                p_veto_pp=interval('p_veto_case'), double_s=interval('double_s', 1.))


def report(data):
    a, d = data['arms'], data['paired']
    lines = [
        '# E87 P0 圆形车体开发集初筛',
        '',
        '每组 120 局，与冻结的 B2 圆形车体结果逐局配对。20 张开发地图各两个起点，各用三个模型种子。'
        '车体半径 0.30 米，中心距小于 1 米且无遮挡时判捕。未捕获的时间按 80 秒计。',
        '',
        '避障组增加静态净距并预测近距离车间冲突。拦截组在首捕后按本地信息分工。组合组使用 5 厘米避障和分工拦截。',
        '',
        '| 方法 | 双捕 | 双捕率 | 首捕均时 (s) | 双捕均时 (s) | 全程无否决双捕 | 追捕方无否决双捕 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k, r in a.items():
        lines.append(f"| {LABELS[k]} | {r['doubles']} | {r['pct']:.2f}% | {r['first_s']:.2f} | "
                     f"{r['double_s']:.2f} | {r['clean_double']} | {r['p_clean_double']} |")
    lines += ['', '## 相对同样本 B2 的变化', '',
              '括号内是按地图配对重采样 50,000 次的 95% 区间。成功率差按百分点计，时间差按秒计。'
              '新增与丢失指配对后双捕结果翻转的局数。',
              '', '| 方法 | 新增 / 丢失 | 双捕率差 | 全程无否决双捕率差 | 双捕时间差 |',
              '|---|---:|---:|---:|---:|']
    def ci(x):
        return f"{x['change']:+.2f} ({x['lo']:+.2f}, {x['hi']:+.2f})"
    for k, x in d.items():
        lines.append(f"| {LABELS[k]} | {x['new_wins']} / {x['lost_wins']} | {ci(x['win_pp'])} | "
                     f"{ci(x['clean_pp'])} | {ci(x['double_s'])} |")
    j = data['joint05_vs_safe05']
    lines += ['', f"在相同 5 厘米避障基础上再加入分工拦截，双捕率变化 {ci(j['win_pp'])} 个百分点，"
              f"双捕时间变化 {ci(j['double_s'])} 秒。"]
    lines += ['', '## 安全保护与间距', '',
              '有斜线的单元格依次列全部车辆 / 仅追捕车。单位周期按每 100 个团队决策周期被否决的动作数计算。'
              '最小净距包含起点，车间净距为中心距减 0.60 米。全局保护会使用真实状态。',
              '', '| 方法 | 否决局数 | 否决动作数 | 每百周期 | 最小静态净距 (mm) | 最小车间净距 (mm) |',
              '|---|---:|---:|---:|---:|']
    for k, r in a.items():
        lines.append(f"| {LABELS[k]} | {r['veto_case']} / {r['p_veto_case']} | "
                     f"{r['vetoes']} / {r['p_vetoes']} | {r['vetoes_per100']:.2f} / {r['p_vetoes_per100']:.2f} | "
                     f"{r['min_static_m']*1000:.3f} / {r['min_p_static_m']*1000:.3f} | "
                     f"{r['min_pair_gap_m']*1000:.3f} / {r['min_p_pair_gap_m']*1000:.3f} |")
    lines += ['', '仅统计追捕车被否决的动作。冲突类型可重叠。角色按每车每秒计一次，包含后续被否决的提议。',
              '', '| 方法 | 静态冲突 | 车间冲突 | 涉及队友 / 逃逸车 | 施压 / 拦截角色调用 | 启用拦截的局数 |',
              '|---|---:|---:|---:|---:|---:|']
    for k, r in a.items():
        lines.append(f"| {LABELS[k]} | {r['static_veto']} | {r['car_veto']} | "
                     f"{r['teammate_veto']} / {r['evader_veto']} | "
                     f"{r['press']} / {r['block']} | {r['block_case']} |")
    lines += ['', '## 首捕后诊断', '',
              '拦截组与 B2、组合组与 5 厘米避障组均已逐局核对至首捕帧的四车轨迹和首捕事件。'
              '首捕后耗时仅在完成首捕的局内平均，未双捕计至 80 秒。早捕未完成指 30 秒内首捕但未双捕。'
              '最后一列统计这些局中最后 20 次决策至少有 10 次任一追捕车相机看见剩余目标的局数。',
              '', '| 方法 | 至少首捕 | 仅首捕 | 首捕后均时 (s) | 早捕未完成 | 其中末段可见 ≥10 次 |',
              '|---|---:|---:|---:|---:|---:|']
    for k, r in a.items():
        t = '—' if r['after_first_s'] is None else f"{r['after_first_s']:.2f}"
        lines.append(f"| {LABELS[k]} | {r['firsts']} | {r['first_only']} | {t} | "
                     f"{r['early_miss']} | {r['early_miss_seen10']} |")
    lines += ['', '各组首捕后的样本和可用时间会变化，诊断指标仅供定位。开发集初筛未校正多重比较，'
              '不能据此推断独立测试集或实车表现。详见[配对记录](pairs.csv)和[汇总数据](summary.json)。']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, nargs='?', default=OUT)
    args = parser.parse_args()
    out = args.out
    if out == OUT:
        baseline = stage("B2/evaluation")
    else:
        baseline = out.parent / ('B2/evaluation' if out.name == 'P00' else 'B2_600_v2')
    rows = read_panel(out, baseline)
    samples = np.random.default_rng(BOOT_SEED).integers(0, 20, size=(BOOTSTRAPS, 20))
    data = dict(bootstrap_seed=BOOT_SEED, bootstrap_repeats=BOOTSTRAPS,
                arms={k: aggregate(r) for k, r in rows.items()},
                joint05_vs_safe05=paired(rows['joint05'], rows['safe05'], samples),
                paired={k: paired(r, rows['B2'], samples) for k, r in rows.items() if k != 'B2'})
    csv_data = io.StringIO()
    writer = csv.DictWriter(csv_data, fieldnames=rows['B2'][0].keys())
    writer.writeheader()
    for paired_rows in zip(*rows.values()):
        writer.writerows(paired_rows)
    for filename, contents in [('pairs.csv', csv_data.getvalue()),
                               ('summary.json', json.dumps(data, allow_nan=False, indent=2)+'\n'),
                               ('report.md', report(data))]:
        tmp = out/(filename+'.tmp')
        tmp.write_text(contents)
        tmp.replace(out/filename)
    print(out/'report.md')


if __name__ == '__main__':
    main()
