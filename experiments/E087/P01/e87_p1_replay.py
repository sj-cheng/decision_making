"""Render matched B2-common and adapted baselines with their original motion requests."""
import csv
import json
from pathlib import Path
import sys

_CRUISE = Path(__file__).resolve().parents[3] / "code" / "legacy_runs"
sys.path.insert(0, str(_CRUISE))

from e87_body_replay import load_run
from e87_p1_expand import BASE, OUT, PILOT, PROTOCOL, read

LABELS={'B2-common':'B2-common','Pierson-local-bounded':'Pierson 修正版',
        'DACOOP-A-local-bounded':'DACOOP-A 修正版'}


def main():
    rows={a:{} for a in LABELS}
    with (OUT/'pairs.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['arm'] in rows:
                rows[r['arm']][r['key']]=int(r['double'])
    b,p,d=rows.values()
    assert len(b)==160 and b.keys()==p.keys()==d.keys()
    # One example in each direction, selected in case-ID order.
    chosen=[next(k for k in sorted(b) if b[k] and not p[k] and not d[k]),
            next(k for k in sorted(b) if not b[k] and (p[k] or d[k]))]
    runs=[]
    for key in chosen:
        for arm,name in LABELS.items():
            folder=(BASE if arm=='B2-common' else OUT)/PROTOCOL/arm/key
            game=load_run(folder)
            game['name']=name
            game['requests']=[]
            for row in read(folder/'run.json')['logs']:
                current=[]
                for i in ['P0','P1']:
                    action=row['local'][i]
                    label={'policy':'首选动作','reserve':'延续制动','avoid':'局部改选'}[action['choice']]
                    if i in row['vetoed']:
                        label='全局否决'
                    current.append([action['requested'],label])
                game['requests'].append(current)
            assert len(game['requests'])==game['summary']['cycles']
            runs.append(game)
    template=(_CRUISE / 'e87_body_replay.html').read_text()
    def change(a,b):
        nonlocal template
        assert a in template
        template=template.replace(a,b)
    change('四车避让回放','外部基线对照')
    change('B2 圆形车体技术验证','2 对 2　·　5 Hz 通信　·　1 Hz 规划')
    change('全局否决次数','四车全局否决次数')
    change('x.toFixed(3)','x.toFixed(5)')
    change('<h2>全程最小间距','''<h2>本秒执行选择</h2>
<div class="line"><span>P0</span><b id="p0"></b></div>
<div class="line"><span>P1</span><b id="p1"></b></div>
<small>十字是追捕车原始请求的终点。只执行曲线的第一秒，随后重新规划。</small><hr>
<h2>全程最小间距''')
    change("poses.forEach((p,j)=>{", """run.requests[Math.min(s.cycles-1,Math.floor(i/s.hz))].forEach(([[x,y],mode],j)=>{
   $('p'+j).textContent=mode;
   const a=sx(x),b=sy(y);
   ctx.strokeStyle=colors[j+2];ctx.lineWidth=4;ctx.beginPath();
   ctx.moveTo(a-10,b);ctx.lineTo(a+10,b);ctx.moveTo(a,b-10);ctx.lineTo(a,b+10);ctx.stroke();
 });
 poses.forEach((p,j)=>{""")
    change("new Option(r.summary.case+'  /  '+r.summary.seed","new Option(r.summary.case+'  /  '+r.name")
    change("s.protocol+'　·　模型种子 '+s.seed+'　·　仅供核查车体与判捕逻辑。所选开发场景不用于估算胜率。'",
           "run.name+'　·　每个起点可切换三种方法。按编号各取第一个仅 B2 双捕、B2 未双捕而外部方法双捕的起点，仅供查看动作。'")
    change("/* RUNS */[]",json.dumps(runs,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))
    (OUT/'replay.html').write_text(template)


if __name__=='__main__':
    main()
