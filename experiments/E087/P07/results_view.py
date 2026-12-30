"""Write a stand-alone browser view using the audited P07 CSV files."""
import json
import pandas as pd
from inspect_results import OUT

template="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>E87 · P07 开发集复盘</title>
<style>
body{background:#f5f6f3;color:#17313b;font:15px/1.65 system-ui,sans-serif;margin:0;font-variant-numeric:tabular-nums}
main{max-width:1050px;margin:auto;padding:30px 4vw}section{background:white;padding:20px 3%;border-radius:14px;border:1px solid #dfe6e4;margin:20px 0}
h1{font-size:clamp(22px,3vw,32px);line-height:1.4;margin:8px 0}h2{font-size:19px;margin:0 0 6px}
b{color:#086854} small,footer{color:#536870}small{font-size:13px}p{margin:6px 0}button,select{font:inherit;color:inherit;background:#fff;border:1px solid #bbccc8;padding:4px 8px;border-radius:7px;margin:3px;cursor:pointer}
fieldset{border:none;padding:6px 0;margin:4px 0}button[aria-pressed=true]{background:#14483f;color:#fff;border-color:#14483f}
.grid{display:grid;grid-template-columns:135px repeat(3,1fr);gap:4px 8px;align-items:center;margin:12px 0}
.bar{height:30px;line-height:30px;background:#f4f6f7;color:#192c38;position:relative;text-align:right;padding-right:8px;border-radius:4px;overflow:hidden;font-weight:600}
.bar i{position:absolute;inset:0 auto 0 0;background:#b3e1d6}.bar span{position:relative}.bar.r i{background:#dbe3ed}.bar.l i{background:#ffd5b6}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{padding:6px 8px;text-align:right;border-bottom:1px solid #e5e9e7;font-weight:400}th{font-size:13px;color:#536870}td:first-child,th:first-child{text-align:left}tr.sel{background:#e3f4ed}td.win{font-weight:700;color:#086854}
@media(max-width:620px){main{padding:18px 2.5vw}.grid{grid-template-columns:95px repeat(3,1fr);gap:4px;font-size:12px}.bar{padding-right:3px}section{padding:14px 3%}select,button{font-size:13px}h2{font-size:17px}}
</style></head>
<body><main>
<b>E87　/　P07　·　开发集　/　种子 771</b>
<h1>安全余量、消息延迟与双车协同</h1>
<p>12 张地图，每张 10 个开局。每组 120 局，所有方法共用全局安全保护。图中条形长度按 0 到 120 局计算。</p>
<section><h2>01　延迟下，学习排序和规则排序的差距</h2>
<fieldset><button data-s="" aria-pressed="true">原动态余量</button><button data-s="fix" aria-pressed="false">固定请求 5 cm</button>
<label>指标 <select id="metric"><option value="double">双捕</option><option value="clean">追方无否决双捕</option><option value="clean20">再要求追方净距 ≥ 2 cm</option><option value="veto_case">触发追方否决的局数</option></select></label></fieldset>
<div id="grid" class="grid"></div><p id="note"></p>
<small>0 Hz 仍有本地感知与全局安全保护。混合为 30% 随机丢包加 100 至 500 毫秒抖动。连续中断为每 20 秒双向同时断 6 秒。3 厘米下限只测试了正常 5 Hz。</small>
</section>
<section><h2>02　选择安全余量</h2>
<p>5 Hz、单向延迟 100 毫秒。拖动时限查看累计双捕局数，其他列均按原 80 秒轨迹计算。</p>
<fieldset><label>时限 <input id="limit" type="range" min="10" max="80" step="10" value="80"> <b id="limitText">80 秒</b></label>　
<label>净距要求 <select id="gap"><option>1</option><option selected>2</option><option>3</option><option>5</option></select> cm</label></fieldset>
<div class="scroll"><table><thead><tr><th>策略 / 静态余量</th><th id="timeCol">限时双捕</th><th>无否决双捕</th><th id="gapCol">再要求净距</th><th>发生否决</th><th>新增低净距</th></tr></thead><tbody id="safety"></tbody></table></div>
<small>“新增低净距”按开局合格的 118 局，统计行驶中追车净距跌破 2 cm 的局数。净距为车体边缘到障碍、队友或逃车的最小距离。下限是请求值，受当前可用空间裁剪。</small></section>
<section><h2>03　哪辆车执行 V3，会改变结论吗？</h2>
<div class="scroll"><table><thead><tr><th>策略组合</th><th>双捕</th><th>无否决双捕</th><th>发生否决</th><th>追车间冲突否决次数</th></tr></thead><tbody id="feedback"></tbody></table></div>
<small>单次替换在两种排序首次出现分歧时发生，和首捕时间无关。P0、P1 是追车编号。</small></section>
<footer>单种子开发筛选，图中计数不能替代独立确认。<a href="../../../docs/report.md">复盘报告</a>　<a href="paired.csv">地图配对区间</a>　<a href="totals.csv">全部配置</a></footer>
</main><script>
const data=DATA_JSON;
const el=x=>document.getElementById(x);
const modes=[['','正常 5 Hz'],['clean10','正常 10 Hz'],['loss10','丢包 10%'],['loss30','丢包 30%'],['outage','连续中断'],['delay300','延迟 300 ms'],['delay500','延迟 500 ms'],['mixed','混合故障'],['off','0 Hz']];
let suffix='';
function draw(){
 const metric=el('metric').value, rules=['V2','F2','F2spread'];
 let g='<small>局数 / 120</small><b>V2</b><small>F2</small><small>F2 + 间距</small>';
 for(const [mode,label] of modes){
  g+='<div>'+label+'</div>';
  rules.forEach((r,j)=>{
   const v=data[r+suffix+(mode?'__'+mode:'')][metric],p=(v/1.2).toFixed(1);
   g+='<div class="bar '+(j?'r':mode==='delay500'?'l':'')+'" title="'+p+'%"><i style="width:'+p+'%"></i><span>'+v+'</span></div>';
  });
 }
 el('grid').innerHTML=g;
 const diff=data['V2'+suffix+'__delay500'][metric]-data['V2'+suffix][metric];
 el('note').textContent='500 ms 相比正常 5 Hz，V2 的'+el('metric').selectedOptions[0].text+(diff<0?'减少 ':'增加 ')+Math.abs(diff)+' 局。';
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
 suffix=b.dataset.s;document.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));draw();
});
el('metric').onchange=draw;
function showSafety(){
 const sec=el('limit').value,cm=el('gap').value;
 el('limitText').textContent=sec+' 秒'; el('timeCol').textContent=sec+' 秒内双捕'; el('gapCol').textContent='再要求 ≥ '+cm+' cm';
 const rows=[];
 for(const [f,desc] of [['','原动态'],['_floor20','下限 2 cm'],['_floor30','下限 3 cm'],['fix','固定请求 5 cm']]){
  for(const [m,title] of [['V2','V2'],['F2spread','F2 + 间距'],['F2','F2']]){
   const r=data[m+f]; rows.push([title+' / '+desc,r['by'+sec],r.clean,r['clean'+cm+'0'],r.veto_case,r.new20]);
  }
 }
 el('safety').innerHTML=rows.map((v,i)=>'<tr class="'+(i===6?'sel':'')+'">'+v.map((x,j)=>'<td class="'+(j>0&&j<4&&x===Math.max(...rows.map(r=>r[j]))?'win':'')+'">'+x+'</td>').join('')+'</tr>').join('');
}
el('limit').oninput=showSafety;el('gap').onchange=showSafety;
const combo=[['V2','双车 V2'],['V3_P0_first_disagreement','P0 单次 V3'],['V3_P1_first_disagreement','P1 单次 V3'],['V3_P0_all','P0 持续 V3'],['V3_P1_all','P1 持续 V3'],['V3','双车 V3']];
el('feedback').innerHTML=combo.map(([key,label])=>'<tr><td>'+label+'</td>'+['double','clean','veto_case','peer_veto'].map(k=>'<td>'+data[key][k]+'</td>').join('')+'</tr>').join('');
draw();showSafety();
</script></body></html>"""
df=pd.read_csv(OUT/'totals.csv').set_index('arm')
data=df[[n for n in df if n.startswith('by') or n.startswith('clean') or n in ('double','veto_case','new20','peer_veto')]]
(OUT/'results.html').write_text(template.replace('DATA_JSON',data.to_json(orient='index')))
