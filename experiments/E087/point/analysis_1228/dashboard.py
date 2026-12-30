"""Render a standalone, offline viewer for E87 stage 1 and its map-level contrasts."""
import csv,json
from pathlib import Path
here=Path(__file__).resolve().parent
def read(file):
    with (here/file).open() as f:return list(csv.DictReader(f))
methods=['无通信','状态＋捕获标志','加高层目标','加五点轨迹均值','加规划端点','加匀速外推','加 0.6 秒单点','加当前位置',
         '无通信','状态＋捕获标志','加五点轨迹均值','无通信','状态＋捕获标志','加五点轨迹均值',
         '近端加权','远端加权','调整预测窗口','重规划前缀','计划变化加权','运动约束投影','接收端融合','学习轨迹权重',
         '0.5 Hz','1 Hz 周期起点','1 Hz 决策前发送','2 Hz','5 Hz 复现 A4','10 Hz','轨迹窗口触发','轨迹均值触发']
scores=sorted(read('../all_scores.csv'),key=lambda x:x['arm'])
for r,method in zip(scores,methods,strict=True):
    g=r['arm']
    r['method']=method
    r['policy']='E86 A4' if g in ('B1','B2','B3') else 'E86 A7' if g in ('B4','B5','B6') else 'E85 B1'
data=json.dumps([scores,read('comparisons.csv'),read('map_wins.csv')],ensure_ascii=False)
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E87 第一批 · 双捕与通信</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1140px;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;background:#f4f6f9;color:#152c43;padding:24px}
label,select,button{font:inherit}header{padding:24px 0}h1,h2,p{margin:0 0 8px}h1{font-size:clamp(23px,3vw,36px)}h2{font-size:20px}
section{background:white;border:1px solid #dce4ed;border-radius:14px;padding:22px;margin-bottom:18px}small,footer{color:#52677b;font-size:13px}
section>div{overflow:auto}b,.pos{color:#007967}.neg{color:#ac4829}select{background:white;color:#152c43;border:1px solid #b5c8d9;border-radius:6px;padding:4px;max-width:100%}
table{width:100%;font-size:14px;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums}
th{color:#5a7082;font-size:13px}th,td{border-bottom:1px solid #e5ebf1;padding:8px 9px;text-align:right}td:nth-child(-n+3),th:nth-child(-n+3){text-align:left}
tbody tr:hover{background:#edf6ff}tr.best{background:#ecfaf6}#effect{font-size:17px;font-weight:600;margin:12px 0}
#plot{display:grid;grid-template-columns:repeat(20,minmax(26px,1fr));text-align:center;font-size:13px;gap:5px;overflow:auto}
.bar{height:156px;position:relative;background:linear-gradient(#fff 49.5%,#b7c8d4 49.5%,#b7c8d4 50.5%,#fff 50.5%)}
.bar i,.bar span{position:absolute;left:15%;width:70%;line-height:19px;font-style:normal}
hr{border:0;border-top:1px solid #e5ebf1;margin:14px 0}
@media(max-width:640px){section,body{padding:12px}body{font-size:14px}}
</style>
<header><small>2026.12.28　 /　 E87　 /　 第一批开发集</small>
<h1>基础通信的增益，比轨迹编码更稳定</h1>
<p>20 张地图 × 10 个起点 × 3 个种子 × 30 个配置，共 18,000 局。每局 2 对 2，80 秒内捕获两个目标计为成功。</p></header>
<section><h2>同一策略下，消息内容有多大影响？</h2>
<div><table><thead><tr><th>策略</th><th>无通信</th><th>状态与捕获标志</th><th>再加轨迹均值</th><th>状态包增益</th><th>轨迹额外增益</th></tr></thead>
<tbody id="core"></tbody></table></div><hr>
<p>跨三套策略等权平均，基础通信提高 <b>5.39 个百分点</b>。加入轨迹均值后平均变化为 <span class="neg">−1.44 个百分点</span>，区间跨零。</p>
<small>三套策略使用相同地图，按地图整体重采样。B2 的 83.50% 是本批最高观测值，尚未确认领先其他强方案。</small></section>
<section><h2>哪些地图改变了结论？</h2>
<label>配对比较　<select id="pair"></select></label><p id="effect"></p>
<div id="plot"></div><p id="meta"></p>
<small>横轴为地图编号，柱高为每图 30 局的双捕局数差。绿色表示前者多，橙色表示前者少。95% 区间按 20 张地图重采样 50,000 次，未校正多重比较。A4 对 A2 是预设主比较。</small></section>
<section><h2>30 个配置的结果</h2>
<label>实验组　<select id="group"><option value="">全部</option><option value="A">A · 消息内容</option><option value="B">B · 策略迁移</option><option value="C">C · 轨迹编码</option><option value="D">D · 发送时机</option></select></label>
<label>　排序　<select id="sort"><option value="double_pct">双捕率从高到低</option><option value="arm">实验编号</option><option value="double_capped_s">耗时从短到长</option><option value="payload_bytes_per_team_second">负载从低到高</option></select></label>
<div><table><thead><tr><th>编号</th><th>策略</th><th>通信方案</th><th>双捕率</th><th>双捕 / 600</th><th>三种子双捕数</th><th>耗时 (秒)</th><th>全队 B/s</th></tr></thead><tbody id="rows"></tbody></table></div>
<small>三种子为 771、772、773，各 200 局。未双捕按 80 秒计。负载仅统计应用层，非空包固定 71 字节。D 组均发送含轨迹均值的状态包。D5 是 A4 的重复检查。</small></section>
<footer>本批没有外部强基线。D3 与 D6 一致依赖固定 0.1 秒延迟、同步 1 Hz 决策、无丢包且只读取最新消息。该结果不代表实车上的等效性。</footer>
<script>
const [scores,pairs,maps]=DATAHERE, el=id=>document.getElementById(id), lookup=g=>scores.find(r=>r.arm===g),
fmt=x=>(+x).toFixed(2), sign=x=>(+x>0?'+':'')+fmt(x), pp=x=>'<td class="'+(+x>0?'pos':'neg')+'">'+sign(x)+' pp</td>';
for(const ids of [['A1','A2','A4'],['B1','B2','B3'],['B4','B5','B6']]){
 const ss=ids.map(lookup),[a,b,c]=ss.map(r=>+r.double_pct);
 el('core').innerHTML+='<tr><td>'+ss[0].policy+'</td>'+ss.map(r=>'<td>'+r.arm+'　'+fmt(r.double_pct)+'%</td>').join('')+pp(b-a)+pp(c-b)+'</tr>'
}
function title(g){const r=lookup(g);return g+' '+r.method+'（'+r.policy+'）'}
pairs.filter(r=>!r.arm.includes('+')).forEach(r=>el('pair').add(new Option(title(r.arm)+' − '+title(r.control),r.arm+'_'+r.control)));
function compare(){
 const r=pairs.find(x=>x.arm+'_'+x.control===el('pair').value);
 el('effect').textContent='双捕率差 '+sign(r.delta_pp)+' 个百分点　　95% 区间 ['+fmt(r.lo)+', '+fmt(r.hi)+']';
 const n=maps.map(m=>m[r.arm]-m[r.control]),scale=55/Math.max(1,...n.map(Math.abs));
 el('plot').innerHTML=maps.map((m,i)=>{
  const d=n[i],h=Math.abs(d)*scale,bt=d>=0?'bottom':'top',color=d>0?'#007967':d<0?'#b65031':'#61788a';
  return '<div title="地图 '+m.layout+'，'+r.arm+' '+m[r.arm]+' 局，'+r.control+' '+m[r.control]+' 局"><div class="bar"><i style="'+bt+':50%;height:'+h+'px;background:'+color+'"></i><span style="color:'+color+';'+bt+':calc(50% + '+h+'px)">'+(d>0?'+':'')+d+'</span></div>'+m.layout.padStart(2,'0')+'</div>'
 }).join('');
 el('meta').textContent='按地图　'+r.up+' 胜 / '+r.tie+' 平 / '+r.down+' 负　　仅 '+r.arm+' 双捕 '+(+r.only_arm)+' 局，仅 '+r.control+' 双捕 '+(+r.only_control)+' 局。';
}
function rank(){
 const f=el('sort').value;
 const a=scores.filter(r=>r.arm.startsWith(el('group').value)).sort((x,y)=>f==='arm'?x.arm.localeCompare(y.arm):(f==='double_pct'?-1:1)*(x[f]-y[f]));
 el('rows').innerHTML=a.map(r=>'<tr class="'+(r.arm==='B2'?'best':'')+'">'+[r.arm,r.policy,r.method,fmt(r.double_pct)+'%',+r.wins771 + +r.wins772 + +r.wins773,[r.wins771,r.wins772,r.wins773].join(' / '),fmt(r.double_capped_s),fmt(r.payload_bytes_per_team_second)].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
}
el('pair').value='A4_A2';el('pair').onchange=compare;compare();el('group').onchange=rank;el('sort').onchange=rank;rank();
</script></html>"""
(here/'E87.html').write_text(page.replace('DATAHERE',data))
