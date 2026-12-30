"""Portable local chart. Only the 120 matched development starts per method."""
import csv,json
from pathlib import Path
out=Path(__file__).resolve().parent
rows={}
for r in csv.DictReader((out/'episodes.csv').open()):
    if r['group'] not in ('dev','value'):continue
    rows.setdefault(r['arm'],{})[r['case']]=[float(r['double_s']) if int(r['double']) else 100, int(r['clean']),int(r['all_clean']),int(r['under_5cm'])]
keys=sorted(rows['V1'])
assert all(sorted(r)==keys for r in rows.values()) and len(keys)==120
data={a:[r[k] for k in keys] for a,r in rows.items()}
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E87 · 追捕进度</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#142b40;font-family:system-ui,"Microsoft YaHei",sans-serif;line-height:1.6;font-variant-numeric:tabular-nums}
main{max-width:960px;margin:auto;padding:26px 18px}header{padding:0 4px}small,p{color:#536579}h1{font-size:clamp(22px,4vw,30px);line-height:1.35;margin:12px 0}h2{font-size:18px;margin:4px 0}p{font-size:14px;margin:5px 0 12px}
section{padding:20px 24px;background:white;border:1px solid #dce4ec;border-radius:16px;margin:18px 0}.row{display:flex;flex-wrap:wrap;gap:14px;align-items:center;justify-content:space-between}
select,button{border:1px solid #c6d4e1;background:white;border-radius:7px;padding:5px 10px;color:#23394b;font:inherit}button{cursor:pointer;font-size:14px}button:hover{background:#eef4f7}
b{font-size:19px}#lead{color:#007567}#base{color:#ad5309}input{flex:1;min-width:110px;accent-color:#007567}svg{display:block;width:100%;overflow:visible;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:6px}.grid span{border-radius:7px;text-align:center;padding:6px 1px}.grid b{display:block}.note{color:#445971;font-size:14px}
@media(max-width:600px){section{padding:14px}.grid{grid-template-columns:repeat(6,1fr)}.row{gap:8px}.row b{font-size:16px}main{padding:18px 10px}}
</style>
<main><header><small>E87　/　第四批　/　开发集　·　12 张地图 × 10 个起点</small><h1>V1 提前完成了多少局双捕？</h1>
<p>同一批起点，圆盘半径 0.30 米，5 Hz 通信，最多 80 秒。拖动时间轴查看累计双捕，切换对照查看每张地图上的差异。</p></header>
<section><div class="row"><label>对照组　<select id="method"><option>safe05</option><option>F2</option><option>B2</option><option>S9</option><option>F1</option><option>F0</option></select></label><label>计入范围　<select id="mode"><option>全部双捕</option><option>追方全程无否决的双捕</option><option>四车全程无否决的双捕</option></select></label></div>
<hr style="border:0;border-top:1px solid #e3ebf2;margin:18px 0"><div class="row" aria-live="polite"><b id="lead"></b><b id="base"></b><b id="delta"></b></div>
<svg viewBox="0 0 800 302" role="img" aria-label="从零到八十秒累计双捕局数曲线" id="plot"></svg>
<div class="row"><label for="second" id="stamp"></label><input id="second" type="range" min="0" max="80" value="50"><button id="mid">50 秒</button><button id="end">80 秒</button></div>
</section>
<section><h2 id="maptitle"></h2><p>每格对应一张地图，正数表示 V1 在相同 10 个起点中多完成的局数。下方统计双方在相同起点上的胜负。</p>
<div class="grid" id="maps"></div><p id="match" style="margin-top:14px;color:#142b40"></p></section>
<div class="note">50 秒是看完曲线后选的观察点，正式截止时间为 80 秒。全程无否决按整局判定，允许车端自主改选。图中两条线每隔 1 秒统计一次，仅使用种子 771 的开发集数据。外部方法在另一批起点上测试。</div>
</main>
<script>
const data=__DATA__,names=__NAMES__,el=id=>document.getElementById(id);
const sign=n=>n>0?'+'+n:''+n, teal='#007567',amber='#b3560b';
const x=s=>50+9*s,y=n=>262-2.65*n;
function draw(){
const t=Number(el('second').value),b=el('method').value,mode=el('mode').selectedIndex;
const hit=(r,s)=>Number(r[0]<=s&&(!mode||r[mode]===1));
const count=(a,s)=>data[a].reduce((n,r)=>n+hit(r,s),0);
const n=count('V1',t),m=count(b,t);
el('lead').textContent='V1　'+n+' / 120';el('base').textContent=b+'　'+m+' / 120';
el('delta').textContent=sign(n-m)+' 局　'+sign(Math.round((n-m)*1000/120)/10)+' 个百分点';
el('stamp').textContent='第 '+t+' 秒';
let plot='<g fill="#536579" font-size="17">';
for(let i=0;i<=90;i+=15)plot+='<path stroke="#dfe6ed" d="M50 '+y(i)+'h720"/><text x="35" y="'+(y(i)+6)+'" text-anchor="end">'+i+'</text>';
for(let i=0;i<=80;i+=10)plot+='<text x="'+x(i)+'" y="289" text-anchor="middle">'+i+'s</text>';
plot+='</g><path stroke="#688194" stroke-width="1.5" stroke-dasharray="5 5" d="M'+x(t)+' 21V262"/>';
for(const a of [b,'V1']){
const color=a==='V1'?teal:amber, d=Array.from({length:81},(_,s)=>x(s)+','+y(count(a,s))).join(' ');
plot+='<polyline fill="none" stroke="'+color+'" stroke-width="3.6" stroke-linejoin="round" points="'+d+'"/><circle cx="'+x(t)+'" cy="'+y(count(a,t))+'" r="6" stroke="white" stroke-width="2" fill="'+color+'"/>';
}
el('plot').innerHTML=plot;
let wins=0,loss=0,both=0,diff=Array(12).fill(0);
data.V1.forEach((r,i)=>{const a0=hit(r,t),b0=hit(data[b][i],t);wins+=a0>b0;loss+=a0<b0;both+=a0*b0;diff[Math.floor(i/10)]+=a0-b0});
el('maptitle').textContent=t+' 秒时 V1 相对 '+b+' 的双捕局数差';
el('maps').innerHTML=diff.map((v,i)=>'<span style="background:'+(v>0?'#d8f3ec':v<0?'#fce6d4':'#edf1f5')+'"><small>'+names[i]+'</small><b>'+sign(v)+'</b></span>').join('');
el('match').textContent='仅 V1 达成 '+wins+' 局　·　仅 '+b+' 达成 '+loss+' 局　·　均达成 '+both+' 局　·　均未达成 '+(120-wins-loss-both)+' 局';
}
['method','mode','second'].forEach(k=>el(k).addEventListener('input',draw));
el('mid').onclick=()=>{el('second').value=50;draw()};el('end').onclick=()=>{el('second').value=80;draw()};draw();
</script></html>"""
(out/'progress.html').write_text(html.replace('__DATA__',json.dumps(data,separators=(',',':'))).replace('__NAMES__',json.dumps([k.split('_s')[0][-3:] for k in keys[::10]])))
