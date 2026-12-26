from combine import *
import sys
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
final=total==40000
wb=Workbook()
ws=wb.active;ws.title='仿真汇总'
navy='163751';green='00776B'
def style(s,r,n,color=navy):
 for cell in s[r][:n]:
  cell.font=Font(name='微软雅黑',bold=True,color='FFFFFF')
  cell.fill=PatternFill('solid',fgColor=color)
 s.row_dimensions[r].height=23
def layout(s,widths,freeze):
 s.freeze_panes=freeze
 for i,w in enumerate(widths,1):s.column_dimensions[get_column_letter(i)].width=w
 s.sheet_view.showGridLines=False
 s.sheet_properties.pageSetUpPr.fitToPage=True;s.page_setup.fitToWidth=1;s.page_setup.fitToHeight=0
layout(ws,[30,20,20,20,20,20],'B3')
def title(i,t,color=navy):
 ws.merge_cells(start_row=i,end_row=i,start_column=1,end_column=6)
 ws.cell(i,1,t);style(ws,i,6,color)
title(1,'SGPD V3.25   /   障碍编码价值网络   ·   已完成 %d / 40,000 局'%total)
title(2,'双捕率按追捕方统计，耗时取两机追捕总决策时间除以总步数。未满千局留空。',green)
for r,t in [(4,'图 4(a)    逃逸方 SO1000'),(12,'图 4(b)    逃逸方 SO3000'),(20,'图 5    交叉对局双捕率'),(28,'表 II    逃逸方 SGPD'),(35,'正文    残差 MAPPO 交叉对局'),(40,'表 III    逃逸方 SGPD    ·    每步仿真 1,000 次')]:
 title(r,t)
 for j,x in enumerate(tab[r+1],1):
  ws.cell(r+1,j,x)
 style(ws,r+1,ws.max_column,green)
rows={tuple(r[:2]):r for r in table[1:]}
used=collections.Counter()
def fill(i,j,a,e,ms=None):
 k=(a,e);used[k]+=1
 r=rows[k]
 ws.cell(i,j,r[5]).number_format='0.0%'
 if ms:ws.cell(i,ms,r[12] if r[3]==1000 else None).number_format='0.00'
alias={'Pure MCTS':'SO1000','SGPD w/o value':'Policy','SGPD w/o policy':'Value','Residual MAPPO':'RM'}
for i in [6,7,8,9,10,30,31,32,33,42,43,44,45]:
 a=tab[i][0];ws.cell(i,1,a)
 for j in range(1,3 if i>=42 else 2):ws.cell(i,j+1,float(tab[i][j]))
 fill(i,4 if i>=42 else 3,alias.get(a,a),'SO1000' if i<=10 else 'SGPD',5 if i>=42 else 4)
for i in range(14,19):
 n=tab[i][0];ws.cell(i,1,int(n))
 for j,a in enumerate(['SO','SGPD'],2):fill(i,j,'SGPD' if a=='SGPD' and n=='1000' else a+n,'SO3000')
for i in [22,23,24,25,26,37,38]:
 a=tab[i][0];ws.cell(i,1,a)
 for j,e in enumerate(tab[21 if i<30 else 36][1:],2):fill(i,j,alias.get(a,a),e)
assert used=={k:len(refs[k]) for k in keys}
title(47,'LB 每队每步纯搜索 50,000 次。无效终止保留在分母内。同一对阵跨表引用同一批数据。',green)
title(48,'原表对照、分机耗时及无效终止见「对阵核对」。实验条件见「设置」。',green)
def sheet(name,data,widths):
 s=wb.create_sheet(name);layout(s,widths,'C2')
 for row in data:s.append(row)
 style(s,1,len(widths))
 s.auto_filter.ref=s.dimensions
 return s
s=sheet('对阵核对',table,[14,14,19,10,10,12,15,12,12,12,16,18,16,16])
for i in range(2,42):
 for j in [6,7]:s.cell(i,j).number_format='0.0%'
part=[['追捕','逃逸','机器','局数','双捕','无效终止','双捕且无效','有效双捕 / 总局数','总步数','总决策 ms']]
for k in keys:
 for host in ('local','titan','合计'):
  g=[r for r in groups[k].values() if host in (r['host'],'合计')]
  n=len(g);y=tally(g,'double');both=sum(int(r['double'])*int(r['invalid']) for r in g)
  part.append([*k,host,n,y,tally(g,'invalid'),both,(y-both)/n if len(groups[k])==1000 else None,tally(g,'steps'),round(sum(float(r['ms']) for r in g),3)])
p=sheet('分机与终态',part,[14,14,10,10,10,14,15,23,12,18])
for i in range(2,122):p.cell(i,8).number_format='0.00%'
settings=[['项目','复跑设置与限制'],
 ['补充统计','分机与终态另列同时双捕且无效的局数。有效双捕 / 总局数仅供敏感性核查。'],
 ['运行差异','缩样同初态对照中部分 TITAN 对局与主机轨迹摘要有差异，见上批 matched.md。'],
 ['LB 补跑','每队每步 50,000 次纯搜索，无策略和价值引导。两机动态分配 10,000 局，与前批 30,000 局合并。'],
 ['加速度','MINCO 读取初始 state_lims，追捕上限 1.2，逃逸上限 1.0。'],

 ['输入','SGPD_V3.25_仿真数据汇总.xlsx。原表未提供逐局记录，地图与初态按论文重建。'],
 ['样本','每对阵共用 250 张地图 × 4 初态。初态分 5 组，每组 200 局。非独立训练种子。'],
 ['地图','种子 325，每图 2 至 6 个边长 2 的静态正方形。中心均匀抽取，保持不重叠。'],
 ['执行','每步 1 秒，最多 80 步，双方限速 1。MINCO 推进，初态公开，遮挡用末次可见状态。'],
 ['搜索','基于 d47d188，树内轮流移动，按团队均值选子节点。与文稿双方同时预测及代表索引存在差异。'],
 ['模型','保留 L58 策略。追逃双方启用价值引导时均用 aware.pt，含 NTE 与 NTE+。'],
 ['消融','Policy 为去价值，Value 为去策略。PO 只用策略直接出动作，SO 为纯搜索。'],
 ['基线','RM 使用 mappo_50k_v4.pt。NTE 系列按存活个体均分每队 1000 次，NTE+ 对齐搜索参数。'],
 ['计时','并行负载下追捕方决策墙钟时间，不含环境推进。跨机器与历史绝对耗时仅供参考。'],
 ['状态','invalid=1 表示终态未通过环境有效性检查。双捕按两个逃逸者均被捕统计，所有局保留。'],
 ['差值','新结果减原表，单位为百分点。双方模型或场景均可能变化，不能单独归因于价值网络。']]
sheet('设置',settings,[18,119])
with open('episodes.tmp','w') as f:
 w=csv.writer(f);header='p e j map seed idx pu_rng ev_rng steps first captures double invalid ms pu_sim ev_sim host'.split()
 w.writerow(header)
 for k in keys:
  for j,r in sorted(groups[k].items()):w.writerow([r[x] for x in header])
os.replace('episodes.tmp','episodes.csv')
name='SGPD_V3.25_新版价值网络_含LB50000千局.xlsx' if final else '进度.xlsx'
wb.save('check.xlsx')
check=load_workbook('check.xlsx');assert check.worksheets[1].max_row==41
os.replace('check.xlsx',name)
print(name,sum(used.values()))
