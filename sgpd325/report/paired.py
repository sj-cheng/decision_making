from audit import *
if total==30000:
 import numpy as np
 lines=['# 双捕率配对比较','', '每张地图四个初态。对同一地图内的双捕差先取平均，再按机器分层重采样地图 10000 次。95% 区间未校正多重比较。','', '|追捕 A|追捕 B|逃逸|A 双捕|B 双捕|仅 A 双捕|仅 B 双捕|差值 pp|95% 区间 pp|','|---|---|---|---:|---:|---:|---:|---:|---:|']
 rng=np.random.default_rng(325)
 for e,bs in [('SGPD',['Policy','Value','SO1000','NTE','NTE+','RM']),('SO1000',['SO1000','SO3000']),('SO3000',['SO1000','SO3000'])]:
  def arr(k):return np.array([int(groups[k,e][j]['double']) for j in range(1000)])
  x=arr('SGPD')
  for b in bs:
   y=arr(b);diff=x-y;d=diff.reshape(4,250).mean(0)*100
   sel=np.arange(250)//5%5<3
   ci=np.percentile(sum(rng.choice(g,(10000,len(g))).sum(1) for g in (d[sel],d[~sel]))/250,[2.5,97.5])
   lines.append('|SGPD|%s|%s|%d|%d|%d|%d|%+.1f|[%+.1f, %+.1f]|'%(b,e,x.sum(),y.sum(),(diff==1).sum(),(diff==-1).sum(),d.mean(),*ci))
 Path('paired.md').write_text('\n'.join(lines)+'\n')
