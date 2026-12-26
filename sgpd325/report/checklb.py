import csv,json,glob,zipfile,math,collections,os,xml.etree.ElementTree as ET
from pathlib import Path
os.chdir(Path(__file__).parent)
z=zipfile.ZipFile('../../../SGPD_V3.25_仿真数据汇总.xlsx')
ss=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))] if 'xl/sharedStrings.xml' in z.namelist() else []
tab={int(r.get('r')):[ss[int(c.findtext('{*}v'))] if c.get('t')=='s' else ''.join(c.itertext()) for c in r] for r in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//{*}row')}
target={};lat={};refs=collections.defaultdict(list)
def add(a,e,r,k,ms=None):
 a={'Pure MCTS':'SO1000','SGPD w/o value':'Policy','SGPD w/o policy':'Value','Residual MAPPO':'RM'}.get(a,a)
 key=(a,e);v=round(100*float(tab[r][k]),1)
 assert target.setdefault(key,v)==v
 refs[key].append(str(r))
 if ms:assert lat.setdefault(key,float(tab[r][ms]))==float(tab[r][ms])
for i in range(22,27):
 for j,e in enumerate(tab[21][1:6],1):add(tab[i][0],e,i,j)
for i in range(6,11):add(tab[i][0],'SO1000',i,2,3)
for i in range(14,19):
 for j,m in enumerate(['SO','SGPD'],1):
  k=m+tab[i][0];add('SGPD' if k=='SGPD1000' else k,'SO3000',i,j)
for i in range(30,34):add(tab[i][0],'SGPD',i,2,3)
for i in (37,38):
 for j,e in enumerate(tab[36][1:5],1):add(tab[i][0],e,i,j)
for i in range(42,46):add(tab[i][0],'SGPD',i,3,4)
assert len(target)==40
def budget(k):return {'PO':0,'RM':0,'LB':50000}.get(k,int(''.join(x for x in k if x.isdigit()) or 1000))
keys=[k for k in target if 'LB' in k]
assert len(keys)==10
groups={k:{} for k in keys}
counts={}
queues={h:set(Path(h+'.queue').read_text().splitlines()) for h in ['local','titan']}
for host in ('local','titan'):
 path=Path(host+'.csv')
 counts[host]=0
 if not path.exists():continue
 with path.open() as f:
  for r in csv.DictReader(f):
   k=r['p'],r['e']
   j,m,s,i,p,q,t,h,c,y,b,u,v=[int(r[a]) for a in 'j map seed idx pu_rng ev_rng steps first captures double invalid pu_sim ev_sim'.split()]
   assert k in groups and j not in groups[k] and 0<=j<1000 and m==j%250 and s==1000+j%5 and i==j//5
   assert p==580000+100*(s-1000)+i%100+10000*(i//100) and q==p+100000
   assert 0<t<=80 and 0<=h<=t and bool(h)==bool(c) and c in range(3) and y==int(c==2) and b in (0,1)
   assert (u,v)==(t*budget(k[0]),t*budget(k[1])) and 0<float(r['ms'])<float('inf')
   assert f'{k[0]} {k[1]} {j}' in queues[host]
   r['host']=host
   groups[k][j]=r
   counts[host]+=1
total=sum(counts.values())
def latency(g,host=None):
 a=[r for r in g if host==None or r['host']==host]
 if a:return round(sum(float(r['ms']) for r in a)/sum(int(r['steps']) for r in a),4)
def tally(g,name):return sum(int(r[name]) for r in g)
table=[['追捕','逃逸','原表行号','已跑','双捕局','双捕率','原表双捕率','差值(pp)','至少一捕','无效终止','主机ms/步','TITAN ms/步','合并ms/步','原表ms/步']]
for k in keys:
 g=list(groups[k].values());n=len(g);y=tally(g,'double')
 table.append([*k,','.join(refs[k]),n,y,y/n if n==1000 else None,target[k]/100,round(y/10-target[k],1) if n==1000 else None,sum(int(r['captures'])>0 for r in g),tally(g,'invalid'),latency(g,'local'),latency(g,'titan'),latency(g),lat.get(k)])
with open('lbsummary.tmp','w',encoding='utf-8-sig') as f:csv.writer(f).writerows(table)
os.replace('lbsummary.tmp','lbsummary.csv')
print(total,counts, 'complete',sum(len(g)==1000 for g in groups.values()),flush=True)
