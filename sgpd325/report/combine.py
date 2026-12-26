from checklb import *
lbkeys=keys[:]
keys=list(target)
with open('../pre_lb50/episodes.csv') as f:
 for r in csv.DictReader(f):
  k=r['p'],r['e'];j=int(r['j'])
  assert 'LB' not in k and k in keys and j not in groups.setdefault(k,{})
  groups[k][j]=r
assert all(set(groups[k])==set(range(1000)) for k in keys if k not in lbkeys)
with open('../pre_lb50/summary.csv',encoding='utf-8-sig') as f:
 for r in list(csv.reader(f))[1:]:
  k=tuple(r[:2])
  assert len(groups[k])==1000 and int(r[4])==tally(groups[k].values(),'double')
  table.append(r[:3]+[float(x) if x else None for x in r[3:]])
assert len(table)==41 and {tuple(r[:2]) for r in table[1:]}==set(keys)
with open('summary.csv','w',encoding='utf-8-sig') as f:csv.writer(f).writerows(table)
total+=30000
