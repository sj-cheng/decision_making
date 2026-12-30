from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys
def collect(p):
 x=json.loads(p.read_bytes())
 g=p.parent.name
 tag=p.parts[0]
 if tag=='direct50k':
  seed=int(g)
  label={'results':'BC','team_ppo':'head','ppo_last2':'last2'}[p.parts[1]]
  assert x['seed']==seed
 else:
  label,s=g.split('_');seed=int(s)
  assert x['arm']==g
  if label[0] in 'FG':label+='_'+{'results':'10','eval_300000':'30','eval_1000000':'100'}[tag]
 assert p.stem==x['case'] and len(x['latency'])==2*x['cycles']
 return json.dumps([label,seed,x['case'],x['layout'],x['captures'],x['double'],x['collisions'],x['latency'],x.get('packets'),x['cycles'],x.get('bad')])
with ThreadPoolExecutor(12) as ex:
 for g in ['results/*/*.json','eval_*/results/*/*.json','direct50k/results/*/*.json','direct50k/*/results/*/*.json']:
  for row in ex.map(collect,sorted(Path('.').glob(g))):print(row)
