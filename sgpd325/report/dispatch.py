from checklb import *
hosts=['local','titan']
pool=Path('all.queue').read_text().splitlines()
stock=set(pool)
assert len(stock)==10000
for h in hosts:
 queues[h].discard('END')
 assert queues[h]<=stock
 stock-=queues[h]
q=[x for x in pool if x in stock]
if len(q)<500:q.sort(key=lambda x:not x.startswith('LB LB '))
for h in sorted(hosts,key=lambda h:len(queues[h])-counts[h]):
 path=Path(h+'.queue')
 lines=path.read_text().splitlines()
 if lines[-1]=='END':continue
 assert len(lines)==len(queues[h])
 n=len(lines)-counts[h]
 limit=(135 if h=='local' else 93) if len(stock)>240 else (105 if h=='local' else 62)
 if n<limit:
  take=min(len(q),limit-n+(30 if len(stock)>240 else 0))
  lines.extend(q[:take]);del q[:take]
 if not q:lines.append('END')
 tmp=path.with_suffix('.tmp')
 tmp.write_text('\n'.join(lines)+'\n')
 tmp.replace(path)
print('unassigned',len(q),'running+queued',len(pool)-len(q)-total)
if total==10000:Path('DONE').touch()
