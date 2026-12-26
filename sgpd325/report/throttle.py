import os,subprocess,time,glob
from pathlib import Path
def read():
 a=list(map(int,open('/proc/stat').readline().split()[1:9]))
 return sum(a),a[3]+a[4]
def procs():
 ids=set()
 for name in ['repro325','probe325','factors325']:
  s=subprocess.run(['tmux','list-panes','-t','='+name,'-F','#{pane_pid}'],capture_output=True,text=True)
  for pid in s.stdout.split():
   if os.path.realpath('/proc/'+pid+'/cwd').startswith('/data2/sjc/paper/repro325'):ids.add(int(pid))
 for pid in os.listdir('/proc'):
  if not pid.isdigit():continue
  try:
   if os.getsid(int(pid)) in ids:
    for f in glob.glob('/proc/'+pid+'/task/*'):yield int(f.split('/')[-1])
  except ProcessLookupError:pass
n=76
while True:
 tids=list(procs())
 if not tids:break
 for t in tids:
  try:
   if os.sched_getaffinity(t)!=set(range(n)):os.sched_setaffinity(t,range(n))
  except ProcessLookupError:pass
 a,b=read();time.sleep(4);x,y=read()
 pct=100*(1-(y-b)/(x-a))
 print(time.strftime('%T'),n,len(tids),round(pct,1),flush=True)
 if pct>98:n=max(2,n-(5 if pct>99.5 else max(1,round(pct-96.5))))
 elif pct<95:n=min(110,n+min(9,max(1,round(96.5-pct))))
