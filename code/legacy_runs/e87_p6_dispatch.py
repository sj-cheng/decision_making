"""Assign exclusive shards across two machines, according to work actually consumed."""
import shlex,subprocess as sp,time,traceback,sys
from pathlib import Path
from e87_p6_collect import OUT,ROOT,MODES,N,order,frozen,manifest,sha,write,read

HOST='sjc@10.106.17.237'
SSH=['ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oUserKnownHostsFile='+str(Path.home()/'.ssh/e80_known_hosts'),'-oConnectTimeout=8']
CODE=str(Path(__file__).resolve().parent).replace('/data2/','/data1/',1)
REMOTE=str(ROOT).replace('/data2/','/data1/',1)
COPY=ROOT/'titan/value'
def sync(*args):
    sp.run(['rsync','-a','--timeout=60','-e',shlex.join(SSH),*args],check=True,timeout=180)
def source(s):return HOST+':'+REMOTE+'/'+s
def shell(cmd,timeout=120):
    sp.run(SSH+[HOST,cmd],check=True,timeout=timeout)
def pull():
    sync('--include=/parts/','--include=/parts/*.npz','--include=/titan*.json','--include=/manifest.json',
         '--exclude=*',source('value/'),str(COPY)+'/')
def loop():
    COPY.mkdir(exist_ok=True,parents=True)
    rev=frozen(OUT/'manifest.json',manifest())
    jobs=order()
    assert len(jobs)==len(set(jobs))==N*len(MODES)
    plan=OUT/'schedule.json'
    hosts=['main','titan']
    assigned=read(plan) if plan.exists() else {h:[] for h in hosts}
    assert sorted(assigned['main']+assigned['titan'])==sorted(jobs[:sum(map(len,assigned.values()))])
    assert len(set(assigned['main']+assigned['titan']))==sum(map(len,assigned.values()))
    last=0
    start=time.time()
    while True:
        try:
            pull()
            assert sha(COPY/'manifest.json')==rev
            counts={};live={};completed=set()
            for h,folder in [('main',OUT),('titan',COPY)]:
                parts={p.stem for p in (folder/'parts').glob('*.npz')}
                assert parts<=set(assigned[h]) and not completed&parts
                completed.update(parts)
                counts[h]=len(parts)
                status=folder/(h+'.json')
                row=read(status) if status.exists() else {}
                if row.get('failures'):print('failed',h,row['failures'])
                live[h]=row.get('live',0)
            # A per-host reserve keeps workers busy between syncs. Smaller at the tail.
            pos=sum(map(len,assigned.values()))
            target={'main':112,'titan':86}
            if pos>len(jobs)-320:
                target={'main':max(30,live['main']+8),'titan':63}
            if not pos:
                # Interleave the two margins and hosts to avoid a mode/host confound.
                for i in range(90):
                    h=hosts[i%2]
                    assigned[h].extend(jobs[pos:pos+2])
                    pos+=2
            while pos<len(jobs):
                h=max(hosts,key=lambda h:target[h]+counts[h]-len(assigned[h]))
                if len(assigned[h])-counts[h]>=target[h]:break
                assigned[h].append(jobs[pos]);pos+=1
            write(plan,assigned)
            for h in hosts:
                write(OUT/(h+'.queue.json'),dict(jobs=assigned[h],final=pos==len(jobs),host=h,manifest=rev))
            sync(OUT/'titan.queue.json',source('value/'))
            d=dict(time=time.time(),start=start,assigned=pos,shards=len(completed),total=len(jobs),
                   states=10*len(completed),by_host=counts,live=live,by_mode={m:sum(x.startswith(m+'_') for x in completed) for m in MODES})
            write(OUT/'progress.json',d)
            if time.time()-last>60:print(time.ctime(),d);last=time.time()
            if len(completed)==len(jobs) and (OUT/'main.done.json').exists() and (COPY/'titan.done.json').exists():
                for h,folder in [('main',OUT),('titan',COPY)]:
                    info=read(folder/(h+'.done.json'))
                    assert not info['failures'] and info['shards']==len(assigned[h]) and info['manifest']==rev
                write(OUT/'complete.json',d)
                print(time.ctime(),'complete',d)
                break
        except (sp.SubprocessError,OSError):
            traceback.print_exc()
        time.sleep(19)
if __name__=='__main__':loop()
